"""Unit tests for deterministic DynamoDB persistence mapping and conditions."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
from botocore.exceptions import (  # type: ignore[import-untyped]
    ClientError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from realtime_voice_agent.config import PersistenceRuntimeConfig
from realtime_voice_agent.persistence.dynamodb import DynamoPersistenceStore
from realtime_voice_agent.persistence.errors import PersistenceError, PersistenceNotFoundError
from realtime_voice_agent.persistence.models import (
    PersistedSessionStatus,
    SessionTerminal,
    TranscriptTurn,
)
from realtime_voice_agent.transcript import TranscriptSpeaker


class FakeDynamoClient:
    def __init__(self) -> None:
        self.get_items: dict[str, dict[str, object]] = {}
        self.scan_items: list[dict[str, object]] = []
        self.transcript_items: list[dict[str, object]] = []
        self.put_requests: list[dict[str, object]] = []
        self.transaction_requests: list[list[dict[str, object]]] = []
        self.update_requests: list[dict[str, object]] = []
        self.reject_put = False
        self.put_error_code: str | None = None

    def get_item(self, **request: object) -> dict[str, object]:
        table_name = str(request["TableName"])
        lookup_key = table_name
        key = request.get("Key")
        if isinstance(key, dict):
            persona_id = key.get("persona_id")
            if isinstance(persona_id, dict) and isinstance(persona_id.get("S"), str):
                lookup_key = f"{table_name}:{persona_id['S']}"
        item = self.get_items.get(lookup_key, self.get_items.get(table_name))
        return {"Item": item} if item is not None else {}

    def scan(self, **request: object) -> dict[str, object]:
        return {"Items": self.scan_items}

    def query(self, **request: object) -> dict[str, object]:
        return {"Items": self.transcript_items}

    def put_item(self, **request: object) -> dict[str, object]:
        error_code = "ConditionalCheckFailedException" if self.reject_put else self.put_error_code
        if error_code is not None:
            raise ClientError(
                {"Error": {"Code": error_code}},
                "PutItem",
            )
        self.put_requests.append(dict(request))
        return {}

    def update_item(self, **request: object) -> dict[str, object]:
        self.update_requests.append(dict(request))
        return {}

    def transact_write_items(self, **request: object) -> dict[str, object]:
        items = request["TransactItems"]
        if not isinstance(items, list):
            raise ValueError("TransactItems must be a list")
        self.transaction_requests.append(items)
        return {}


class FakeWaiter:
    def __init__(self, waits: list[str]) -> None:
        self._waits = waits

    def wait(self, *, TableName: str) -> None:
        self._waits.append(TableName)


class FakeBootstrapClient:
    def __init__(self) -> None:
        self.create_requests: list[dict[str, object]] = []
        self.waits: list[str] = []
        self.ttl_tables: list[str] = []

    def describe_table(self, *, TableName: str) -> dict[str, object]:
        raise ClientError(
            {"Error": {"Code": "ResourceNotFoundException"}},
            "DescribeTable",
        )

    def create_table(self, **request: object) -> dict[str, object]:
        self.create_requests.append(dict(request))
        return {}

    def get_waiter(self, name: str) -> FakeWaiter:
        if name != "table_exists":
            raise ValueError("unexpected waiter")
        return FakeWaiter(self.waits)

    def describe_time_to_live(self, *, TableName: str) -> dict[str, object]:
        return {"TimeToLiveDescription": {"TimeToLiveStatus": "DISABLED"}}

    def update_time_to_live(self, **request: object) -> dict[str, object]:
        self.ttl_tables.append(str(request["TableName"]))
        return {}


def test_table_bootstrap_creates_three_on_demand_tables_and_retention_ttl() -> None:
    client = FakeBootstrapClient()
    store = DynamoPersistenceStore(_CONFIG, client=client)

    store.ensure_tables()

    assert [request["TableName"] for request in client.create_requests] == [
        "personas",
        "sessions",
        "turns",
    ]
    assert all(request["BillingMode"] == "PAY_PER_REQUEST" for request in client.create_requests)
    sessions = client.create_requests[1]
    indexes = sessions["GlobalSecondaryIndexes"]
    assert isinstance(indexes, list)
    assert indexes[0]["IndexName"] == "CallSidIndex"
    assert client.waits == ["personas", "sessions", "turns"]
    assert client.ttl_tables == ["sessions", "turns"]


_CONFIG = PersistenceRuntimeConfig(
    region="us-east-1",
    profile=None,
    personas_table="personas",
    sessions_table="sessions",
    transcripts_table="turns",
    transcript_retention_days=7,
    store_phone_numbers=False,
    queue_max_events=100,
    cleanup_timeout_seconds=5.0,
    max_attempts=3,
    retry_base_delay_seconds=0.1,
)


@pytest.mark.parametrize(
    "failure",
    [
        EndpointConnectionError(endpoint_url="https://private.invalid"),
        ReadTimeoutError(endpoint_url="https://private.invalid"),
    ],
)
def test_persona_lookup_normalizes_sdk_failures_without_endpoint_details(
    failure: Exception,
) -> None:
    class OfflineClient:
        def get_item(self, **request: object) -> dict[str, object]:
            raise failure

    store = DynamoPersistenceStore(_CONFIG, client=OfflineClient())
    with pytest.raises(PersistenceError) as captured:
        store.get_persona("concierge")

    assert str(captured.value) == "PERSONA_GET_FAILED"
    assert captured.value.__cause__ is failure
    assert captured.value.code == type(failure).__name__
    assert captured.value.retryable is False


def test_persona_list_filters_active_pointer_and_decodes_integer_versions() -> None:
    client = FakeDynamoClient()
    client.scan_items = [
        {
            "persona_id": {"S": "__active_persona__"},
            "active_persona_id": {"S": "concierge"},
            "active_persona_version": {"N": "4"},
        },
        _persona_item(persona_id="concierge", version=4, active=True),
        _persona_item(persona_id="scheduler", version=2, active=False),
    ]
    store = DynamoPersistenceStore(_CONFIG, client=client)

    personas = store.list_personas()

    assert [persona.persona_id for persona in personas] == ["concierge", "scheduler"]
    assert [persona.version for persona in personas] == [4, 2]
    assert all(isinstance(persona.version, int) for persona in personas)


def test_create_persona_uses_create_only_condition_and_version_one() -> None:
    client = FakeDynamoClient()
    store = DynamoPersistenceStore(_CONFIG, client=client)

    persona = store.put_persona(
        persona_id="concierge",
        name="Concierge",
        system_prompt="Answer briefly.",
        voice_id="matthew",
        expected_version=0,
    )

    assert persona.version == 1
    assert persona.active is False
    assert len(client.put_requests) == 1
    request = client.put_requests[0]
    assert request["ConditionExpression"] == "attribute_not_exists(persona_id)"
    item = request["Item"]
    assert isinstance(item, dict)
    assert item["version"] == {"N": "1"}


def test_activation_writes_persona_and_single_active_pointer_atomically() -> None:
    client = FakeDynamoClient()
    client.get_items["personas:concierge"] = _persona_item(
        persona_id="concierge",
        version=1,
        active=False,
    )
    store = DynamoPersistenceStore(_CONFIG, client=client)

    persona = store.activate_persona("concierge", expected_version=1)

    assert persona.active is True
    assert persona.version == 2
    assert len(client.transaction_requests) == 1
    transaction = client.transaction_requests[0]
    assert len(transaction) == 2
    persona_put = transaction[0]["Put"]
    pointer_put = transaction[1]["Put"]
    assert isinstance(persona_put, dict)
    assert isinstance(pointer_put, dict)
    assert persona_put["ConditionExpression"] == "#version = :expected"
    assert pointer_put["ConditionExpression"] == "attribute_not_exists(persona_id)"


def test_duplicate_transcript_key_is_reported_as_idempotent_noop() -> None:
    client = FakeDynamoClient()
    client.reject_put = True
    store = DynamoPersistenceStore(_CONFIG, client=client)
    turn = TranscriptTurn(
        session_id="session-1",
        turn_number=1,
        speaker=TranscriptSpeaker.CALLER,
        text="Hello",
        source_event_id="final-1",
        created_at=datetime(2026, 8, 4, tzinfo=UTC),
        expires_at=1_786_435_200,
    )

    assert store.append_transcript_turn(turn) is False


@pytest.mark.parametrize(
    "error_code",
    [
        "ProvisionedThroughputExceededException",
        "ThrottlingException",
        "RequestLimitExceeded",
        "LimitExceededException",
    ],
)
def test_explicit_dynamodb_rejections_are_normalized_as_retryable(error_code: str) -> None:
    client = FakeDynamoClient()
    client.put_error_code = error_code
    store = DynamoPersistenceStore(_CONFIG, client=client)
    turn = TranscriptTurn(
        session_id="session-1",
        turn_number=1,
        speaker=TranscriptSpeaker.CALLER,
        text="Hello",
        source_event_id="final-1",
        created_at=datetime(2026, 8, 4, tzinfo=UTC),
        expires_at=1_786_435_200,
    )

    with pytest.raises(PersistenceError) as captured:
        store.append_transcript_turn(turn)

    assert captured.value.code == error_code
    assert captured.value.retryable is True


_NOW = int(datetime(2026, 8, 5, tzinfo=UTC).timestamp())


def test_transcript_retrieval_returns_numeric_turn_order_and_json_safe_numbers() -> None:
    client = FakeDynamoClient()
    client.get_items["sessions"] = {
        "session_id": {"S": "session-1"},
        "call_sid": {"S": "CA00000000000000000000000000000000"},
        "status": {"S": "COMPLETED"},
        "started_at": {"S": "2026-08-04T12:00:00+00:00"},
        "inbound_media_frames": {"N": "42"},
    }
    client.transcript_items = [
        _turn_item(2, "AGENT", "Welcome", "agent-final"),
        _turn_item(1, "CALLER", "Hello", "caller-final"),
    ]
    store = DynamoPersistenceStore(_CONFIG, client=client, clock=lambda: _NOW)

    transcript = store.get_transcript(session_id="session-1")

    assert transcript.session["inbound_media_frames"] == 42
    assert isinstance(transcript.session["inbound_media_frames"], int)
    assert [turn.turn_number for turn in transcript.turns] == [1, 2]
    assert [turn.text for turn in transcript.turns] == ["Hello", "Welcome"]


def _session_item(
    session_id: str = "session-1", *, started: str = "2026-08-04T12:00:00Z", expires: int = _NOW + 1
) -> dict[str, object]:
    return {
        "session_id": {"S": session_id},
        "call_sid": {"S": "call-1"},
        "started_at": {"S": started},
        "expires_at": {"N": str(expires)},
    }


def test_transcript_pages_both_queries_and_uses_latest_retained_session() -> None:
    client = Mock()
    clock = Mock(return_value=_NOW)
    older = _session_item("session-0", started="2026-08-04T13:00:00+02:00")
    latest = _session_item()
    expired = _session_item("session-2", started="2026-08-04T13:00:00Z", expires=_NOW)
    expired_turn = _turn_item(3, "AGENT", "Expired", "3")
    expired_turn["expires_at"] = {"N": str(_NOW)}
    index_key = {"call_sid": {"S": "call-1"}, "session_id": {"S": "session-0"}}
    next_index_key = {**index_key, "session_id": {"S": "session-2"}}
    turn_key = {"session_id": {"S": "session-1"}, "turn_number": {"N": "1"}}
    next_turn_key = {**turn_key, "turn_number": {"N": "3"}}
    client.query.side_effect = [
        {"Items": [older], "LastEvaluatedKey": index_key},
        {"Items": [], "LastEvaluatedKey": next_index_key},
        {"Items": [expired, latest], "LastEvaluatedKey": {}},
        {"Items": [_turn_item(1, "CALLER", "Hello", "1")], "LastEvaluatedKey": turn_key},
        {"Items": [], "LastEvaluatedKey": next_turn_key},
        {"Items": [expired_turn, _turn_item(10, "AGENT", "Welcome", "10")]},
    ]
    store = DynamoPersistenceStore(_CONFIG, client=client, clock=clock)

    view = store.get_transcript(call_sid="call-1")

    clock.assert_called_once_with()
    assert view.session["session_id"] == "session-1"
    assert [turn.turn_number for turn in view.turns] == [1, 10]
    requests = [call.kwargs for call in client.query.call_args_list]
    assert [request.get("ExclusiveStartKey") for request in requests] == [
        None,
        index_key,
        next_index_key,
        None,
        turn_key,
        next_turn_key,
    ]
    for request in requests[:3]:
        assert request["IndexName"] == "CallSidIndex"
        assert "ConsistentRead" not in request
    for request in requests[3:]:
        assert request["ConsistentRead"] is request["ScanIndexForward"] is True
        assert request["ExpressionAttributeValues"][":session_id"] == {"S": "session-1"}
    for request in requests:
        assert request["ExpressionAttributeValues"][":now"] == {"N": str(_NOW)}


@pytest.mark.parametrize("by_call", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_expired_metadata_is_unavailable_without_reading_turns(by_call: bool, legacy: bool) -> None:
    client = Mock()
    row = _session_item(expires=_NOW)
    if legacy:
        del row["expires_at"]
        row["started_at"] = {"S": "2026-07-29T00:00:00Z"}  # Exactly seven days old.
    client.get_item.return_value = {"Item": row}
    client.query.return_value = {"Items": [row]}
    store = DynamoPersistenceStore(_CONFIG, client=client, clock=lambda: _NOW)
    lookup = {"call_sid": "call-1"} if by_call else {"session_id": "session-1"}

    with pytest.raises(PersistenceNotFoundError, match="SESSION_NOT_FOUND"):
        store.get_transcript(**lookup)

    assert client.query.call_count == int(by_call)


def test_budget_ledger_is_never_a_transcript() -> None:
    client = Mock()
    store = DynamoPersistenceStore(_CONFIG, client=client)
    with pytest.raises(PersistenceNotFoundError, match="SESSION_NOT_FOUND"):
        store.get_transcript(session_id="demo-budget#demo")
    client.get_item.assert_not_called()
    client.query.assert_not_called()


def test_later_page_failure_never_returns_partial_transcript_or_endpoint() -> None:
    client = Mock()
    client.get_item.return_value = {"Item": _session_item()}
    client.query.side_effect = [
        {
            "Items": [_turn_item(1, "CALLER", "Hello", "1")],
            "LastEvaluatedKey": {"session_id": {"S": "session-1"}, "turn_number": {"N": "1"}},
        },
        ReadTimeoutError(endpoint_url="https://private.invalid"),
    ]
    store = DynamoPersistenceStore(_CONFIG, client=client, clock=lambda: _NOW)
    with pytest.raises(PersistenceError, match=r"^TRANSCRIPT_GET_FAILED$"):
        store.get_transcript(session_id="session-1")


def _persona_item(*, persona_id: str, version: int, active: bool) -> dict[str, object]:
    timestamp = "2026-08-04T12:00:00+00:00"
    return {
        "persona_id": {"S": persona_id},
        "name": {"S": persona_id.title()},
        "system_prompt": {"S": "Answer briefly."},
        "voice_id": {"S": "matthew"},
        "version": {"N": str(version)},
        "active": {"BOOL": active},
        "created_at": {"S": timestamp},
        "updated_at": {"S": timestamp},
    }


def _turn_item(
    turn_number: int,
    speaker: str,
    text: str,
    source_event_id: str,
) -> dict[str, object]:
    return {
        "session_id": {"S": "session-1"},
        "turn_number": {"N": str(turn_number)},
        "speaker": {"S": speaker},
        "text": {"S": text},
        "source_event_id": {"S": source_event_id},
        "created_at": {"S": "2026-08-04T12:00:00+00:00"},
        "expires_at": {"N": "1786435200"},
    }


def test_terminal_usage_counters_and_coverage_are_persisted_with_lifecycle() -> None:
    client = FakeDynamoClient()
    store = DynamoPersistenceStore(_CONFIG, client=client)
    terminal = SessionTerminal(
        session_id="session",
        status=PersistedSessionStatus.DISCONNECTED,
        outcome="DISCONNECTED",
        termination_reason="IDLE_TIMEOUT",
        ended_at=datetime(2026, 8, 4, tzinfo=UTC),
        duration_ms=60_000,
        inbound_media_frames=100,
        nova_input_frames=100,
        nova_input_pcm16_bytes=64_000,
        nova_response_audio_events=5,
        outbound_media_frames=5,
        outbound_mulaw_bytes=800,
        caller_turns=1,
        agent_turns=1,
        failure_code=None,
        cleanup_error_code=None,
        nova_input_speech_tokens=11,
        nova_input_text_tokens=12,
        nova_output_speech_tokens=13,
        nova_output_text_tokens=14,
        nova_usage_status="PARTIAL",
        nova_usage_observed_streams=1,
        nova_usage_expected_streams=2,
    )

    assert store.finish_session(terminal) is True
    request = client.update_requests[0]
    assert request["ConditionExpression"] == (
        "attribute_not_exists(ended_at) AND (#status = :starting OR #status = :active)"
    )
    values = request["ExpressionAttributeValues"]
    assert isinstance(values, dict)
    assert values[":input_speech"] == {"N": "11"}
    assert values[":input_text"] == {"N": "12"}
    assert values[":output_speech"] == {"N": "13"}
    assert values[":output_text"] == {"N": "14"}
    assert values[":usage_status"] == {"S": "PARTIAL"}
    assert values[":usage_observed"] == {"N": "1"}
    assert values[":usage_expected"] == {"N": "2"}
    expression = str(request["UpdateExpression"])
    for attribute, value in (
        ("nova_input_speech_tokens", ":input_speech"),
        ("nova_input_text_tokens", ":input_text"),
        ("nova_output_speech_tokens", ":output_speech"),
        ("nova_output_text_tokens", ":output_text"),
        ("nova_usage_status", ":usage_status"),
        ("nova_usage_observed_streams", ":usage_observed"),
        ("nova_usage_expected_streams", ":usage_expected"),
    ):
        assert f"{attribute} = {value}" in expression


@pytest.mark.parametrize("invalid", [{"version": {"N": "0"}}, {"name": {"S": "   "}}])
def test_invalid_persisted_persona_maps_to_a_controlled_error(invalid: dict) -> None:
    client = FakeDynamoClient()
    client.get_items["personas"] = {
        **_persona_item(persona_id="concierge", version=1, active=True),
        **invalid,
    }
    store = DynamoPersistenceStore(_CONFIG, client=client)
    with pytest.raises(PersistenceError, match="PERSISTED_PERSONA_INVALID"):
        store.get_persona("concierge")
