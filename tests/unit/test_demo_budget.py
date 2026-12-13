"""Durable demo budget contract tests using a conditional-update DynamoDB fake."""

from __future__ import annotations

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest
from botocore.exceptions import ClientError  # type: ignore[import-untyped]

from realtime_voice_agent.config import AppSettings
from realtime_voice_agent.demo import DemoAdmissionController, DemoRejectionReason
from realtime_voice_agent.persistence.demo_budget import (
    BudgetAvailability,
    DemoBudgetError,
    DynamoDemoBudgetStore,
)


class AtomicLedgerClient:
    def __init__(self) -> None:
        self.item: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.first_reads: threading.Barrier | None = None
        self.read_count = 0
        self.write_count = 0
        self.conflicts = 0
        self.always_conflict = False
        self.fail_reads = False
        self.fail_writes = False

    def get_item(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["ConsistentRead"] is True
        assert kwargs["Key"] == {"session_id": {"S": "demo-budget#test"}}
        if self.fail_reads:
            raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "GetItem")
        with self.lock:
            self.read_count += 1
            read_number = self.read_count
            item = copy.deepcopy(self.item)
        if self.first_reads is not None and read_number <= 2:
            self.first_reads.wait(timeout=2)
        return {"Item": item} if item is not None else {}

    def update_item(self, **kwargs: Any) -> dict[str, Any]:
        with self.lock:
            self.write_count += 1
            if self.fail_writes:
                raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "UpdateItem")
            values = kwargs["ExpressionAttributeValues"]
            expected = values.get(":expected")
            actual = self.item["revision"] if self.item is not None else None
            if self.always_conflict or expected != actual:
                self.conflicts += 1
                raise ClientError(
                    {"Error": {"Code": "ConditionalCheckFailedException"}}, "UpdateItem"
                )
            if expected is None:
                assert kwargs["ConditionExpression"] == "attribute_not_exists(#revision)"
            else:
                assert kwargs["ConditionExpression"] == "#revision = :expected"
            assert kwargs["ExpressionAttributeNames"] == {
                "#entries": "admissions",
                "#revision": "revision",
                "#ttl": "expires_at",
            }
            self.item = copy.deepcopy(
                {
                    **kwargs["Key"],
                    "admissions": values[":entries"],
                    "revision": values[":next"],
                    "expires_at": values[":ttl"],
                }
            )
            return {}


def _store(
    client: AtomicLedgerClient,
    *,
    limit: int = 1,
    window: float = 60,
    clock: Any = lambda: 1_000.0,
) -> DynamoDemoBudgetStore:
    settings = AppSettings(_env_file=None, aws_region="us-east-1")
    return DynamoDemoBudgetStore(
        replace(settings.to_persistence_runtime_config(), retry_base_delay_seconds=0),
        replace(
            settings.to_demo_runtime_config(), budget_max_calls=limit, budget_window_seconds=window
        ),
        environment="test",
        client=client,
        clock=clock,
    )


def test_read_only_budget_checks_and_repeated_admission_do_not_double_charge() -> None:
    client = AtomicLedgerClient()
    store = _store(client)
    for _ in range(4):
        assert store.check("a" * 64, caller_key="c" * 64) is BudgetAvailability.AVAILABLE
    assert client.write_count == 0
    assert store.admit("a" * 64, caller_key="c" * 64)
    assert store.admit("a" * 64, caller_key="c" * 64)
    assert store.check("a" * 64, caller_key="c" * 64) is BudgetAvailability.ADMITTED
    assert store.check("b" * 64, caller_key="c" * 64) is BudgetAvailability.FULL
    assert not store.admit("b" * 64, caller_key="c" * 64)
    assert client.write_count == 1
    assert client.item is not None
    assert "call_sid" not in client.item
    assert client.item["expires_at"] == {"N": "1060"}
    assert set(client.item["admissions"]["M"]) == {"a" * 64}


def test_concurrent_controllers_cannot_overspend_last_admission() -> None:
    client = AtomicLedgerClient()
    client.first_reads = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(_store(client).admit, "a" * 64, caller_key="c" * 64)
        second = executor.submit(_store(client).admit, "b" * 64, caller_key="c" * 64)
        assert sorted((first.result(timeout=3), second.result(timeout=3))) == [False, True]
    assert client.conflicts == 1
    assert client.item is not None
    assert len(client.item["admissions"]["M"]) == 1


def test_concurrent_same_identifier_is_idempotent() -> None:
    client = AtomicLedgerClient()
    client.first_reads = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(_store(client).admit, "a" * 64, caller_key="c" * 64)
        second = executor.submit(_store(client).admit, "a" * 64, caller_key="c" * 64)
        assert first.result(timeout=3)
        assert second.result(timeout=3)
    assert client.item is not None
    assert len(client.item["admissions"]["M"]) == 1


@pytest.mark.asyncio
async def test_public_status_reads_durable_rolling_budget_without_writes() -> None:
    client = AtomicLedgerClient()
    now = [1_000.0]
    store = _store(client, clock=lambda: now[0])
    config = AppSettings(_env_file=None, demo_budget_max_calls=1).to_demo_runtime_config()
    controller = DemoAdmissionController(config, budget_store=store)
    assert await controller.availability() == "available"
    assert client.write_count == 0
    assert await controller.admit_entry(caller_key="b" * 64, call_key="a" * 64) is None
    snapshot = copy.deepcopy(client.item)
    assert await controller.availability() == "daily_limit"
    now[0] += 60
    assert await controller.availability() == "available"
    client.fail_reads = True
    with pytest.raises(DemoBudgetError, match="READ_FAILED"):
        await controller.availability()
    assert client.write_count == 1
    assert client.item == snapshot


@pytest.mark.asyncio
async def test_restart_uses_same_durable_budget_and_cannot_reopen_old_call() -> None:
    client = AtomicLedgerClient()
    config = AppSettings(_env_file=None, demo_budget_max_calls=1).to_demo_runtime_config()
    first = DemoAdmissionController(config, budget_store=_store(client))
    assert await first.admit_entry(caller_key="c" * 64, call_key="a" * 64) is None
    restarted = DemoAdmissionController(config, budget_store=_store(client))
    assert (
        await restarted.admit_entry(caller_key="d" * 64, call_key="b" * 64)
        is DemoRejectionReason.BUDGET
    )
    assert (
        await restarted.admit_entry(caller_key="c" * 64, call_key="a" * 64)
        is DemoRejectionReason.INVALID_ENTRY
    )


def test_rolling_window_prunes_without_waiting_for_dynamodb_ttl_deletion() -> None:
    now = [1000.0]
    client = AtomicLedgerClient()
    store = _store(client, clock=lambda: now[0])
    assert store.admit("a" * 64, caller_key="c" * 64)
    now[0] += 59
    assert not _store(client, clock=lambda: now[0]).admit("b" * 64, caller_key="c" * 64)
    now[0] += 1
    restarted = _store(client, clock=lambda: now[0])
    assert restarted.check("b" * 64, caller_key="c" * 64) is BudgetAvailability.AVAILABLE
    assert restarted.admit("b" * 64, caller_key="c" * 64)
    assert client.item is not None
    assert set(client.item["admissions"]["M"]) == {"b" * 64}


@pytest.mark.parametrize("failure", ["fail_reads", "fail_writes", "always_conflict"])
@pytest.mark.asyncio
async def test_durable_ledger_failures_fail_closed_with_bounded_work(failure: str) -> None:
    client = AtomicLedgerClient()
    setattr(client, failure, True)
    config = AppSettings(_env_file=None).to_demo_runtime_config()
    controller = DemoAdmissionController(config, budget_store=_store(client))
    assert (
        await controller.admit_entry(caller_key="c" * 64, call_key="a" * 64)
        is DemoRejectionReason.BUDGET
    )
    assert not controller.selection_allowed("a" * 64, valid=True)
    assert client.write_count <= 3
    if failure == "always_conflict":
        assert client.write_count == 3


def test_raw_caller_identifiers_never_reach_the_ledger() -> None:
    client = AtomicLedgerClient()
    for key in ("+15555550100", "CA00000000000000000000000000000000"):
        with pytest.raises(DemoBudgetError, match="IDENTIFIER_INVALID"):
            _store(client).admit(key, caller_key="c" * 64)
        with pytest.raises(DemoBudgetError, match="IDENTIFIER_INVALID"):
            _store(client).admit("a" * 64, caller_key=key)
    assert client.read_count == 0
    assert client.write_count == 0


def test_rolling_caller_limit_releases_only_expired_admissions_after_restart() -> None:
    client = AtomicLedgerClient()
    now = [1000.0]
    caller = "c" * 64
    store = _store(client, limit=10, window=86_400, clock=lambda: now[0])
    for digit in "123":
        assert store.admit(digit * 64, caller_key=caller)
        now[0] += 1
    restarted = _store(client, limit=10, window=86_400, clock=lambda: now[0])
    now[0] = 1000 + 86_399
    assert restarted.admit("1" * 64, caller_key=caller)
    assert restarted.check("4" * 64, caller_key=caller) is BudgetAvailability.CALLER_FULL
    assert not restarted.admit("4" * 64, caller_key=caller)
    assert client.write_count == 3
    now[0] += 1
    assert restarted.admit("4" * 64, caller_key=caller)
    assert not restarted.admit("5" * 64, caller_key=caller)
    assert restarted.admit("5" * 64, caller_key="d" * 64)
    assert client.item is not None
    assert set(client.item["admissions"]["M"]) == {digit * 64 for digit in "2345"}


def test_conflict_rechecks_caller_cap_without_taking_another_global_slot() -> None:
    client = AtomicLedgerClient()
    caller = "c" * 64
    store = _store(client, limit=10)
    assert store.admit("1" * 64, caller_key=caller)
    assert store.admit("2" * 64, caller_key=caller)
    client.read_count = 0
    client.first_reads = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(store.admit, "3" * 64, caller_key=caller)
        second = executor.submit(_store(client, limit=10).admit, "4" * 64, caller_key=caller)
        assert sorted((first.result(timeout=3), second.result(timeout=3))) == [False, True]
    assert client.conflicts == 1
    for digit in "56789ab":
        assert store.admit(digit * 64, caller_key=digit * 64)
    assert not store.admit("d" * 64, caller_key="f" * 64)
    assert client.item is not None
    assert len(client.item["admissions"]["M"]) == 10


def test_prior_ledger_charges_survive_caller_limit_rollout() -> None:
    client = AtomicLedgerClient()
    client.item = {"revision": {"N": "1"}, "admissions": {"M": {"1" * 64: {"N": "999"}}}}
    store = _store(client, limit=2)
    assert store.check("1" * 64, caller_key="a" * 64) is BudgetAvailability.ADMITTED
    assert store.admit("2" * 64, caller_key="b" * 64)
    assert not store.admit("3" * 64, caller_key="c" * 64)
    with pytest.raises(DemoBudgetError, match="CALLER_MISMATCH"):
        store.admit("2" * 64, caller_key="c" * 64)
