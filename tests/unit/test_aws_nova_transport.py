"""Unit tests for AWS adapter lifecycle paths that do not call AWS."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from smithy_aws_core.identity import ContainerCredentialsResolver, IdentityChain
from smithy_aws_event_stream.aio import AWSEventReceiver
from smithy_core.aio.types import AsyncBytesReader
from smithy_http import Fields
from smithy_http.aio import HTTPResponse

from realtime_voice_agent.config import ConfigurationError, NovaRuntimeConfig
from realtime_voice_agent.nova.aws_transport import (
    AwsNovaSonicTransport,
    _create_credentials_resolver,
)
from realtime_voice_agent.nova.events import (
    CompletionEnded,
    NovaProtocolError,
    NovaSessionState,
    OutputAudio,
)
from realtime_voice_agent.transcript import ConversationHistoryTurn, ConversationRole


@pytest.fixture
def config() -> NovaRuntimeConfig:
    return NovaRuntimeConfig(
        region="us-west-2",
        profile="nova-demo",
        model_id="amazon.nova-2-sonic-v1:0",
        voice_id="matthew",
        input_sample_rate=16_000,
        output_sample_rate=24_000,
        channels=1,
        sample_width_bytes=2,
        chunk_frames=512,
    )


@pytest.mark.asyncio
async def test_ecs_task_role_credentials_do_not_depend_on_unregistered_chain_plugin(
    config: NovaRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/task")

    resolver = await _create_credentials_resolver(config, cast(Any, object()))

    assert isinstance(resolver, ContainerCredentialsResolver)


@pytest.fixture
def no_container_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", raising=False)
    monkeypatch.delenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_container_role")
async def test_ec2_role_uses_imdsv2_token_for_both_metadata_requests(
    config: NovaRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVA_USE_EC2_ROLE", "true")
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED", raising=False)
    client = AsyncMock()
    client.send.side_effect = [
        HTTPResponse(status=200, fields=Fields(), body=body)
        for body in (
            b"example-metadata-token",
            b"demo-role",
            b'{"AccessKeyId":"example","SecretAccessKey":"example","Token":"session"}',
        )
    ]

    resolver = await _create_credentials_resolver(config, client)
    identity = await resolver.get_identity(properties={})

    assert identity.session_token is not None
    requests = [
        call.args[0] if call.args else call.kwargs["request"]
        for call in client.send.await_args_list
    ]
    role_path = "/latest/meta-data/iam/security-credentials"
    assert [(r.method, r.destination.path) for r in requests] == [
        ("PUT", "/latest/api/token"),
        ("GET", role_path),
        ("GET", f"{role_path}/demo-role"),
    ]
    for request in requests[1:]:
        assert request.fields["x-aws-ec2-metadata-token"].values == ["example-metadata-token"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_container_role")
async def test_ec2_role_respects_metadata_disable_flag(
    config: NovaRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NOVA_USE_EC2_ROLE", "true")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "True")
    with pytest.raises(ConfigurationError, match="requires EC2 instance metadata"):
        await _create_credentials_resolver(config, AsyncMock())


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_container_role")
async def test_local_profile_uses_standard_chain_without_ec2_opt_in(
    config: NovaRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NOVA_USE_EC2_ROLE", raising=False)
    create_chain = AsyncMock()
    monkeypatch.setattr(IdentityChain, "create", create_chain)

    resolver = await _create_credentials_resolver(config, AsyncMock())

    assert resolver is create_chain.return_value
    assert create_chain.await_args is not None
    assert create_chain.await_args.kwargs["profile_name"] == config.profile


@pytest.mark.asyncio
async def test_close_before_start_is_idempotent(config: NovaRuntimeConfig) -> None:
    transport = AwsNovaSonicTransport(config)

    await transport.close()
    await transport.close()

    assert transport.state is NovaSessionState.CLOSED


@pytest.mark.asyncio
async def test_interactive_text_and_audio_can_share_an_active_voice_session(
    config: NovaRuntimeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = AwsNovaSonicTransport(config)
    transport._state = NovaSessionState.ACTIVE
    sent: list[bytes] = []

    async def capture(payload: bytes) -> None:
        sent.append(payload)

    monkeypatch.setattr(transport, "_send", capture)
    await transport.send_text("Hello")

    assert len(sent) == 3
    assert b'"interactive":true' in sent[0]
    assert b'"role":"USER"' in sent[0]
    assert b'"content":"Hello"' in sent[1]

    await transport.start_audio_input()
    await transport.send_text("Are you still there?")
    await transport.send_audio(b"\x01\x00" * 160)
    await transport.finish_input()

    events = [json.loads(payload)["event"] for payload in sent]
    audio_start = events[3]["contentStart"]
    assert events[4]["contentStart"]["interactive"] is True
    assert events[5]["textInput"]["content"] == "Are you still there?"
    assert events[7]["audioInput"]["contentName"] == audio_start["contentName"]
    assert events[8]["contentEnd"]["contentName"] == audio_start["contentName"]


@pytest.mark.asyncio
async def test_events_continue_across_multiple_response_cycles(
    config: NovaRuntimeConfig,
) -> None:
    class FakeStream:
        def __init__(self) -> None:
            self.await_output_calls = 0
            self.payloads = iter(
                (
                    b'{"event":{"audioOutput":{"content":"AAA="}}}',
                    b'{"event":{"completionEnd":{}}}',
                    b'{"event":{"audioOutput":{"content":"AAA="}}}',
                    b'{"event":{"completionEnd":{}}}',
                )
            )

        async def await_output(self) -> tuple[None, FakeStream]:
            self.await_output_calls += 1
            return None, self

        async def receive(self) -> object:
            try:
                payload = next(self.payloads)
            except StopIteration as error:
                raise StopAsyncIteration from error
            return SimpleNamespace(value=SimpleNamespace(bytes_=payload))

    transport = AwsNovaSonicTransport(config)
    stream = FakeStream()
    transport._stream = cast(Any, stream)
    transport._state = NovaSessionState.ACTIVE

    events = [event async for event in transport.events()]

    assert events == [
        OutputAudio(pcm16le_24khz=b"\x00\x00"),
        CompletionEnded(),
        OutputAudio(pcm16le_24khz=b"\x00\x00"),
        CompletionEnded(),
    ]
    assert stream.await_output_calls == 5


@pytest.mark.asyncio
async def test_events_stop_on_empty_sdk_result_after_close(
    config: NovaRuntimeConfig,
) -> None:
    class FakeStream:
        def __init__(self) -> None:
            self.await_output_calls = 0

        async def await_output(self) -> tuple[None, FakeStream]:
            self.await_output_calls += 1
            if self.await_output_calls > 1:
                raise AssertionError("transport spun on an empty closed stream")
            return None, self

        async def receive(self) -> object:
            return SimpleNamespace(value=None)

    transport = AwsNovaSonicTransport(config)
    stream = FakeStream()
    transport._stream = cast(Any, stream)
    transport._state = NovaSessionState.CLOSED

    events = [event async for event in transport.events()]

    assert events == []
    assert stream.await_output_calls == 1


@pytest.mark.parametrize(
    "state", [NovaSessionState.ACTIVE, NovaSessionState.CLOSING, NovaSessionState.CLOSED]
)
async def test_sdk_eof_ends_reader_without_polling(
    config: NovaRuntimeConfig,
    state: NovaSessionState,
) -> None:
    class GuardedReceiver(AWSEventReceiver):
        reads = 0

        async def receive(self) -> object:
            # Repeated already-resolved awaits can starve even an asyncio timeout.
            self.reads += 1
            assert self.reads == 1, "reader polled Smithy after EOF"
            return await super().receive()

    receiver = GuardedReceiver(payload_codec=None, source=AsyncBytesReader(b""), deserializer=None)
    stream = AsyncMock()
    stream.await_output.return_value = (None, receiver)
    transport = AwsNovaSonicTransport(config)
    transport._state = state
    transport._stream = stream

    assert [event async for event in transport.events()] == []
    assert receiver.reads == 1


async def test_empty_event_before_payload_is_not_eof(config: NovaRuntimeConfig) -> None:
    receiver = AsyncMock()
    receiver.receive.side_effect = [
        SimpleNamespace(value=None),
        SimpleNamespace(value=SimpleNamespace(bytes_=b'{"event":{"completionEnd":{}}}')),
        None,
        AssertionError("reader polled Smithy after EOF"),
    ]
    stream = AsyncMock()
    stream.await_output.return_value = (None, receiver)
    transport = AwsNovaSonicTransport(config)
    transport._state = NovaSessionState.ACTIVE
    transport._stream = stream

    assert [event async for event in transport.events()] == [CompletionEnded()]


async def test_late_history_keeps_speaker_order_and_cannot_follow_audio(
    config: NovaRuntimeConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = AwsNovaSonicTransport(config)
    transport._state = NovaSessionState.ACTIVE
    sent = AsyncMock()
    monkeypatch.setattr(transport, "_send", sent)
    turns = (
        ConversationHistoryTurn(ConversationRole.USER, "Question", "u"),
        ConversationHistoryTurn(ConversationRole.ASSISTANT, "Answer", "a"),
    )
    await transport.append_history(turns)
    await transport.start_audio_input()
    with pytest.raises(NovaProtocolError, match="after audio"):
        await transport.append_history(turns)
    events = [json.loads(call.args[0])["event"] for call in sent.await_args_list]
    assert len(events) == 7
    for index, turn in enumerate(turns):
        start, text, end = events[index * 3 : index * 3 + 3]
        assert start["contentStart"]["role"] == turn.role.value
        assert start["contentStart"]["interactive"] is False
        assert text["textInput"]["content"] == turn.text
        assert start["contentStart"]["contentName"] == end["contentEnd"]["contentName"]
    assert events[-1]["contentStart"]["type"] == "AUDIO"
