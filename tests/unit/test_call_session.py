"""Unit tests for the bounded caller-audio-to-Nova call session."""

from __future__ import annotations

import asyncio
import base64
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
import structlog
from structlog.testing import capture_logs
from structlog.typing import FilteringBoundLogger

from realtime_voice_agent.audio.codecs import encode_twilio_mulaw_payload
from realtime_voice_agent.nova.continuation import ContinuingNovaSonicTransport
from realtime_voice_agent.nova.events import (
    CompletionEnded,
    ContinuationFailed,
    ContinuationStarted,
    ContinuationSucceeded,
    InterruptionStarted,
    NovaServerEvent,
    NovaSessionState,
    OutputAudio,
    TokenUsage,
    UsageEvent,
    UsageUnavailable,
)
from realtime_voice_agent.nova.transport import NovaSonicTransport
from realtime_voice_agent.observability.models import MetricDatum, MetricName, TelemetryPublisher
from realtime_voice_agent.persistence.errors import PersistenceError
from realtime_voice_agent.persistence.models import (
    PersistedSessionStatus,
    PersonaSnapshot,
    SessionStart,
    SessionTerminal,
    TranscriptTurn,
    TranscriptView,
)
from realtime_voice_agent.telephony.events import (
    DtmfEvent,
    MarkEvent,
    MediaEvent,
    MediaFormat,
    StartEvent,
    StopEvent,
    TwilioClearCommand,
    TwilioMarkCommand,
    TwilioMediaCommand,
)
from realtime_voice_agent.telephony.session import (
    CallOutcome,
    CallSession,
    CallSessionError,
    CallSessionState,
    CallTerminationReason,
)
from realtime_voice_agent.transcript import FinalTranscript, TranscriptSpeaker


class FakeTelemetry:
    def __init__(self) -> None:
        self.metrics: list[MetricDatum] = []

    def publish_metric(self, metric: MetricDatum) -> bool:
        self.metrics.append(metric)
        return True

    def publish_log(self, event: dict[str, object]) -> bool:
        del event
        return True


class FakeNovaTransport:
    def __init__(
        self,
        *,
        block_start: bool = False,
        start_error: Exception | None = None,
        block_close: bool = False,
        send_error: Exception | None = None,
        events_on_close: list[NovaServerEvent] | None = None,
        end_events_on_close: bool = True,
        close_cancel_gate: asyncio.Event | None = None,
        event_cancel_gate: asyncio.Event | None = None,
    ) -> None:
        self._state = NovaSessionState.NEW
        self._start_gate = asyncio.Event()
        if not block_start:
            self._start_gate.set()
        self._start_error = start_error
        self._send_error = send_error
        self._close_gate = asyncio.Event()
        self._events_on_close = events_on_close or []
        self._end_events_on_close = end_events_on_close
        self._close_cancel_gate = close_cancel_gate
        self._event_cancel_gate = event_cancel_gate
        if not block_close:
            self._close_gate.set()
        self.started = asyncio.Event()
        self.close_started = asyncio.Event()
        self.audio_received = asyncio.Event()
        self.text_sent = asyncio.Event()
        self.close_finished = asyncio.Event()
        self.events_cancelled = asyncio.Event()
        self.sent_audio: list[bytes] = []
        self.sent_text: list[str] = []
        self.output_events: asyncio.Queue[NovaServerEvent | None] = asyncio.Queue()
        self.close_calls = 0
        self.system_prompts: list[str] = []

    @property
    def state(self) -> NovaSessionState:
        return self._state

    async def start(
        self,
        *,
        system_prompt: str,
        history: tuple[object, ...] = (),
    ) -> None:
        self.system_prompts.append(system_prompt)
        assert system_prompt
        if self._start_error is not None:
            raise self._start_error
        await self._start_gate.wait()
        self.started.set()
        self._state = NovaSessionState.ACTIVE

    async def send_text(self, text: str) -> None:
        self.sent_text.append(text)
        self.text_sent.set()

    async def start_audio_input(self) -> None:
        assert self._state is NovaSessionState.ACTIVE

    async def send_audio(self, pcm16le_16khz: bytes) -> None:
        if self._send_error is not None:
            raise self._send_error
        self.sent_audio.append(pcm16le_16khz)
        self.audio_received.set()

    async def events(self) -> AsyncIterator[NovaServerEvent]:
        try:
            while True:
                event = await self.output_events.get()
                if event is None:
                    return
                yield event
        except asyncio.CancelledError:
            if self._event_cancel_gate is not None:
                await self._event_cancel_gate.wait()
                return
            raise
        finally:
            self.events_cancelled.set()

    async def finish_input(self) -> None:
        return None

    async def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        try:
            await self._close_gate.wait()
        except asyncio.CancelledError:
            if self._close_cancel_gate is None:
                raise
            await self._close_cancel_gate.wait()
        finally:
            self._state = NovaSessionState.CLOSED
            self.close_finished.set()
        for event in self._events_on_close:
            await self.output_events.put(event)
        if self._end_events_on_close:
            await self.output_events.put(None)

    def allow_close(self) -> None:
        self._close_gate.set()


class FakeSessionRepository:
    def __init__(
        self,
        *,
        create_error: Exception | None = None,
        create_errors: list[Exception] | None = None,
    ) -> None:
        self.create_error = create_error
        self.create_errors = create_errors or []
        self.create_calls = 0
        self.sessions: list[SessionStart] = []
        self.activations: list[tuple[str, str]] = []
        self.turns: list[TranscriptTurn] = []
        self.terminals: list[SessionTerminal] = []
        self.finish_calls = 0
        self.session_created = threading.Event()
        self.two_turns_written = threading.Event()

    def create_session(self, session: SessionStart) -> None:
        self.create_calls += 1
        if self.create_errors:
            raise self.create_errors.pop(0)
        if self.create_error is not None:
            raise self.create_error
        self.sessions.append(session)
        self.session_created.set()

    def mark_session_active(self, session_id: str, activated_at: str) -> None:
        self.activations.append((session_id, activated_at))

    def append_transcript_turn(self, turn: TranscriptTurn) -> bool:
        if any(
            existing.session_id == turn.session_id and existing.turn_number == turn.turn_number
            for existing in self.turns
        ):
            return False
        self.turns.append(turn)
        if len(self.turns) >= 2:
            self.two_turns_written.set()
        return True

    def finish_session(self, terminal: SessionTerminal) -> bool:
        self.finish_calls += 1
        if self.terminals:
            return False
        self.terminals.append(terminal)
        return True

    def get_transcript(
        self,
        *,
        session_id: str | None = None,
        call_sid: str | None = None,
    ) -> TranscriptView:
        raise NotImplementedError


_PERSONA = PersonaSnapshot(
    persona_id="concierge",
    name="Concierge",
    system_prompt="Answer as the configured concierge.",
    voice_id="matthew",
    version=3,
)


class StepClock:
    def __init__(self) -> None:
        self.current = datetime(2026, 8, 4, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        timestamp = self.current
        self.current += timedelta(seconds=1)
        return timestamp


def _now() -> datetime:
    return datetime.now(UTC)


async def test_call_session_records_completed_lifecycle_and_timestamps() -> None:
    clock = StepClock()
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4, clock=clock)

    initial = session.snapshot
    assert initial.state is CallSessionState.STARTING
    assert initial.started_at == datetime(2026, 8, 4, 12, 0, tzinfo=UTC)
    assert initial.activated_at is None
    assert initial.ended_at is None

    session.handle_event(_start_event())
    active = session.snapshot
    assert active.state is CallSessionState.ACTIVE
    assert active.activated_at == datetime(2026, 8, 4, 12, 0, 1, tzinfo=UTC)

    session.handle_event(StopEvent(sequence_number=2))
    completed = session.snapshot
    assert completed.state is CallSessionState.COMPLETED
    assert completed.outcome is CallOutcome.SUCCEEDED
    assert completed.termination_reason is CallTerminationReason.TWILIO_STOP
    assert completed.ended_at == datetime(2026, 8, 4, 12, 0, 2, tzinfo=UTC)
    assert completed.failure_code is None

    await session.close()
    assert session.snapshot == completed


async def test_inbound_dtmf_is_ignored_without_terminating_the_call() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    session.handle_event(DtmfEvent(sequence_number=2, track="inbound_track"))

    assert session.state is CallSessionState.ACTIVE
    assert session.failure_code is None
    session.handle_event(StopEvent(sequence_number=3))
    await session.close()


async def test_initial_text_prompt_is_sent_once_before_caller_audio() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        initial_text_prompt="Hello",
    )

    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)
    await asyncio.sleep(0)

    assert nova.sent_text == ["Hello"]
    assert nova.sent_audio == []
    session.handle_event(StopEvent(sequence_number=2))
    await session.close()


async def test_start_does_not_enqueue_probe_audio() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(session.next_outbound_message(), timeout=0.01)

    await session.close()


async def test_nova_start_failure_is_normalized_and_cleanup_is_idempotent() -> None:
    nova = FakeNovaTransport(start_error=RuntimeError("synthetic startup failure"))
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    await _wait_for_failure(session)
    failed = session.snapshot
    assert failed.state is CallSessionState.FAILED
    assert failed.outcome is CallOutcome.FAILED
    assert failed.termination_reason is CallTerminationReason.NOVA_ERROR
    assert failed.failure_code == "NOVA_STREAM_FAILED"

    await session.close()
    await session.close()
    assert session.snapshot == failed
    assert nova.close_calls == 1


@pytest.mark.parametrize("operation", ["start", "send_text", "start_audio_input"])
async def test_hangup_releases_blocked_startup_before_closing_provider(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    nova = FakeNovaTransport()
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def block(*args: object, **kwargs: object) -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(nova, operation, block)
    transport = ContinuingNovaSonicTransport(factory=lambda: nova, rotation_seconds=420)
    repository = FakeSessionRepository()
    session = _session(
        nova=transport,
        queue_max_frames=4,
        repository=repository,
        initial_text_prompt="Hello",
        cleanup_timeout_seconds=0.03,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(entered.wait(), timeout=1)
    session.handle_event(StopEvent(sequence_number=2))

    await asyncio.wait_for(session.close(), timeout=1)
    await session.close()

    assert cancelled.is_set()
    assert nova.close_calls == 1
    assert nova.state is transport.state is NovaSessionState.CLOSED
    assert session.snapshot.cleanup_error_code is None
    assert repository.terminals[0].status is PersistedSessionStatus.COMPLETED


async def test_nova_mid_call_failure_cancels_sibling_worker() -> None:
    nova = FakeNovaTransport(send_error=RuntimeError("synthetic send failure"))
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())
    session.handle_event(_media_event(sequence_number=2, chunk=1))

    await _wait_for_failure(session)
    await asyncio.wait_for(nova.events_cancelled.wait(), timeout=1)

    assert session.state is CallSessionState.FAILED
    assert session.snapshot.termination_reason is CallTerminationReason.NOVA_ERROR
    assert session.failure_code == "NOVA_STREAM_FAILED"
    await session.close()


async def test_first_terminal_transition_wins_disconnect_failure_race() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    session.disconnect()
    disconnected = session.snapshot
    session.fail("CALL_BRIDGE_FAILED", CallTerminationReason.INTERNAL_ERROR)
    await session.close()

    assert session.snapshot == disconnected
    assert disconnected.state is CallSessionState.DISCONNECTED
    assert disconnected.outcome is CallOutcome.DISCONNECTED
    assert disconnected.termination_reason is CallTerminationReason.WEBSOCKET_DISCONNECT
    assert disconnected.failure_code is None


async def test_two_call_sessions_keep_identifiers_and_output_isolated() -> None:
    first_nova = FakeNovaTransport()
    second_nova = FakeNovaTransport()
    first = _session(nova=first_nova, queue_max_frames=4)
    second = _session(nova=second_nova, queue_max_frames=4)
    first.handle_event(_start_event(stream_digit="1"))
    second.handle_event(_start_event(stream_digit="2"))
    await asyncio.wait_for(first_nova.started.wait(), timeout=1)
    await asyncio.wait_for(second_nova.started.wait(), timeout=1)

    await first_nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await second_nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x02\x00" * 480))
    first_audio = await asyncio.wait_for(first.next_outbound_message(), timeout=1)
    second_audio = await asyncio.wait_for(second.next_outbound_message(), timeout=1)

    assert isinstance(first_audio, TwilioMediaCommand)
    assert isinstance(second_audio, TwilioMediaCommand)
    assert first_audio.stream_sid == first.snapshot.stream_sid
    assert second_audio.stream_sid == second.snapshot.stream_sid
    assert first_audio.stream_sid != second_audio.stream_sid
    assert first.snapshot.call_sid != second.snapshot.call_sid

    await first.close()
    await second.close()


async def test_call_session_resamples_and_writes_caller_audio_to_nova() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    session.handle_event(_media_event(sequence_number=2, chunk=1))
    session.handle_event(_media_event(sequence_number=3, chunk=2))
    await asyncio.wait_for(nova.audio_received.wait(), timeout=1)

    assert nova.sent_audio
    assert all(len(chunk) % 2 == 0 for chunk in nova.sent_audio)
    assert len(nova.sent_audio[0]) > 320

    await session.close()


async def test_call_session_converts_nova_audio_to_raw_twilio_mulaw() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    outbound = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert outbound is not None
    raw_mulaw = base64.b64decode(outbound.payload, validate=True)
    assert outbound.stream_sid == "MZ00000000000000000000000000000000"
    assert outbound.to_json() == {
        "event": "media",
        "streamSid": "MZ00000000000000000000000000000000",
        "media": {"payload": outbound.payload},
    }
    assert len(raw_mulaw) == 160
    assert raw_mulaw[:4] != b"RIFF"

    session.record_outbound_sent(outbound)
    await session.close()


async def test_call_session_rejects_odd_length_nova_pcm() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x00"))
    await _wait_for_failure(session)

    assert session.failure_code == "NOVA_OUTPUT_AUDIO_INVALID"
    assert session.state is CallSessionState.FAILED
    assert session.snapshot.termination_reason is CallTerminationReason.NOVA_ERROR
    await session.close()


async def test_call_session_outbound_queue_overflow_fails_call() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4, outbound_queue_max_frames=1)
    session.handle_event(_start_event())

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x02\x00" * 480))
    await _wait_for_failure(session)

    assert session.failure_code == "TWILIO_OUTBOUND_QUEUE_OVERFLOW"
    assert session.state is CallSessionState.FAILED
    assert session.snapshot.termination_reason is CallTerminationReason.QUEUE_OVERFLOW
    await session.close()


async def test_interruption_discards_stale_audio_before_new_generation() -> None:
    nova = FakeNovaTransport()
    telemetry = FakeTelemetry()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        outbound_queue_max_frames=4,
        telemetry=telemetry,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x02\x00" * 480))
    await nova.output_events.put(InterruptionStarted(source_event_id="interruption-1"))
    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x03\x00" * 480))
    await asyncio.sleep(0)

    clear = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
    new_media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert isinstance(clear, TwilioClearCommand)
    assert clear.generation == 1
    assert isinstance(new_media, TwilioMediaCommand)
    assert new_media.generation == 1
    assert len(base64.b64decode(new_media.payload, validate=True)) == 160
    assert [metric.name for metric in telemetry.metrics].count(MetricName.BARGE_INS) == 1
    await session.close()


async def test_first_completion_end_keeps_multi_turn_session_active() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(CompletionEnded())
    first_media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
    first_mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert isinstance(first_media, TwilioMediaCommand)
    assert isinstance(first_mark, TwilioMarkCommand)
    assert first_mark.name == "response-1"
    assert session.state is CallSessionState.ACTIVE
    assert session.failure_code is None
    assert not nova.events_cancelled.is_set()

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x02\x00" * 480))
    await nova.output_events.put(CompletionEnded())
    second_media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
    second_mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert isinstance(second_media, TwilioMediaCommand)
    assert isinstance(second_mark, TwilioMarkCommand)
    assert second_mark.name == "response-2"
    assert session.state is CallSessionState.ACTIVE
    assert session.failure_code is None
    await session.close()


async def test_completion_mark_is_bounded_and_acknowledged_after_clear() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)

    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(CompletionEnded())
    media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
    mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert isinstance(media, TwilioMediaCommand)
    assert isinstance(mark, TwilioMarkCommand)
    assert mark.name == "response-1"
    session.record_outbound_sent(media)
    session.record_outbound_sent(mark)

    await nova.output_events.put(InterruptionStarted(source_event_id="interruption-2"))
    clear = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
    assert isinstance(clear, TwilioClearCommand)
    session.record_outbound_sent(clear)
    session.handle_event(MarkEvent(sequence_number=3, name=mark.name))

    assert session.failure_code is None
    await session.close()


async def test_continuation_events_emit_bounded_metrics_and_controlled_failure() -> None:
    nova = FakeNovaTransport()
    telemetry = FakeTelemetry()
    session = _session(nova=nova, queue_max_frames=4, telemetry=telemetry)
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)

    await nova.output_events.put(ContinuationStarted(generation=1, history_turns=4))
    await nova.output_events.put(
        ContinuationSucceeded(
            generation=1,
            history_turns=4,
            buffered_pcm16_bytes=32_000,
            retired_cleanup_failed=False,
        )
    )
    await asyncio.sleep(0)

    names = [metric.name for metric in telemetry.metrics]
    assert names.count(MetricName.CONTINUATION_ATTEMPTS) == 1
    assert names.count(MetricName.CONTINUATION_SUCCESSES) == 1
    assert names.count(MetricName.CONTINUATION_FAILURES) == 0

    await nova.output_events.put(ContinuationFailed(generation=2, phase="STARTUP"))
    await _wait_for_failure(session)

    assert session.failure_code == "NOVA_CONTINUATION_FAILED"
    names = [metric.name for metric in telemetry.metrics]
    assert names.count(MetricName.CONTINUATION_FAILURES) == 1
    await session.close()


async def test_interruption_replaces_a_full_outbound_buffer_with_clear() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        outbound_queue_max_frames=1,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)
    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(InterruptionStarted(source_event_id="interruption-3"))
    await asyncio.sleep(0)

    clear = await asyncio.wait_for(session.next_outbound_message(), timeout=1)

    assert isinstance(clear, TwilioClearCommand)
    assert session.failure_code is None
    await session.close()


async def test_call_session_queue_overflow_fails_instead_of_growing_latency() -> None:
    nova = FakeNovaTransport(block_start=True)
    session = _session(nova=nova, queue_max_frames=1)
    session.handle_event(_start_event())
    session.handle_event(_media_event(sequence_number=2, chunk=1))

    with pytest.raises(CallSessionError) as captured:
        session.handle_event(_media_event(sequence_number=3, chunk=2))

    assert captured.value.code == "TWILIO_AUDIO_QUEUE_OVERFLOW"
    assert session.state is CallSessionState.FAILED
    assert session.snapshot.termination_reason is CallTerminationReason.QUEUE_OVERFLOW
    await session.close()


async def test_call_session_cleanup_is_idempotent_under_concurrent_calls() -> None:
    nova = FakeNovaTransport(block_close=True)
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())

    close_tasks = [asyncio.create_task(session.close()) for _ in range(3)]
    await asyncio.wait_for(nova.close_started.wait(), timeout=1)
    nova.allow_close()
    await asyncio.gather(*close_tasks)

    assert nova.close_calls == 1
    assert session.closed is True
    assert session.state is CallSessionState.DISCONNECTED
    assert session.snapshot.termination_reason is CallTerminationReason.APPLICATION_SHUTDOWN
    assert session.snapshot.cleanup_error_code is None


async def test_call_session_cleanup_timeout_is_bounded_and_recorded() -> None:
    nova = FakeNovaTransport(block_close=True)
    session = _session(
        nova=nova,
        queue_max_frames=4,
        cleanup_timeout_seconds=0.01,
    )
    session.handle_event(_start_event())

    await asyncio.wait_for(session.close(), timeout=0.5)

    assert nova.close_calls == 1
    assert session.closed is True
    assert session.snapshot.cleanup_error_code == "NOVA_CLOSE_TIMEOUT"


@pytest.mark.asyncio
async def test_call_session_does_not_block_on_uncooperative_nova_close() -> None:
    release = asyncio.Event()
    nova = FakeNovaTransport(
        block_close=True,
        close_cancel_gate=release,
    )
    repository = FakeSessionRepository()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        cleanup_timeout_seconds=0.1,
        repository=repository,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)
    session.handle_event(StopEvent(sequence_number=2))

    # Hold cancellation until close returns instead of racing a timed sleep.
    try:
        await asyncio.wait_for(session.close(), timeout=1)
        assert not nova.close_finished.is_set()
    finally:
        release.set()

    assert session.closed is True
    assert session.snapshot.cleanup_error_code == "NOVA_CLOSE_TIMEOUT"
    assert repository.terminals[0].status is PersistedSessionStatus.COMPLETED
    await asyncio.wait_for(nova.close_finished.wait(), timeout=1)


@pytest.mark.asyncio
async def test_call_session_does_not_block_on_uncooperative_nova_worker() -> None:
    release = asyncio.Event()
    nova = FakeNovaTransport(
        end_events_on_close=False,
        event_cancel_gate=release,
    )
    repository = FakeSessionRepository()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        cleanup_timeout_seconds=0.1,
        repository=repository,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)
    session.handle_event(StopEvent(sequence_number=2))

    # Hold cancellation until close returns instead of racing a timed sleep.
    try:
        await asyncio.wait_for(session.close(), timeout=1)
        assert not nova.events_cancelled.is_set()
    finally:
        release.set()

    assert session.closed is True
    assert session.snapshot.cleanup_error_code == "NOVA_WORKER_CLOSE_TIMEOUT"
    assert repository.terminals[0].status is PersistedSessionStatus.COMPLETED
    await asyncio.wait_for(nova.events_cancelled.wait(), timeout=1)


async def test_call_session_persists_persona_lifecycle_and_final_turn_order() -> None:
    nova = FakeNovaTransport()
    repository = FakeSessionRepository()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        repository=repository,
    )

    session.handle_event(_start_event())
    await nova.output_events.put(
        FinalTranscript(
            speaker=TranscriptSpeaker.CALLER,
            text="What services do you provide?",
            source_event_id="caller-final-1",
        )
    )
    await nova.output_events.put(
        FinalTranscript(
            speaker=TranscriptSpeaker.AGENT,
            text="We provide primary and specialty care.",
            source_event_id="agent-final-1",
        )
    )
    await nova.output_events.put(
        FinalTranscript(
            speaker=TranscriptSpeaker.AGENT,
            text="duplicate must be ignored",
            source_event_id="agent-final-1",
        )
    )
    assert await asyncio.to_thread(repository.two_turns_written.wait, 1)
    session.handle_event(StopEvent(sequence_number=2))
    await session.close()

    assert nova.system_prompts == [_PERSONA.system_prompt]
    assert len(repository.sessions) == 1
    persisted = repository.sessions[0]
    assert persisted.persona == _PERSONA
    assert persisted.call_sid == "CA" + ("0" * 32)
    assert len(repository.activations) == 1
    assert [turn.turn_number for turn in repository.turns] == [1, 2]
    assert [turn.speaker for turn in repository.turns] == [
        TranscriptSpeaker.CALLER,
        TranscriptSpeaker.AGENT,
    ]
    assert [turn.text for turn in repository.turns] == [
        "What services do you provide?",
        "We provide primary and specialty care.",
    ]
    assert len(repository.terminals) == 1
    terminal = repository.terminals[0]
    assert terminal.status.value == "COMPLETED"
    assert terminal.caller_turns == 1
    assert terminal.agent_turns == 1


async def test_successful_call_emits_expected_metrics_once() -> None:
    nova = FakeNovaTransport()
    repository = FakeSessionRepository()
    telemetry = FakeTelemetry()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        repository=repository,
        telemetry=telemetry,
    )
    session.handle_event(_start_event())
    await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
    await nova.output_events.put(
        FinalTranscript(
            speaker=TranscriptSpeaker.CALLER,
            text="First final turn",
            source_event_id="caller-final-metric",
        )
    )
    await nova.output_events.put(
        FinalTranscript(
            speaker=TranscriptSpeaker.AGENT,
            text="Second final turn",
            source_event_id="agent-final-metric",
        )
    )
    assert await asyncio.to_thread(repository.two_turns_written.wait, 1)
    session.handle_event(StopEvent(sequence_number=2))

    await session.close()

    names = [metric.name for metric in telemetry.metrics]
    assert names.count(MetricName.CALLS_STARTED) == 1
    assert names.count(MetricName.CALL_START_TO_FIRST_AUDIO_MS) == 1
    assert names.count(MetricName.CALLS_COMPLETED) == 1
    assert names.count(MetricName.CALL_DURATION_MS) == 1
    assert names.count(MetricName.TRANSCRIPT_TURNS_PERSISTED) == 2
    assert MetricName.CALLS_FAILED not in names


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "continuation"])
@pytest.mark.parametrize("persist_transcripts", [False, True], ids=["counts-only", "with-text"])
async def test_cleanup_drains_final_transcript_emitted_while_nova_closes(
    wrapped: bool, persist_transcripts: bool
) -> None:
    final = FinalTranscript(
        speaker=TranscriptSpeaker.CALLER,
        text="A final phrase before hangup.",
        source_event_id="caller-close-final",
    )
    nova = FakeNovaTransport(events_on_close=[final, final, _usage_event()])
    transport = (
        ContinuingNovaSonicTransport(factory=lambda: nova, rotation_seconds=420)
        if wrapped
        else nova
    )
    repository = FakeSessionRepository()
    session = _session(
        nova=transport,
        queue_max_frames=4,
        repository=repository,
        persist_transcripts=persist_transcripts,
    )
    session.handle_event(_start_event())
    await asyncio.wait_for(nova.started.wait(), timeout=1)
    session.handle_event(StopEvent(sequence_number=2))

    await session.close()

    assert [turn.text for turn in repository.turns] == ([final.text] if persist_transcripts else [])
    assert repository.terminals[0].caller_turns == 1
    assert repository.terminals[0].nova_usage_status == "OBSERVED"


async def test_persistence_write_failure_terminates_only_that_call() -> None:
    repository = FakeSessionRepository(create_error=RuntimeError("synthetic persistence failure"))
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        repository=repository,
    )
    session.handle_event(_start_event())

    await _wait_for_failure(session)

    assert session.snapshot.state is CallSessionState.FAILED
    assert session.snapshot.failure_code == "PERSISTENCE_WRITE_FAILED"
    assert session.snapshot.termination_reason is CallTerminationReason.PERSISTENCE_ERROR
    await session.close()
    assert repository.finish_calls == 0  # An unconfirmed create cannot authorize a final write.


@pytest.mark.parametrize("when", ["before-stop", "during-drain", "full-queue", "timeout"])
async def test_activation_failure_finishes_the_created_session_once(
    when: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()

    class BlockedActivation(FakeSessionRepository):
        def mark_session_active(self, session_id: str, activated_at: str) -> None:
            entered.set()
            assert release.wait(3)
            raise PersistenceError("activation failed")

    repository = BlockedActivation()
    telemetry = FakeTelemetry()
    nova = FakeNovaTransport(
        events_on_close=[
            FinalTranscript(
                speaker=TranscriptSpeaker.CALLER, text="Final turn", source_event_id=str(index)
            )
            for index in range(2 if when == "full-queue" else 0)
        ]
    )
    session = _session(
        nova=nova,
        repository=repository,
        telemetry=telemetry,
        queue_max_frames=4,
        persistence_queue_max_events=2,
        cleanup_timeout_seconds=0.1 if when == "timeout" else 2,
    )
    session.handle_event(_start_event())
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        if when == "before-stop":
            release.set()
            await _wait_for_failure(session)
        else:
            session.handle_event(StopEvent(sequence_number=2))
            if when != "timeout":
                # Release the write only after shutdown is queued, including when
                # the two pending final turns occupy every configured data slot.
                put = session._persistence_queue.put

                async def release_after_stop(command: object) -> None:
                    await put(command)
                    if command is None:
                        release.set()

                monkeypatch.setattr(session._persistence_queue, "put", release_after_stop)
        await asyncio.wait_for(asyncio.gather(session.close(), session.close()), timeout=1)
    finally:
        release.set()

    assert len(repository.sessions) == repository.finish_calls == 1
    terminal = repository.terminals[0]
    assert terminal.session_id == repository.sessions[0].session_id
    assert terminal.cleanup_error_code == session.snapshot.cleanup_error_code
    assert sum(metric.name is MetricName.PERSISTENCE_ERRORS for metric in telemetry.metrics) == 1
    if when == "before-stop":
        assert terminal.status is PersistedSessionStatus.FAILED
        assert terminal.failure_code == "PERSISTENCE_WRITE_FAILED"
        assert terminal.cleanup_error_code is None
    else:
        assert terminal.status is PersistedSessionStatus.COMPLETED
        assert terminal.failure_code is None
        assert terminal.caller_turns == (2 if when == "full-queue" else 0)
        assert terminal.cleanup_error_code == (
            "PERSISTENCE_CLOSE_TIMEOUT" if when == "timeout" else "PERSISTENCE_WRITE_FAILED"
        )


async def test_overflow_during_hangup_finishes_with_cleanup_error_and_drains_accepted_turns() -> (
    None
):
    activated = threading.Event()

    class ActiveStore(FakeSessionRepository):
        def mark_session_active(self, session_id: str, activated_at: str) -> None:
            super().mark_session_active(session_id, activated_at)
            activated.set()

    # The fake emits all three events in one batch. The third cannot fit.
    repository = ActiveStore()
    nova = FakeNovaTransport(
        events_on_close=[
            FinalTranscript(
                speaker=TranscriptSpeaker.AGENT, text="Reply", source_event_id=str(index)
            )
            for index in range(3)
        ]
    )
    session = _session(
        nova=nova, queue_max_frames=4, persistence_queue_max_events=2, repository=repository
    )
    session.handle_event(_start_event())
    assert await asyncio.to_thread(activated.wait, 1)
    session.handle_event(StopEvent(sequence_number=2))
    await asyncio.wait_for(session.close(), timeout=1)

    assert [turn.turn_number for turn in repository.turns] == [1, 2]
    terminal = repository.terminals[0]
    assert terminal.status is PersistedSessionStatus.COMPLETED
    assert terminal.agent_turns == 2
    assert terminal.cleanup_error_code == "PERSISTENCE_QUEUE_OVERFLOW"


async def test_terminal_timeout_does_not_repeat_an_in_flight_write() -> None:
    release, finished = threading.Event(), threading.Event()

    class BlockedFinish(FakeSessionRepository):
        def finish_session(self, terminal: SessionTerminal) -> bool:
            assert release.wait(3)
            result = super().finish_session(terminal)
            finished.set()
            return result

    repository = BlockedFinish()
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        repository=repository,
        cleanup_timeout_seconds=0.1,
    )
    session.handle_event(_start_event())
    assert await asyncio.to_thread(repository.session_created.wait, 1)
    session.handle_event(StopEvent(sequence_number=2))
    try:
        await asyncio.wait_for(session.close(), timeout=1)
        assert session.snapshot.cleanup_error_code == "PERSISTENCE_CLOSE_TIMEOUT"
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 1)
    await session.close()
    assert repository.finish_calls == 1
    assert repository.terminals[0].status is PersistedSessionStatus.COMPLETED


async def test_failed_turn_gets_one_conditional_recovery_without_replacing_first_error() -> None:
    class FailingStore(FakeSessionRepository):
        def append_transcript_turn(self, turn: TranscriptTurn) -> bool:
            raise PersistenceError("turn failed")

        def finish_session(self, terminal: SessionTerminal) -> bool:
            self.finish_calls += 1
            raise PersistenceError("private recovery details", retryable=True)

    nova = FakeNovaTransport()
    repository = FailingStore()
    session = _session(nova=nova, queue_max_frames=4, repository=repository)
    session.handle_event(_start_event())
    await nova.output_events.put(
        FinalTranscript(speaker=TranscriptSpeaker.AGENT, text="Hello", source_event_id="1")
    )
    await _wait_for_failure(session)
    with capture_logs() as events:
        await session.close()
    assert repository.finish_calls == 1
    assert session.failure_code == "PERSISTENCE_WRITE_FAILED"
    assert any(entry["event"] == "persistence_terminal_recovery_failed" for entry in events)
    assert "private recovery details" not in str(events)


async def test_persistence_queue_overflow_fails_instead_of_dropping_turns() -> None:
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        persistence_queue_max_events=1,
    )

    with pytest.raises(CallSessionError) as captured:
        session.handle_event(_start_event())

    assert captured.value.code == "PERSISTENCE_QUEUE_OVERFLOW"
    assert session.snapshot.state is CallSessionState.FAILED
    assert session.snapshot.termination_reason is CallTerminationReason.PERSISTENCE_ERROR
    await session.close()


@pytest.mark.asyncio
async def test_retryable_persistence_rejections_recover_in_fifo_order() -> None:
    def retryable() -> PersistenceError:
        return PersistenceError(
            "SESSION_CREATE_FAILED:ThrottlingException",
            code="ThrottlingException",
            retryable=True,
        )

    repository = FakeSessionRepository(create_errors=[retryable(), retryable()])
    telemetry = FakeTelemetry()
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        repository=repository,
        telemetry=telemetry,
        persistence_max_attempts=3,
        persistence_retry_base_delay_seconds=0.001,
    )

    session.handle_event(_start_event())
    await asyncio.wait_for(asyncio.to_thread(repository.session_created.wait), timeout=1)
    session.handle_event(StopEvent(sequence_number=2))
    await session.close()

    assert repository.create_calls == 3
    assert len(repository.sessions) == 1
    assert len(repository.activations) == 1
    assert session.snapshot.state is CallSessionState.COMPLETED
    retries = [
        metric for metric in telemetry.metrics if metric.name is MetricName.PERSISTENCE_RETRIES
    ]
    assert len(retries) == 2
    assert all(
        {(dimension.name, dimension.value) for dimension in metric.dimensions}
        == {("Environment", "test"), ("Component", "Persistence")}
        for metric in retries
    )


@pytest.mark.asyncio
async def test_retryable_persistence_rejections_fail_after_bounded_attempts() -> None:
    errors = [
        PersistenceError(
            "SESSION_CREATE_FAILED:ProvisionedThroughputExceededException",
            code="ProvisionedThroughputExceededException",
            retryable=True,
        )
        for _ in range(3)
    ]
    repository = FakeSessionRepository(create_errors=errors)
    telemetry = FakeTelemetry()
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        repository=repository,
        telemetry=telemetry,
        persistence_max_attempts=3,
        persistence_retry_base_delay_seconds=0.001,
    )

    session.handle_event(_start_event())
    await _wait_for_failure(session)
    await session.close()

    assert repository.create_calls == 3
    assert session.failure_code == "PERSISTENCE_WRITE_FAILED"
    assert sum(metric.name is MetricName.PERSISTENCE_RETRIES for metric in telemetry.metrics) == 2


@pytest.mark.asyncio
async def test_nonretryable_persistence_failure_is_not_retried() -> None:
    repository = FakeSessionRepository(
        create_error=PersistenceError(
            "SESSION_CREATE_FAILED:ValidationException",
            code="ValidationException",
        )
    )
    telemetry = FakeTelemetry()
    session = _session(
        nova=FakeNovaTransport(),
        queue_max_frames=4,
        repository=repository,
        telemetry=telemetry,
        persistence_max_attempts=3,
        persistence_retry_base_delay_seconds=0.001,
    )

    session.handle_event(_start_event())
    await _wait_for_failure(session)
    await session.close()

    assert repository.create_calls == 1
    assert session.failure_code == "PERSISTENCE_WRITE_FAILED"
    assert all(metric.name is not MetricName.PERSISTENCE_RETRIES for metric in telemetry.metrics)


def _session(
    *,
    nova: NovaSonicTransport,
    queue_max_frames: int,
    outbound_queue_max_frames: int = 4,
    persistence_queue_max_events: int = 100,
    persist_transcripts: bool = True,
    repository: FakeSessionRepository | None = None,
    telemetry: TelemetryPublisher | None = None,
    clock: Callable[[], datetime] = _now,
    cleanup_timeout_seconds: float = 5.0,
    persistence_max_attempts: int = 3,
    persistence_retry_base_delay_seconds: float = 0.1,
    initial_text_prompt: str | None = None,
    idle_timeout_seconds: float | None = None,
    idle_warning_seconds: float = 15,
) -> CallSession:
    logger = cast(FilteringBoundLogger, structlog.get_logger())
    return CallSession(
        logger=logger,
        expected_twilio_account_sid="test-account-sid",
        malformed_frame_limit=1,
        audio_queue_max_frames=queue_max_frames,
        outbound_queue_max_frames=outbound_queue_max_frames,
        nova=nova,
        persona=_PERSONA,
        model_id="amazon.nova-2-sonic-v1:0",
        session_repository=repository or FakeSessionRepository(),
        persistence_queue_max_events=persistence_queue_max_events,
        transcript_retention_days=7,
        persist_transcripts=persist_transcripts,
        initial_text_prompt=initial_text_prompt,
        idle_timeout_seconds=idle_timeout_seconds,
        idle_warning_seconds=idle_warning_seconds,
        telemetry=telemetry,
        environment="test",
        clock=clock,
        cleanup_timeout_seconds=cleanup_timeout_seconds,
        persistence_max_attempts=persistence_max_attempts,
        persistence_retry_base_delay_seconds=persistence_retry_base_delay_seconds,
    )


async def _wait_for_failure(session: CallSession) -> None:
    with pytest.raises(CallSessionError):
        await asyncio.wait_for(session.wait_for_failure(), timeout=1)


def _start_event(*, stream_digit: str = "0") -> StartEvent:
    return StartEvent(
        sequence_number=1,
        stream_sid=f"MZ{stream_digit * 32}",
        call_sid=f"CA{stream_digit * 32}",
        account_sid="test-account-sid",
        media_format=MediaFormat(
            encoding="audio/x-mulaw",
            sample_rate=8_000,
            channels=1,
        ),
    )


def _media_event(*, sequence_number: int, chunk: int) -> MediaEvent:
    return MediaEvent(
        sequence_number=sequence_number,
        chunk=chunk,
        timestamp_ms=chunk * 20,
        payload=encode_twilio_mulaw_payload(b"\x00\x00" * 160),
        track="inbound",
    )


def _usage_event(*, generation: int = 0, tokens: int = 10) -> UsageEvent:
    return UsageEvent(
        session_id="nova-session",
        prompt_name="prompt",
        completion_id="completion",
        delta=TokenUsage(1, 1, 1, 1),
        total=TokenUsage(tokens, 2, 3, 4),
        total_input_tokens=tokens + 2,
        total_output_tokens=7,
        total_tokens=tokens + 9,
        generation=generation,
    )


async def test_terminal_persists_deduplicated_usage_including_close_and_rotation() -> None:
    first = _usage_event()
    nova = FakeNovaTransport(
        events_on_close=[
            first,
            replace(first, total=TokenUsage(15, 2, 3, 4), total_input_tokens=17, total_tokens=24),
            _usage_event(generation=1, tokens=5),
        ]
    )
    repository = FakeSessionRepository()
    session = _session(nova=nova, queue_max_frames=4, repository=repository)
    session.handle_event(_start_event())
    await nova.started.wait()
    await nova.output_events.put(first)
    await nova.output_events.put(ContinuationStarted(generation=1, history_turns=0))

    await session.close()

    terminal = repository.terminals[0]
    assert terminal.nova_input_speech_tokens == 20
    assert terminal.nova_input_text_tokens == 4
    assert terminal.nova_output_speech_tokens == 6
    assert terminal.nova_output_text_tokens == 8
    assert terminal.nova_usage_status == "OBSERVED"
    assert terminal.nova_usage_observed_streams == terminal.nova_usage_expected_streams == 2


@pytest.mark.parametrize(
    ("events", "status"),
    [
        ([], "MISSING"),
        ([_usage_event(), UsageUnavailable()], "PARTIAL"),
        ([_usage_event(), ContinuationStarted(generation=1, history_turns=0)], "PARTIAL"),
    ],
)
async def test_terminal_discloses_missing_or_partial_usage(
    events: list[NovaServerEvent], status: str
) -> None:
    nova = FakeNovaTransport(events_on_close=events)
    repository = FakeSessionRepository()
    session = _session(nova=nova, queue_max_frames=4, repository=repository)
    session.handle_event(_start_event())
    await nova.started.wait()

    await session.close()

    assert repository.terminals[0].nova_usage_status == status


async def test_continuous_silence_is_forwarded_but_warns_once_and_disconnects() -> None:
    nova = FakeNovaTransport()
    repository = FakeSessionRepository()
    session = _session(
        nova=nova,
        queue_max_frames=8,
        repository=repository,
        idle_timeout_seconds=0.04,
        idle_warning_seconds=0.04,
    )
    session.handle_event(_start_event())

    async def silence() -> None:
        sequence = 2
        while not session.closed:
            session.handle_event(_media_event(sequence_number=sequence, chunk=sequence - 1))
            sequence += 1
            await asyncio.sleep(0.005)

    feeder = asyncio.create_task(silence())
    try:
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 1
        assert len(nova.sent_audio) > 1
        assert all(not any(frame) for frame in nova.sent_audio)
        assert session.snapshot.termination_reason is CallTerminationReason.IDLE_TIMEOUT
    finally:
        await feeder
        await session.close()
    assert repository.terminals[0].termination_reason == "IDLE_TIMEOUT"


async def test_sustained_caller_speech_cancels_warning_grace() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=8,
        idle_timeout_seconds=0.12,
        idle_warning_seconds=0.06,
    )
    session.handle_event(_start_event())
    try:
        await asyncio.wait_for(nova.text_sent.wait(), timeout=1)
        voiced = encode_twilio_mulaw_payload(b"\xd0\x07\x30\xf8" * 80)
        for index in range(5):
            session.handle_event(
                replace(_media_event(sequence_number=index + 2, chunk=index + 1), payload=voiced)
            )
        await asyncio.sleep(0.08)
        assert not session.closed
        assert len(nova.sent_text) == 1
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 2
    finally:
        await session.close()


async def test_short_click_does_not_cancel_idle_warning() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        idle_timeout_seconds=0.02,
        idle_warning_seconds=0.04,
    )
    session.handle_event(_start_event())
    try:
        await asyncio.wait_for(nova.text_sent.wait(), timeout=1)
        session.handle_event(
            replace(
                _media_event(sequence_number=2, chunk=1),
                payload=encode_twilio_mulaw_payload(b"\xff\x7f" + b"\x00\x00" * 159),
            )
        )
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 1
    finally:
        await session.close()


async def test_idle_waits_for_assistant_playback_acknowledgement() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        idle_timeout_seconds=0.03,
        idle_warning_seconds=0.03,
    )
    session.handle_event(_start_event())
    try:
        await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
        await nova.output_events.put(CompletionEnded())
        audio = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(audio, TwilioMediaCommand)
        session.record_outbound_sent(audio)
        mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(mark, TwilioMarkCommand)
        session.record_outbound_sent(mark)
        await asyncio.sleep(0.08)
        assert not session.closed
        assert nova.sent_text == []

        session.handle_event(MarkEvent(sequence_number=2, name=mark.name))
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 1
    finally:
        await session.close()


async def test_warning_playback_and_transcript_do_not_extend_its_own_grace() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova,
        queue_max_frames=4,
        idle_timeout_seconds=0.02,
        idle_warning_seconds=0.04,
    )
    session.handle_event(_start_event())
    try:
        await asyncio.wait_for(nova.text_sent.wait(), timeout=1)
        await nova.output_events.put(
            FinalTranscript(
                speaker=TranscriptSpeaker.CALLER,
                text=nova.sent_text[0],
                source_event_id="cross-modal-warning",
            )
        )
        await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
        await nova.output_events.put(CompletionEnded())
        assert isinstance(await session.next_outbound_message(), TwilioMediaCommand)
        assert isinstance(await session.next_outbound_message(), TwilioMarkCommand)
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 1
    finally:
        await session.close()


async def test_idle_timer_waits_for_startup_and_is_cancelled_on_cleanup() -> None:
    nova = FakeNovaTransport(block_start=True)
    session = _session(
        nova=nova,
        queue_max_frames=4,
        idle_timeout_seconds=0.02,
        idle_warning_seconds=0.02,
    )
    session.handle_event(_start_event())
    await asyncio.sleep(0.06)
    assert nova.sent_text == []
    assert not session.closed
    await session.close()
    await asyncio.sleep(0.04)
    assert nova.sent_text == []
    assert all(task.get_name() != "call-idle-guard" for task in asyncio.all_tasks())


async def test_close_cancels_active_idle_guard_without_late_warning() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4, idle_timeout_seconds=0.04)
    session.handle_event(_start_event())
    await nova.started.wait()
    await session.close()
    await asyncio.sleep(0.06)
    assert nova.sent_text == []
    assert all(task.get_name() != "call-idle-guard" for task in asyncio.all_tasks())


async def test_blocked_idle_warning_send_cannot_bypass_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nova = FakeNovaTransport()
    cancelled = asyncio.Event()

    async def blocked_send(text: str) -> None:
        nova.sent_text.append(text)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(nova, "send_text", blocked_send)
    session = _session(
        nova=nova,
        queue_max_frames=4,
        idle_timeout_seconds=0.02,
        idle_warning_seconds=0.02,
    )
    session.handle_event(_start_event())
    try:
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert session.snapshot.termination_reason is CallTerminationReason.IDLE_TIMEOUT
        assert cancelled.is_set()
    finally:
        await session.close()


async def test_usage_summary_is_aggregated_once_without_provider_identifiers() -> None:
    event = replace(
        _usage_event(),
        session_id="private-provider-session",
        prompt_name="private-provider-prompt",
        completion_id="private-provider-completion",
    )
    nova = FakeNovaTransport(events_on_close=[event, event])
    with capture_logs() as logs:
        session = _session(nova=nova, queue_max_frames=4)
        session.handle_event(_start_event())
        await nova.started.wait()
        await session.close()
        await session.close()

    summaries = [entry for entry in logs if "nova_usage_status" in entry]
    assert len(summaries) == 1
    assert summaries[0]["nova_input_speech_tokens"] == 10
    assert summaries[0]["nova_usage_status"] == "OBSERVED"
    assert all("private-provider-" not in str(entry) for entry in logs)


@pytest.mark.parametrize("completion", [True, False], ids=["lost-mark", "lost-completion"])
async def test_missing_playback_signal_still_allows_one_idle_warning(completion: bool) -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova, queue_max_frames=4, idle_timeout_seconds=0.03, idle_warning_seconds=0.03
    )
    session.handle_event(_start_event())
    try:
        await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * 480))
        if completion:
            await nova.output_events.put(CompletionEnded())
        media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(media, TwilioMediaCommand)
        session.record_outbound_sent(media)
        if completion:
            mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
            assert isinstance(mark, TwilioMarkCommand)
            session.record_outbound_sent(mark)
        # Twilio neither acknowledges the mark nor reports further activity.
        assert await asyncio.wait_for(session.next_outbound_message(), timeout=1) is None
        assert len(nova.sent_text) == 1
        assert session.snapshot.termination_reason is CallTerminationReason.IDLE_TIMEOUT
    finally:
        await session.close()


async def test_earlier_mark_cannot_shorten_a_longer_following_response() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova, queue_max_frames=4, idle_timeout_seconds=0.03, idle_warning_seconds=0.03
    )
    session.handle_event(_start_event())
    try:
        marks = []
        for samples in (480, 12_000):
            await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00" * samples))
            await nova.output_events.put(CompletionEnded())
            media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
            assert isinstance(media, TwilioMediaCommand)
            session.record_outbound_sent(media)
            mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
            assert isinstance(mark, TwilioMarkCommand)
            session.record_outbound_sent(mark)
            marks.append(mark)
        session.handle_event(MarkEvent(sequence_number=2, name=marks[0].name))
        await asyncio.sleep(0.35)  # Longer than the mark allowance, shorter than playback.
        assert not nova.sent_text
        session.handle_event(MarkEvent(sequence_number=3, name=marks[1].name))
        await asyncio.wait_for(nova.text_sent.wait(), timeout=0.2)
        assert len(nova.sent_text) == 1
    finally:
        await session.close()


async def test_barge_in_drops_filter_history_and_stale_in_flight_playback() -> None:
    nova = FakeNovaTransport()
    session = _session(
        nova=nova, queue_max_frames=4, idle_timeout_seconds=0.06, idle_warning_seconds=0.03
    )
    session.handle_event(_start_event())
    try:
        await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\xff\x7f" * 12_000))
        stale = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(stale, TwilioMediaCommand)
        await nova.output_events.put(InterruptionStarted(source_event_id="clear"))
        clear = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(clear, TwilioClearCommand)
        # The old frame's WebSocket write completes after clear was enqueued.
        session.record_outbound_sent(stale)
        session.record_outbound_sent(clear)
        await nova.output_events.put(OutputAudio(pcm16le_24khz=bytes(960)))
        await nova.output_events.put(CompletionEnded())
        media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(media, TwilioMediaCommand)
        assert base64.b64decode(media.payload, validate=True) == b"\xff" * 160
        session.record_outbound_sent(media)
        mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(mark, TwilioMarkCommand)
        session.record_outbound_sent(mark)
        await asyncio.wait_for(nova.text_sent.wait(), timeout=0.6)
    finally:
        await session.close()


async def test_subsample_nova_chunks_do_not_send_empty_twilio_frames() -> None:
    nova = FakeNovaTransport()
    session = _session(nova=nova, queue_max_frames=4)
    session.handle_event(_start_event())
    try:
        for _ in range(3):
            await nova.output_events.put(OutputAudio(pcm16le_24khz=b"\x01\x00"))
        await nova.output_events.put(CompletionEnded())
        media = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(media, TwilioMediaCommand)
        assert media.mulaw_bytes == 1
        mark = await asyncio.wait_for(session.next_outbound_message(), timeout=1)
        assert isinstance(mark, TwilioMarkCommand)
    finally:
        await session.close()
