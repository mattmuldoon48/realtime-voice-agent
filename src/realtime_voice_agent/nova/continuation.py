"""Bounded make-before-break continuation for one Nova voice call."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol, runtime_checkable

from realtime_voice_agent.nova.events import (
    CompletionEnded,
    ContinuationFailed,
    ContinuationStarted,
    ContinuationSucceeded,
    InterruptionStarted,
    NovaServerEvent,
    NovaSessionState,
    OutputAudio,
    UsageEvent,
    UsageUnavailable,
)
from realtime_voice_agent.nova.transport import NovaSonicTransport
from realtime_voice_agent.transcript import (
    ConversationHistoryTurn,
    ConversationRole,
    FinalTranscript,
)

NovaTransportFactory = Callable[[], NovaSonicTransport]

_HISTORY_SINGLE_TURN_MAX_BYTES = 51_200
_HISTORY_TOTAL_MAX_BYTES = 204_800
_AUDIO_BUFFER_MAX_BYTES = 96_000
_EVENT_QUEUE_MAX_ITEMS = 256
_STARTUP_TIMEOUT_SECONDS = 10.0
_HANDOFF_TIMEOUT_SECONDS = 1.0
_RETIRE_TIMEOUT_SECONDS = 2.0
_PLAYBACK_EVENTS = (OutputAudio, CompletionEnded, InterruptionStarted)


@runtime_checkable
class _HistoryWriter(Protocol):
    """Optional for transports that only ever serve short, single-stream calls."""

    async def append_history(self, history: tuple[ConversationHistoryTurn, ...]) -> None: ...


@dataclass(slots=True)
class _Handoff:
    """Changes to the authoritative stream after the initial history snapshot."""

    remaining_history_bytes: int
    turns: list[ConversationHistoryTurn] = field(default_factory=list)
    unfinalized_audio_bytes: int = 0

    def remember(self, turn: ConversationHistoryTurn) -> None:
        self.remaining_history_bytes -= _history_turn_size(turn)
        if self.remaining_history_bytes >= 0:
            self.turns.append(turn)
        if turn.role is ConversationRole.USER:
            self.unfinalized_audio_bytes = 0


@dataclass(frozen=True, slots=True)
class _Playback:
    generation: int
    event: OutputAudio | CompletionEnded | InterruptionStarted


@dataclass(frozen=True, slots=True)
class _ReaderFailure:
    generation: int
    error: Exception


type _QueuedEvent = NovaServerEvent | _Playback | _ReaderFailure | None


class ContinuingNovaSonicTransport:
    """Rotate Nova streams without changing the owning Twilio call session."""

    def __init__(
        self,
        *,
        factory: NovaTransportFactory,
        rotation_seconds: float,
        history_max_bytes: int = _HISTORY_TOTAL_MAX_BYTES,
        audio_buffer_max_bytes: int = _AUDIO_BUFFER_MAX_BYTES,
    ) -> None:
        if rotation_seconds <= 0:
            raise ValueError("rotation_seconds must be positive")
        if rotation_seconds > 450:
            raise ValueError("rotation_seconds must be at most 450")
        if history_max_bytes <= 0:
            raise ValueError("history_max_bytes must be positive")
        if audio_buffer_max_bytes <= 0 or audio_buffer_max_bytes % 2:
            raise ValueError("audio_buffer_max_bytes must be positive and sample-aligned")

        self._factory = factory
        self._rotation_seconds = rotation_seconds
        self._history_max_bytes = history_max_bytes
        self._audio_buffer_max_bytes = audio_buffer_max_bytes
        self._active = factory()
        self._pending: NovaSonicTransport | None = None
        self._retiring: NovaSonicTransport | None = None
        self._system_prompt: str | None = None
        self._generation = 0
        self._audio_started = False
        self._closed = False
        self._readers_drained = False
        self._drain_warning: UsageUnavailable | None = None
        self._rotation_failed = False
        self._handoff: _Handoff | None = None
        self._history: deque[ConversationHistoryTurn] = deque()
        self._history_bytes = 0
        self._history_source_ids: set[str] = set()
        self._rolling_audio: deque[bytes] = deque()
        self._rolling_audio_bytes = 0
        self._events: asyncio.Queue[_QueuedEvent] = asyncio.Queue(maxsize=_EVENT_QUEUE_MAX_ITEMS)
        self._route_lock = asyncio.Lock()
        self._rotation_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._reader_tasks: dict[asyncio.Task[None], NovaSonicTransport] = {}
        self._rotation_task: asyncio.Task[None] | None = None

    @property
    def state(self) -> NovaSessionState:
        """Return the active underlying stream state."""
        if self._closed:
            return NovaSessionState.CLOSED
        return self._active.state

    async def start(
        self,
        *,
        system_prompt: str,
        history: tuple[ConversationHistoryTurn, ...] = (),
    ) -> None:
        """Start the initial generation and its bounded rotation timer."""
        if self._system_prompt is not None:
            raise RuntimeError("Nova continuation transport has already started")
        self._system_prompt = system_prompt
        for turn in history:
            self._append_history(turn)
        await self._active.start(system_prompt=system_prompt, history=tuple(self._history))
        self._start_reader(self._active, generation=0)
        self._rotation_task = asyncio.create_task(
            self._rotation_loop(),
            name="nova-continuation-timer",
        )

    async def send_text(self, text: str) -> None:
        """Route an interactive text turn to the currently active stream."""
        async with self._route_lock:
            await self._active.send_text(text)

    async def start_audio_input(self) -> None:
        """Open audio input on the initial active stream."""
        async with self._route_lock:
            await self._active.start_audio_input()
            self._audio_started = True

    async def send_audio(self, pcm16le_16khz: bytes) -> None:
        """Route one input chunk and retain only the most recent three seconds."""
        async with self._route_lock:
            if self._handoff is not None:
                self._handoff.unfinalized_audio_bytes += len(pcm16le_16khz)
            self._append_rolling_audio(pcm16le_16khz)
            await self._active.send_audio(pcm16le_16khz)

    async def events(self) -> AsyncIterator[NovaServerEvent]:
        """Yield current conversational output and usage from every generation."""
        while not (self._readers_drained and self._events.empty()):
            item = await self._events.get()
            if item is None:
                break
            if isinstance(item, _ReaderFailure):
                if item.generation == self._generation and not self._closed:
                    raise item.error
                continue
            # A blocked enqueue may finish after cutover or shutdown.
            if isinstance(item, _Playback):
                if not self._closed and item.generation == self._generation:
                    yield item.event
                continue
            yield item
        if self._drain_warning is not None:
            warning, self._drain_warning = self._drain_warning, None
            yield warning

    async def finish_input(self) -> None:
        """Finish only the currently active input content block."""
        async with self._route_lock:
            await self._active.finish_input()

    async def close(self) -> None:
        """Idempotently stop rotation, readers, and every live generation."""
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            # Free capacity for final transcripts and usage, preserving their FIFO order.
            for _ in range(self._events.qsize()):
                item = self._events.get_nowait()
                if not isinstance(item, _Playback):
                    self._events.put_nowait(item)

            try:
                await self._close_generations()
            except asyncio.CancelledError:
                # The call's cleanup deadline can expire while a provider close is blocked.
                self._drain_warning = UsageUnavailable(generation=self._generation)
                for task in self._reader_tasks:
                    task.cancel()
                raise
            finally:
                # Wake a waiting consumer without blocking on a full queue.
                self._readers_drained = True
                if self._events.empty():
                    self._events.put_nowait(None)

    async def _close_generations(self) -> None:
        rotation_task = self._rotation_task
        if rotation_task is not None and rotation_task is not asyncio.current_task():
            rotation_task.cancel()

        async with self._route_lock:
            transports = {id(self._active): self._active}
            if self._pending is not None:
                transports[id(self._pending)] = self._pending
            if self._retiring is not None:
                transports[id(self._retiring)] = self._retiring
            self._pending = None
            self._retiring = None

        results = await asyncio.gather(
            *(transport.close() for transport in transports.values()),
            return_exceptions=True,
        )
        if rotation_task is not None and rotation_task is not asyncio.current_task():
            await asyncio.gather(rotation_task, return_exceptions=True)
        reader_tasks = tuple(self._reader_tasks)
        await self._drain_readers(reader_tasks)
        self._reader_tasks.clear()

        error = next((result for result in results if isinstance(result, Exception)), None)
        if error is not None:
            raise error

    async def _rotation_loop(self) -> None:
        try:
            while not self._closed and not self._rotation_failed:
                await asyncio.sleep(self._rotation_seconds)
                await self._rotate()
        except asyncio.CancelledError:
            raise

    async def _rotate(self) -> None:
        async with self._rotation_lock:
            if self._closed or self._rotation_failed:
                return
            system_prompt = self._system_prompt
            if system_prompt is None:
                raise RuntimeError("Nova continuation transport has not started")

            next_generation = self._generation + 1
            history = tuple(self._history)
            handoff = _Handoff(self._history_max_bytes - self._history_bytes)
            self._handoff = handoff
            activated = asyncio.Event()
            phase: Literal["STARTUP", "HANDOFF"] = "STARTUP"
            try:
                await self._events.put(
                    ContinuationStarted(generation=next_generation, history_turns=len(history))
                )
                replacement = self._factory()
                self._pending = replacement
                async with asyncio.timeout(_STARTUP_TIMEOUT_SECONDS):
                    await replacement.start(system_prompt=system_prompt, history=history)
                    reader = self._start_reader(
                        replacement, generation=next_generation, activated=activated
                    )
                phase = "HANDOFF"
                async with asyncio.timeout(_HANDOFF_TIMEOUT_SECONDS):
                    buffered_bytes = await self._switch(
                        replacement, next_generation, reader, handoff
                    )
            except asyncio.CancelledError:
                # close() owns the pending provider when it cancels the timer.
                if not self._closed and self._pending is not None:
                    self._rotation_failed = True
                    activated.set()
                    await self._retire(self._pending)
                    self._pending = None
                raise
            except Exception:
                self._rotation_failed = True
                self._handoff = None
                activated.set()
                if self._pending is not None:
                    await self._retire(self._pending)
                    self._pending = None
                await self._events.put(ContinuationFailed(generation=next_generation, phase=phase))
                return
            finally:
                self._handoff = None
                activated.set()

            retiring = self._retiring
            if retiring is None:
                return  # Concurrent shutdown collected the old provider.
            cleanup_failed = not await self._retire(retiring)
            self._retiring = None
            await self._events.put(
                ContinuationSucceeded(
                    generation=next_generation,
                    history_turns=len(history) + len(handoff.turns),
                    buffered_pcm16_bytes=buffered_bytes,
                    retired_cleanup_failed=cleanup_failed,
                )
            )

    async def _retire(self, transport: NovaSonicTransport) -> bool:
        # A provider may close its input without ever returning output EOF.
        # Stop its reader after the same deadline instead of leaking one per rotation.
        readers = [t for t, owner in self._reader_tasks.items() if owner is transport]
        try:
            async with asyncio.timeout(_RETIRE_TIMEOUT_SECONDS):
                await transport.close()
                if readers:
                    await asyncio.wait(readers)
        except Exception:
            for reader in readers:
                reader.cancel()
            return False
        return True

    @staticmethod
    async def _catch_up(transport: NovaSonicTransport, handoff: _Handoff) -> None:
        # Keep sending only new FINAL blocks. Interactive text would ask Nova
        # to answer a second time and cannot preserve the original speaker.
        sent = 0
        while True:
            # Buffered writes may not suspend. Let the old reader process ready
            # turns before sealing history, including after each catch-up batch.
            await asyncio.sleep(0)
            if handoff.remaining_history_bytes < 0:
                raise RuntimeError("Replacement history incomplete")
            if sent == len(handoff.turns):
                return
            if not isinstance(transport, _HistoryWriter):
                raise RuntimeError("Replacement cannot accept additional history")
            delta = tuple(handoff.turns[sent:])
            await transport.append_history(delta)
            sent += len(delta)

    async def _switch(
        self,
        replacement: NovaSonicTransport,
        generation: int,
        reader: asyncio.Task[None],
        handoff: _Handoff,
    ) -> int:
        # Audio must follow all noninteractive history. A FINAL arriving once
        # interactive input starts can no longer be inserted in that sequence.
        async with self._route_lock:
            await self._catch_up(replacement, handoff)
            if reader.done() or self._closed:
                raise RuntimeError("Replacement reader ended before audio input")
            if handoff.unfinalized_audio_bytes > self._audio_buffer_max_bytes:
                raise RuntimeError("Replacement audio overran the replay window")
            sent_turns = len(handoff.turns)
            if self._audio_started:
                await replacement.start_audio_input()
            buffered_audio = b"".join(self._rolling_audio)
            if buffered_audio:
                await replacement.send_audio(buffered_audio)
            # Surface ready EOF and late FINAL events before committing the switch.
            await asyncio.sleep(0)
            if reader.done() or self._closed:
                raise RuntimeError("Replacement reader ended before handoff")
            if len(handoff.turns) != sent_turns or handoff.remaining_history_bytes < 0:
                raise RuntimeError("History changed after replacement audio opened")
            self._retiring = self._active
            self._active = replacement
            self._pending = None
            self._generation = generation
            return len(buffered_audio)

    def _start_reader(
        self,
        transport: NovaSonicTransport,
        *,
        generation: int,
        activated: asyncio.Event | None = None,
    ) -> asyncio.Task[None]:
        task = asyncio.create_task(
            self._read_generation(transport, generation=generation, activated=activated),
            name=f"nova-generation-{generation}-reader",
        )
        self._reader_tasks[task] = transport
        task.add_done_callback(lambda done: self._reader_tasks.pop(done, None))
        return task

    async def _read_generation(
        self,
        transport: NovaSonicTransport,
        *,
        generation: int,
        activated: asyncio.Event | None,
    ) -> None:
        try:
            async for event in transport.events():
                if isinstance(event, (UsageEvent, UsageUnavailable)):
                    await self._events.put(replace(event, generation=generation))
                    continue
                if activated is not None:
                    # Early replacement output is usable only after successful cutover.
                    await activated.wait()
                    activated = None
                if generation != self._generation:
                    continue
                if self._closed:
                    # The session still counts final turns during shutdown. No more replay.
                    if not isinstance(event, FinalTranscript):
                        continue
                elif isinstance(event, FinalTranscript):
                    if event.source_event_id in self._history_source_ids:
                        continue
                    self._append_history(ConversationHistoryTurn.from_final_transcript(event))
                if isinstance(event, _PLAYBACK_EVENTS):
                    await self._events.put(_Playback(generation, event))
                else:
                    await self._events.put(event)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            await self._events.put(UsageUnavailable(generation=generation))
            if not self._closed and generation == self._generation:
                await self._events.put(_ReaderFailure(generation=generation, error=error))
        else:
            if not self._closed and generation == self._generation:
                await self._events.put(
                    _ReaderFailure(
                        generation=generation,
                        error=RuntimeError("Active Nova generation ended unexpectedly"),
                    )
                )

    def _append_history(self, turn: ConversationHistoryTurn) -> None:
        if turn.source_event_id in self._history_source_ids:
            return
        bounded = _bounded_turn(turn)
        if self._handoff is not None:
            self._handoff.remember(bounded)
        size = _history_turn_size(bounded)
        if size > self._history_max_bytes:
            return
        self._history.append(bounded)
        self._history_source_ids.add(bounded.source_event_id)
        self._history_bytes += size
        while self._history and self._history_bytes > self._history_max_bytes:
            removed = self._history.popleft()
            self._history_source_ids.discard(removed.source_event_id)
            self._history_bytes -= _history_turn_size(removed)

    def _append_rolling_audio(self, audio: bytes) -> None:
        if not audio:
            return
        if len(audio) > self._audio_buffer_max_bytes:
            audio = audio[-self._audio_buffer_max_bytes :]
            if len(audio) % 2:
                audio = audio[1:]
        self._rolling_audio.append(audio)
        self._rolling_audio_bytes += len(audio)
        while self._rolling_audio and self._rolling_audio_bytes > self._audio_buffer_max_bytes:
            removed = self._rolling_audio.popleft()
            excess = self._rolling_audio_bytes - self._audio_buffer_max_bytes
            if excess < len(removed):
                self._rolling_audio.appendleft(removed[excess:])
            self._rolling_audio_bytes -= min(excess, len(removed))

    async def _drain_readers(self, tasks: tuple[asyncio.Task[None], ...]) -> None:
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=1.0)
        if pending:
            self._drain_warning = UsageUnavailable(generation=self._generation)
        for task in pending:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _bounded_turn(turn: ConversationHistoryTurn) -> ConversationHistoryTurn:
    content = turn.text.encode("utf-8")
    if len(content) <= _HISTORY_SINGLE_TURN_MAX_BYTES:
        return turn
    marker = "... [truncated]"
    marker_bytes = marker.encode("utf-8")
    text = content[: _HISTORY_SINGLE_TURN_MAX_BYTES - len(marker_bytes)].decode(
        "utf-8",
        errors="ignore",
    )
    return ConversationHistoryTurn(
        role=turn.role,
        text=f"{text}{marker}",
        source_event_id=turn.source_event_id,
    )


def _history_turn_size(turn: ConversationHistoryTurn) -> int:
    return len(turn.text.encode("utf-8")) + len(turn.role.value.encode("ascii"))
