"""Exercise signed demo calls in process with scripted audio and no cloud clients."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import struct
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import Mock

import httpx
import structlog
from pydantic_settings import PydanticBaseSettingsSource
from twilio.request_validator import RequestValidator

from realtime_voice_agent.admin.cli import PersonaCatalog
from realtime_voice_agent.audio.codecs import (
    decode_twilio_mulaw_payload,
    encode_twilio_mulaw_payload,
)
from realtime_voice_agent.config import AppSettings
from realtime_voice_agent.main import create_app
from realtime_voice_agent.nova.events import (
    CompletionEnded,
    InterruptionStarted,
    NovaServerEvent,
    NovaSessionState,
    OutputAudio,
)
from realtime_voice_agent.persistence.demo_budget import InMemoryDemoBudgetStore
from realtime_voice_agent.persistence.models import Persona
from realtime_voice_agent.persistence.ports import PersistenceStore
from realtime_voice_agent.transcript import (
    ConversationHistoryTurn,
    FinalTranscript,
    TranscriptSpeaker,
)

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("single", "follow_up", "interrupt", "silence", "menu_retry", "disconnect")
BASE = "https://evaluation.invalid"
WS = "wss://evaluation.invalid/media"
SIGNER = RequestValidator("offline-example")
CALL = "CA" + "1" * 32
STREAM = "MZ" + "2" * 32
FRAMES = 6


class OfflineSettings(AppSettings):
    """Ignore credentials, runtime limits and logging targets from the host."""

    @classmethod
    def settings_customise_sources(
        cls, settings_cls: type, **sources: PydanticBaseSettingsSource
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (sources["init_settings"],)


def settings() -> OfflineSettings:
    return OfflineSettings(
        _env_file=None,
        app_env="evaluation",
        aws_region="us-east-1",
        twilio_account_sid="offline-account",
        twilio_auth_token="offline-example",  # noqa: S106 - synthetic in-process signatures
        public_base_url=BASE,
        demo_mode_enabled=True,
        demo_global_concurrency_limit=1,
        demo_persist_transcripts=False,
        cloudwatch_enabled=False,
        log_level="CRITICAL",
    )


def catalog() -> dict[str, Persona]:
    source = PersonaCatalog.model_validate_json((ROOT / "config/personas.example.json").read_text())
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    return {
        row.persona_id: Persona(
            **row.model_dump(),
            version=1,
            active=index == 0,
            created_at=timestamp,
            updated_at=timestamp,
        )
        for index, row in enumerate(source.personas)
    }


class CheckFailed(Exception):
    """Only fixed check labels are exported. No caller data or exception strings."""


def require(condition: bool, check: str) -> None:
    if not condition:
        raise CheckFailed(check)


def tone(rate: int, hz: int) -> bytes:
    # One 20 ms packet. Integer periods avoid discontinuities between copies.
    return b"".join(
        struct.pack("<h", round(6000 * math.sin(2 * math.pi * hz * n / rate)))
        for n in range(rate // 50)
    )


class ScriptedNova:
    """Reply only after receiving the expected input frames through the real bridge."""

    def __init__(self, scenario: str) -> None:
        self.scenario = scenario
        self.state = NovaSessionState.NEW
        self.prompt = ""
        self.frames = 0
        self.interrupted_at = 0
        self.output: asyncio.Queue[NovaServerEvent | None] = asyncio.Queue()
        self.audio = OutputAudio(pcm16le_24khz=tone(24_000, 750))
        self.received = asyncio.Event()

    async def start(
        self, *, system_prompt: str, history: tuple[ConversationHistoryTurn, ...] = ()
    ) -> None:
        self.state = NovaSessionState.ACTIVE
        self.prompt = system_prompt

    async def start_audio_input(self) -> None:
        pass

    async def send_text(self, text: str) -> None:
        require(text == "Hello", "greeting")
        self.output.put_nowait(self.audio)
        self.output.put_nowait(CompletionEnded())

    async def send_audio(self, pcm16le_16khz: bytes) -> None:
        require(len(pcm16le_16khz) in (638, 640), "input_format")
        # These fixtures contain either an exact digital zero or a continuous tone.
        require(any(pcm16le_16khz) == (self.scenario != "silence"), "input_signal")
        self.frames += 1
        if self.frames % FRAMES:
            return
        self.received.set()
        if self.scenario == "silence":
            return
        turn = self.frames // FRAMES
        if self.scenario == "interrupt" and turn == 1:
            self.interrupted_at = perf_counter_ns()
            self.output.put_nowait(InterruptionStarted("interrupt"))
        for speaker in TranscriptSpeaker:
            event = FinalTranscript(speaker, "Synthetic turn", f"{turn}-{speaker}")
            self.output.put_nowait(event)
            if self.scenario == "follow_up":
                self.output.put_nowait(event)  # exercise duplicate source IDs
        self.output.put_nowait(self.audio)
        self.output.put_nowait(CompletionEnded())

    async def events(self) -> AsyncIterator[NovaServerEvent]:
        while (event := await self.output.get()) is not None:
            yield event

    async def finish_input(self) -> None:
        pass

    async def close(self) -> None:
        self.state = NovaSessionState.CLOSED
        self.output.put_nowait(None)


@dataclass
class Result:
    persona: str
    scenario: str
    repetition: int
    failure: str | None = None
    greeting_ms: float | None = None
    reply_ms: float | None = None
    clear_ms: float | None = None


def elapsed(start: int) -> float:
    return round((perf_counter_ns() - start) / 1_000_000, 4)


async def reserve(client: httpx.AsyncClient, digit: str, scenario: str) -> str:
    async def post(path: str, **fields: str) -> str:
        data = {"CallSid": CALL, **fields}
        response = await client.post(
            path,
            data=data,
            headers={"X-Twilio-Signature": SIGNER.compute_signature(BASE + path, data)},
        )
        require(response.status_code == 200, "webhook")
        return response.text

    require("<Gather" in await post("/voice"), "menu")
    if scenario == "menu_retry":
        require("<Gather" in await post("/select-persona", Digits="9"), "invalid_digit")
    response = await post("/select-persona", Digits=digit)
    match = re.search(r'<Parameter name="demoReservation" value="([^"]+)"', response)
    if not match:
        raise CheckFailed("reservation")
    return match.group(1)


class MediaClient:
    """In-memory ASGI socket. Each scenario has an outer timeout, including teardown."""

    def __init__(self) -> None:
        self.incoming: asyncio.Queue[dict] = asyncio.Queue()
        self.outgoing: asyncio.Queue[dict] = asyncio.Queue()
        self.sequence = 0
        self.scope = {
            "type": "websocket",
            "scheme": "wss",
            "path": "/media",
            "query_string": b"",
            "headers": [(b"x-twilio-signature", SIGNER.compute_signature(WS, {}).encode())],
        }

    def send(self, event: str, **fields: object) -> None:
        if event != "connected":
            self.sequence += 1
            fields["sequenceNumber"] = str(self.sequence)
        self.incoming.put_nowait(
            {"type": "websocket.receive", "text": json.dumps({"event": event, **fields})}
        )

    async def receive(self, expected: str) -> dict:
        packet = await self.outgoing.get()
        require(packet["type"] == "websocket.send", "unexpected_close")
        frame = json.loads(packet["text"])
        require(frame["event"] == expected and frame["streamSid"] == STREAM, "output_order")
        if expected == "media":
            pcm = decode_twilio_mulaw_payload(frame["media"]["payload"])
            require(len(pcm) == 320 and any(pcm), "output_format")
        return frame

    async def play(self, result: Result, token: str, nova: ScriptedNova) -> None:
        self.incoming.put_nowait({"type": "websocket.connect"})
        require((await self.outgoing.get())["type"] == "websocket.accept", "handshake")
        self.send("connected", protocol="Call", version="1.0.0")
        started = perf_counter_ns()
        self.send(
            "start",
            start={
                "streamSid": STREAM,
                "callSid": CALL,
                "accountSid": "offline-account",
                "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
                "customParameters": {"demoReservation": token},
            },
        )
        await self.receive("media")
        result.greeting_ms = elapsed(started)
        mark = (await self.receive("mark"))["mark"]
        if result.scenario != "interrupt":
            self.send("mark", mark=mark)

        for turn in range(2 if result.scenario == "follow_up" else 1):
            hz = 300 + 50 * ((result.repetition + turn) % 14)
            pcm = bytes(320) if result.scenario == "silence" else tone(8000, hz)
            payload = encode_twilio_mulaw_payload(pcm)
            for packet in range(FRAMES):
                index = turn * FRAMES + packet
                sent = perf_counter_ns()
                self.send(
                    "media",
                    media={
                        "chunk": str(index + 1),
                        "timestamp": str(index * 20),
                        "payload": payload,
                    },
                )
            if result.scenario == "silence":
                await nova.received.wait()
                break
            if result.scenario == "interrupt":
                await self.receive("clear")
                require(nova.interrupted_at > 0, "interruption")
                result.clear_ms = elapsed(nova.interrupted_at)
                self.send("mark", mark=mark)  # delayed echo for the interrupted greeting
            await self.receive("media")
            if turn == 0:
                result.reply_ms = elapsed(sent)
            self.send("mark", mark=(await self.receive("mark"))["mark"])

        if result.scenario == "disconnect":
            self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1001})
        else:
            self.send("stop")
            closed = await self.outgoing.get()
            require(closed["type"] == "websocket.close" and closed["code"] == 1000, "stop")


async def exercise(result: Result, digit: str, personas: dict[str, Persona]) -> None:
    config = settings()
    nova = ScriptedNova(result.scenario)
    store = Mock(spec_set=PersistenceStore)
    store.get_persona.side_effect = personas.get
    store.finish_session.return_value = True
    app = create_app(
        config,
        nova_transport_factory=lambda _: nova,
        persistence_store=store,
        demo_budget_store=InMemoryDemoBudgetStore(config.to_demo_runtime_config()),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=BASE, trust_env=False
        ) as client,
    ):
        token = await reserve(client, digit, result.scenario)
        socket = MediaClient()
        route = asyncio.create_task(app(socket.scope, socket.incoming.get, socket.outgoing.put))
        try:
            await socket.play(result, token, nova)
            await route
        finally:
            if not route.done():
                route.cancel()
            await asyncio.gather(route, return_exceptions=True)

        require(not app.state.demo_admission.busy(), "lease_release")
        require(store.create_session.call_count == store.finish_session.call_count == 1, "records")
        start = store.create_session.call_args.args[0]
        end = store.finish_session.call_args.args[0]
        expected = personas[result.persona]
        require(
            start.persona == expected.snapshot() and nova.prompt == expected.system_prompt, "route"
        )
        require(not store.append_transcript_turn.called, "retention")
        disconnected = result.scenario == "disconnect"
        turns = {"silence": 0, "follow_up": 2}.get(result.scenario, 1)
        require(end.status.value == ("DISCONNECTED" if disconnected else "COMPLETED"), "outcome")
        require(end.cleanup_error_code is None and end.failure_code is None, "cleanup")
        require(end.caller_turns == end.agent_turns == turns, "final_turns")
        require(end.nova_input_frames == max(1, turns) * FRAMES, "input_frames")
        completed = app.state.demo_status.metrics()["completed"]
        require(completed == int(bool(turns) and not disconnected), "conversation_count")
        require(nova.state is NovaSessionState.CLOSED, "provider_close")


def distribution(values: list[float]) -> dict:
    """Nearest-rank p95. Failures and inapplicable measurements are never zeros."""
    if not values:
        return {"n": 0, "median": None, "p95": None}
    return {
        "n": len(values),
        "median": round(median(values), 4),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def summarize(rows: list[Result]) -> dict:
    passed = [r for r in rows if r.failure is None]
    return {
        "scenarios": len(rows),
        "passed": len(passed),
        "failed": len(rows) - len(passed),
        "timeouts": sum(r.failure == "timeout" for r in rows),
        "greeting_ms": distribution([r.greeting_ms for r in passed if r.greeting_ms is not None]),
        "reply_ms": distribution([r.reply_ms for r in passed if r.reply_ms is not None]),
        "clear_ms": distribution([r.clear_ms for r in passed if r.clear_ms is not None]),
    }


async def evaluate(repeats: int, deadline_seconds: float) -> dict:
    # Application lifespan configures process-wide logging. Leave an embedding
    # test runner with its original filters, even if a call raises or is cancelled.
    previous = structlog.get_config() if structlog.is_configured() else None
    try:
        return await _run_matrix(repeats, deadline_seconds)
    finally:
        if previous is None:
            structlog.reset_defaults()
        else:
            structlog.configure(**previous)


async def _run_matrix(repeats: int, deadline_seconds: float) -> dict:
    personas = catalog()
    choices = settings().to_demo_runtime_config().persona_choices
    require({c.persona_id for c in choices} == set(personas), "catalog_mismatch")
    results: list[Result] = []
    for index in range(repeats):
        for scenario in SCENARIOS:
            for choice in choices:
                result = Result(choice.persona_id, scenario, index + 1)
                try:
                    async with asyncio.timeout(deadline_seconds):
                        await exercise(result, choice.digit, personas)
                except TimeoutError:
                    result.failure = "timeout"
                except CheckFailed as error:
                    result.failure = str(error)
                except Exception:
                    result.failure = "unexpected_error"
                results.append(result)
    return {
        "schema_version": 1,
        "version": version("realtime-voice-agent"),
        "mode": "in_process_scripted",
        "repeats": repeats,
        "deadline_seconds": deadline_seconds,
        "overall": summarize(results),
        "by_persona": {
            key: summarize([row for row in results if row.persona == key]) for key in personas
        },
        "by_scenario": {
            key: summarize([row for row in results if row.scenario == key]) for key in SCENARIOS
        },
        "samples": [asdict(row) for row in results],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1, help="Runs of each persona and scenario")
    parser.add_argument("--timeout", type=float, default=3.0, help="Seconds allowed per case")
    parser.add_argument("--output", type=Path, help="Write sanitized JSON including sample timings")
    args = parser.parse_args()
    if not (1 <= args.repeats <= 100 and 0 < args.timeout <= 60):
        parser.error("Use 1-100 repeats and a timeout greater than 0 and at most 60 seconds")
    report = asyncio.run(evaluate(args.repeats, args.timeout))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    summary = report["overall"]
    print(f"Scripted in-process scenarios: {summary['passed']}/{summary['scenarios']} passed")
    for key in ("greeting_ms", "reply_ms", "clear_ms"):
        m = summary[key]
        print(f"{key}  n={m['n']}  median={m['median']}  p95={m['p95']}")
    for row in report["samples"]:
        if row["failure"]:
            print(row["persona"], row["scenario"], row["repetition"], row["failure"])
    return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
