"""Scripted calls use the public ASGI interface without requiring live providers."""

import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import ModuleType

import pytest
import structlog


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    def deny(*args, **kwargs):
        pytest.fail("Offline evaluations must never make network requests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setenv("CLOUDWATCH_ENABLED", "true")
    monkeypatch.setenv("DEMO_PERSONA_CHOICES", "1:ignore-host-overrides")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "ignore-host-values")
    path = Path(__file__).resolve().parents[2] / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("evaluate", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_cli_exercises_all_personas_without_credentials(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "results" / "sample.json"
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--output", str(target)])
    logging_config = structlog.get_config()
    configured = structlog.is_configured()
    assert runner.main() == 0
    assert structlog.is_configured() == configured
    assert structlog.get_config() == logging_config
    text = target.read_text()
    data = json.loads(text)
    summary = data["overall"]
    assert summary["scenarios"] == summary["passed"] == len(data["samples"]) == 24
    assert summary["greeting_ms"]["n"] == 24
    assert summary["reply_ms"]["n"] == 20
    assert summary["clear_ms"]["n"] == 4
    assert summary["timeouts"] == 0
    assert all(row["passed"] == 6 for row in data["by_persona"].values())
    assert all(row["passed"] == 4 for row in data["by_scenario"].values())
    assert all(
        value not in text
        for value in (runner.CALL, runner.STREAM, "Synthetic turn", "offline-example", "payload")
    )


def test_distribution_reports_nearest_rank_and_excludes_failed_cases(runner: ModuleType) -> None:
    assert runner.distribution([]) == {"n": 0, "median": None, "p95": None}
    assert runner.distribution(list(range(1, 21))) == {"n": 20, "median": 10.5, "p95": 19}
    result = runner.summarize(
        [
            runner.Result("guide", "single", 1, greeting_ms=1.0),
            runner.Result("guide", "single", 2, failure="timeout", greeting_ms=100.0),
        ]
    )
    assert result["failed"] == result["timeouts"] == 1
    assert result["greeting_ms"] == {"n": 1, "median": 1.0, "p95": 1.0}


def test_failure_is_bounded_sanitized_and_exits_nonzero(
    runner: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def fail(result, digit, personas):
        if result.scenario == "interrupt":
            raise TimeoutError
        raise RuntimeError("sensitive diagnostic")

    target = tmp_path / "failed.json"
    monkeypatch.setattr(runner, "exercise", fail)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--output", str(target)])
    assert runner.main() == 1
    report = target.read_text()
    assert "sensitive diagnostic" not in report
    summary = json.loads(report)["overall"]
    assert summary["timeouts"] == 4
    assert summary["failed"] == 24
    assert summary["greeting_ms"]["n"] == 0


def test_portfolio_numbers_recompute_from_offline_samples(runner: ModuleType) -> None:
    source = Path(__file__).resolve().parents[2] / "site" / "evaluation.json"
    report = json.loads(source.read_text())
    rows = [runner.Result(**sample) for sample in report["samples"]]
    assert report["overall"] == runner.summarize(rows)
    assert report["by_persona"] == {
        key: runner.summarize([r for r in rows if r.persona == key]) for key in runner.catalog()
    }
    assert report["by_scenario"] == {
        key: runner.summarize([r for r in rows if r.scenario == key]) for key in runner.SCENARIOS
    }


@pytest.mark.parametrize("scenario", ["single", "silence"])
async def test_provider_rejects_swapped_speech_and_silence(
    runner: ModuleType, scenario: str
) -> None:
    nova = runner.ScriptedNova(scenario)
    wrong_signal = runner.tone(16_000, 500) if scenario == "silence" else bytes(640)
    with pytest.raises(runner.CheckFailed, match="input_signal"):
        await nova.send_audio(wrong_signal)
    assert nova.frames == 0
