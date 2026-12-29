"""Synthetic aggregate usage only. The estimator uses no APIs or pricing lookups."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

run = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/estimate_cost.py"))["run"]
_USAGE = {
    "nova_input_speech_tokens": 1000,
    "nova_input_text_tokens": 2000,
    "nova_output_speech_tokens": 3000,
    "nova_output_text_tokens": 4000,
    "nova_usage_status": "OBSERVED",
    "nova_usage_observed_streams": 1,
    "nova_usage_expected_streams": 1,
}
_RATES = [
    "--input-speech-per-million",
    "1",
    "--input-text-per-million",
    "2",
    "--output-speech-per-million",
    "3",
    "--output-text-per-million",
    "4",
]
_INBOUND = ["--inbound-per-minute", "0.02", "--billed-seconds", "90"]


def test_estimate_from_admin_file_ignores_session_contents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps(
            {
                "session": {**_USAGE, "call_sid": "hidden", "system_prompt": "private"},
                "turns": [{"text": "private"}],
            }
        ),
        encoding="utf-8",
    )
    assert run([str(path), *_RATES, *_INBOUND]) == 0
    captured = capsys.readouterr()
    assert not captured.err and "hidden" not in captured.out and "private" not in captured.out
    result = json.loads(captured.out)
    assert result["coverage"] == "OBSERVED"
    assert result["missing_fields"] == []
    assert result["nova_estimate_usd"] == "0.03"
    assert result["inbound_estimate_usd"] == "0.03"
    assert result["combined_estimate_usd"] == "0.06"


def test_stdin_preserves_fractional_cost_and_never_infers_billed_time(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    usage = {k: 0 if k.endswith("_tokens") else v for k, v in _USAGE.items()}
    usage.update(nova_input_speech_tokens=1, duration_ms=12345)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(usage)))
    assert run([_RATES[0], "0.000000000001", *_RATES[2:]]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["nova_estimate_usd"] == "0.000000000000000001"
    assert result["inbound_estimate_usd"] is None and result["combined_estimate_usd"] is None


@pytest.mark.parametrize(
    ("updates", "missing", "coverage"),
    [
        ({"nova_usage_status": "MISSING", "nova_usage_observed_streams": 0}, None, "MISSING"),
        ({"nova_usage_status": "PARTIAL"}, None, "PARTIAL"),
        ({"nova_usage_expected_streams": 2}, None, "PARTIAL"),
        ({"nova_usage_expected_streams": 0, "nova_usage_observed_streams": 0}, None, "PARTIAL"),
        ({}, "nova_usage_status", "MISSING"),
        ({}, "nova_input_text_tokens", "PARTIAL"),
    ],
)
def test_incomplete_coverage_suppresses_nova_and_combined_estimates(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    updates: dict[str, object],
    missing: str | None,
    coverage: str,
) -> None:
    record = _USAGE | updates
    if missing:
        del record[missing]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(record)))
    assert run(["-", *_RATES, *_INBOUND]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["coverage"] == coverage
    assert result["missing_fields"] == ([missing] if missing else [])
    assert result["nova_estimate_usd"] is None and result["combined_estimate_usd"] is None
    assert result["inbound_estimate_usd"] == "0.03"


@pytest.mark.parametrize(
    "bad",
    [
        '{"private":',
        '{"nova_usage_status":"private"}',
        '{"nova_output_speech_tokens":true}',
        '{"nova_input_text_tokens":-1}',
        '{"nova_usage_observed_streams":2.0}',
        '{"nova_output_text_tokens":0,"nova_output_text_tokens":1}',
        '{"session":["private"]}',
        "[]",
    ],
)
def test_invalid_rows_reveal_no_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], bad: str
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(bad))
    assert run(_RATES) == 2
    captured = capsys.readouterr()
    assert not captured.out and "private" not in captured.err


@pytest.mark.parametrize(
    "args",
    [
        _RATES[:-2],
        [*_RATES[:-1], "NaN"],
        [*_RATES[:-1], "-1"],
        [*_RATES, *_INBOUND[:2]],
        [*_RATES, *_INBOUND[2:]],
        [*_RATES, *_INBOUND[:-1], "9.9"],
    ],
)
def test_prices_required_and_billed_seconds_must_be_explicit(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        run(args)
    assert exc.value.code == 2
