"""Exercise the same offline smoke script streamed into the release image."""

import os
import runpy
import subprocess
import sys
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import Mock

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "ops/ec2/smoke.py"


def test_smoke_starts_worker_without_inheriting_configuration(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("NOVA_SESSION_ROTATION_SECONDS=invalid\n")
    result = subprocess.run(
        [sys.executable, "-"],
        input=SCRIPT.read_text(),
        text=True,
        cwd=tmp_path,
        env={**os.environ, "AWS_PROFILE": "missing-smoke-profile", "APP_ENV": "invalid!"},
        capture_output=True,
        timeout=35,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Offline smoke passed" in result.stdout


@pytest.mark.parametrize(
    ("statuses", "failed_check"),
    [
        ([503], "GET /health"),
        ([200, 200], "Unsigned POST /voice"),
        ([200, 403, 403], "signed POST /voice"),
        ([200, 403, 200], "signed POST /voice"),
    ],
)
def test_smoke_rejects_broken_routes(
    monkeypatch: pytest.MonkeyPatch, statuses: list[int], failed_check: str
) -> None:
    responses = []
    for status in statuses:
        response = Mock(status=status)
        response.read.return_value = b'{"status":"ok","environment":"smoke"}'
        responses.append(response)
    monkeypatch.setattr(HTTPConnection, "request", Mock())
    monkeypatch.setattr(HTTPConnection, "getresponse", Mock(side_effect=responses))
    check_routes = runpy.run_path(str(SCRIPT))["check_routes"]
    with pytest.raises(RuntimeError, match=failed_check):
        check_routes(8000, "synthetic")
