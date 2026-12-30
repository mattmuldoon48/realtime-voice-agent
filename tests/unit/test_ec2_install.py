"""Run the host-side release logic in a temporary tree with a fake process runner."""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

EC2 = Path(__file__).resolve().parents[2] / "ops/ec2"
HOST = "dexample.cloudfront.net"
OLD = "sha256:" + "a" * 64
NEW = "sha256:" + "b" * 64


def module(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EC2 / f"{name}.py")
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


installer = module("install")
release = module("release")


class Host:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "var/lib/voice"
        self.state.mkdir(parents=True)
        (self.state / "verified-image").write_text(NEW + "\n")
        self.pending = self.state / "pending-release"
        self.env = root / "opt/voice/host.env"
        self.launcher = root / "opt/voice/serve.py"
        self.service = root / "etc/systemd/system/voice.service"
        self.service.parent.mkdir(parents=True)
        self.original = {
            self.env: f"VOICE_DOMAIN=dold.cloudfront.net\nVOICE_IMAGE={OLD}\n".encode(),
            self.launcher: b"previous launcher",
            self.service: b"previous unit",
        }
        self.running = ""
        self.restarts: list[str] = []
        self.probes: list[str] = []
        self.checked: list[str] = []
        self.unready: set[str] = set()
        self.now = 0.0
        self.fault = ""
        self.stopped_at: int | None = None

    def seed(self) -> None:
        self.env.parent.mkdir(parents=True)
        for path, data in self.original.items():
            path.write_bytes(data)
        self.env.chmod(0o600)
        self.running = OLD

    def snapshot(self) -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in self.original}

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def run(self, args: tuple[str, ...], timeout: float, **kwargs: object) -> SimpleNamespace:
        assert 0 < timeout <= installer.PHASE_SECONDS
        assert kwargs["check"]
        assert self.pending.is_dir()
        output = b""
        program, action = args[:2]
        if program == "/usr/bin/docker" and action == "image":
            self.checked.append(args[-1])
            if self.fault == "missing-backup" and args[-1] == OLD:
                raise subprocess.CalledProcessError(1, args)
        elif program == "/usr/bin/docker" and action == "container":
            assert args[2:] == (
                "inspect",
                "--format",
                "{{.Image}} {{.State.Running}}",
                "voice-demo",
            )
            image = OLD if self.fault == "wrong-image" else self.running
            state = "false" if self.stopped_at == len(self.restarts) else "true"
            output = f"{image} {state}\n".encode()
        elif program == "/usr/bin/systemctl":
            if action == "restart":
                self.running = self.env.read_text().split("VOICE_IMAGE=")[1].strip()
                self.restarts.append(self.running)
                if self.running == NEW and self.fault == "restart":
                    raise subprocess.CalledProcessError(1, args)
                if self.running == NEW and self.fault == "timeout":
                    self.sleep(timeout)
                    raise subprocess.TimeoutExpired(args, timeout)
                if self.running == OLD:
                    assert self.snapshot() == self.original
            elif action == "disable":
                assert "--now" in args
                self.running = ""
        elif program == "/usr/bin/curl":
            assert args[-1] == "http://127.0.0.1:8000/ready"
            self.probes.append(self.running)
            if self.running in self.unready:
                if timeout < 6:
                    self.sleep(timeout)
                    raise subprocess.TimeoutExpired(args, timeout)
                self.sleep(6)
                output = b"503"
            else:
                output = b"200"
        else:
            pytest.fail(f"Unexpected host command {args}")
        return SimpleNamespace(stdout=output)

    def install(self, *, replace: bool = True) -> None:
        release.install(
            self.root, HOST, b"launcher", b"unit", replace, installer.PHASE_SECONDS, NEW
        )


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Host:
    fake = Host(tmp_path)
    monkeypatch.setattr(
        release, "time", SimpleNamespace(monotonic=lambda: fake.now, sleep=fake.sleep)
    )
    runner = SimpleNamespace(
        run=fake.run,
        DEVNULL=subprocess.DEVNULL,
        PIPE=subprocess.PIPE,
        CalledProcessError=subprocess.CalledProcessError,
    )
    monkeypatch.setattr(release, "subprocess", runner)
    return fake


def test_failed_readiness_restores_prior_files_and_rechecks_image(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.seed()
    host.unready.add(NEW)
    with pytest.raises(TimeoutError):
        host.install()
    assert host.checked == [NEW, OLD]
    assert host.restarts == [NEW, OLD]
    assert host.probes.count(NEW) > 1 and host.probes[-1] == OLD
    assert host.snapshot() == host.original
    assert host.env.stat().st_mode & 0o777 == 0o600
    assert not host.pending.exists()
    assert host.now == installer.PHASE_SECONDS
    assert "VOICE_ROLLBACK_READY" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["restart", "wrong-image", "timeout"])
def test_restart_error_or_unexpected_running_image_triggers_recovery(
    host: Host, fault: str
) -> None:
    host.seed()
    host.fault = fault
    with pytest.raises((subprocess.CalledProcessError, RuntimeError, subprocess.TimeoutExpired)):
        host.install()
    assert host.snapshot() == host.original
    assert host.restarts == [NEW, OLD] and host.probes[-1] == OLD


def test_failed_recovery_keeps_snapshot_and_blocks_retries(
    host: Host, capsys: pytest.CaptureFixture[str]
) -> None:
    host.seed()
    host.unready.update((NEW, OLD))
    with pytest.raises(TimeoutError):
        host.install()
    assert host.restarts == [NEW, OLD]
    assert host.probes[-1] == OLD
    assert host.now == installer.PHASE_SECONDS * 2 < installer.EXECUTION_SECONDS
    assert "VOICE_ROLLBACK_READY" not in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        host.install()
    for path, contents in host.original.items():
        assert (host.pending / path.name).read_bytes() == contents


def test_no_replacement_until_old_image_is_available(host: Host) -> None:
    host.seed()
    host.fault = "missing-backup"
    with pytest.raises(subprocess.CalledProcessError):
        host.install()
    assert host.snapshot() == host.original
    assert not host.restarts and not host.pending.exists()


@pytest.mark.parametrize("fault", ["drift", "stopped"])
def test_replacement_checks_live_container_before_writing(
    host: Host, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    host.seed()
    if fault == "drift":
        host.running = NEW
    else:
        host.stopped_at = 0
    write = Mock(side_effect=AssertionError("Unexpected release write"))
    monkeypatch.setattr(release, "write_atomic", write)
    monkeypatch.setattr(release.shutil, "copy2", write)
    with pytest.raises(RuntimeError, match="running the pinned image"):
        host.install()
    write.assert_not_called()
    assert host.snapshot() == host.original
    assert not host.restarts and not host.pending.exists()


@pytest.mark.parametrize("stopped_at", [1, 2], ids=["candidate", "rollback"])
def test_http_success_cannot_mask_stopped_container(
    host: Host, capsys: pytest.CaptureFixture[str], stopped_at: int
) -> None:
    host.seed()
    host.stopped_at = stopped_at
    if stopped_at == 2:
        host.fault = "restart"
    with pytest.raises(RuntimeError, match="running the pinned image"):
        host.install()
    assert host.restarts == [NEW, OLD]
    assert host.snapshot() == host.original
    assert host.pending.exists() == (stopped_at == 2)
    assert ("VOICE_ROLLBACK_READY" in capsys.readouterr().out) == (stopped_at == 1)


def test_first_install_failure_cleans_up_and_can_be_retried(host: Host) -> None:
    host.unready.add(NEW)
    with pytest.raises(TimeoutError):
        host.install(replace=False)
    assert not host.running and not host.pending.exists()
    assert not any(path.exists() for path in host.original)
    host.unready.clear()
    host.install(replace=False)
    assert host.running == NEW


def test_replacement_requires_explicit_consent_and_complete_previous_files(host: Host) -> None:
    with pytest.raises(RuntimeError, match="--replace"):
        host.install()
    host.seed()
    with pytest.raises(RuntimeError, match="--replace"):
        host.install(replace=False)
    assert host.snapshot() == host.original
    host.launcher.unlink()
    with pytest.raises(RuntimeError, match="--replace"):
        host.install()
    assert not host.restarts and not host.pending.exists()


@pytest.mark.parametrize("replace", [False, True])
def test_wrong_staged_image_stops_before_writes(host: Host, replace: bool) -> None:
    if replace:
        host.seed()
    (host.state / "verified-image").write_text(OLD + "\n")
    with pytest.raises(RuntimeError, match="Staged image differs"):
        host.install(replace=replace)
    assert not host.restarts and not host.checked and not host.pending.exists()
    if replace:
        assert host.snapshot() == host.original
    else:
        assert not any(path.exists() for path in host.original)


@pytest.mark.parametrize("args", [[], ["--image", "latest"], ["--image", NEW + "\n"]])
def test_missing_or_invalid_image_stops_before_aws(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    lookup = Mock(side_effect=AssertionError("Unexpected AWS lookup"))
    monkeypatch.setattr(installer, "output", lookup)
    monkeypatch.setattr(sys, "argv", ["install.py", "--replace", *args])
    with pytest.raises(SystemExit) as error:
        installer.main()
    assert error.value.code == 2
    lookup.assert_not_called()


def test_success_keeps_new_release(host: Host) -> None:
    host.seed()
    host.install()
    assert host.restarts == host.probes == [NEW]
    assert host.launcher.read_bytes() == b"launcher"
    assert host.env.read_text() == f"VOICE_DOMAIN={HOST}\nVOICE_IMAGE={NEW}\n"
    assert host.service.read_bytes() == b"unit"
    assert not host.pending.exists()


def test_ssm_payload_and_cli_report_recovered_update_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ssm = Mock()
    ssm.send_command.return_value = {"Command": {"CommandId": "fake-command"}}
    ssm.get_command_invocation.return_value = {
        "Status": "Failed",
        "StandardOutputContent": "VOICE_ROLLBACK_READY\n",
    }
    monkeypatch.setattr(sys, "argv", ["install.py", "--replace", "--image", NEW])
    monkeypatch.setattr(installer, "output", Mock(side_effect=["test-instance", HOST]))
    monkeypatch.setattr(installer, "boto3", SimpleNamespace(client=Mock(return_value=ssm)))
    monkeypatch.setattr(installer, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=Mock()))
    with pytest.raises(RuntimeError, match="restored and ready"):
        installer.main()
    parameters = ssm.send_command.call_args.kwargs["Parameters"]
    assert int(parameters["executionTimeout"][0]) == installer.EXECUTION_SECONDS
    [script] = parameters["commands"]
    worker = script.split("<<'VOICE_RELEASE_PY'\n")[1].removesuffix("VOICE_RELEASE_PY\n")
    assert (EC2 / "release.py").read_text() in worker
    call = ast.parse(worker, feature_version=(3, 9)).body[-1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call)
    assert [ast.literal_eval(arg) for arg in call.value.args[1:]] == [
        HOST,
        (EC2 / "serve.py").read_bytes(),
        (EC2 / "voice.service").read_bytes(),
        True,
        installer.PHASE_SECONDS,
        NEW,
    ]


def test_mid_write_failure_recovers_old_release(
    host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    host.seed()
    write = release.write_atomic

    def fail_candidate(path: Path, contents: bytes) -> None:
        if path == host.service and contents == b"unit":
            assert host.launcher.read_bytes() == b"launcher"
            assert NEW in host.env.read_text()
            raise OSError("write failed")
        write(path, contents)

    monkeypatch.setattr(release, "write_atomic", fail_candidate)
    with pytest.raises(OSError, match="write failed"):
        host.install()
    assert host.snapshot() == host.original
    assert host.restarts == host.probes == [OLD]
    assert not host.pending.exists()


@pytest.mark.parametrize("pins", [0, 1, 2])
def test_upload_checks_demo_dependencies_before_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pins: int,
) -> None:
    monkeypatch.setitem(sys.modules, "install", installer)
    upload = module("upload")
    archive = tmp_path / "demo.tar.gz"
    archive.write_bytes(b"fake")
    client = Mock()
    client.send_command.return_value = {"Command": {"CommandId": "fake-command"}}
    client.get_command_invocation.return_value = {
        "Status": "Success",
        "StandardOutputContent": "Ready\n" + f"VOICE_STAGED_IMAGE={NEW}\n" * pins,
    }
    monkeypatch.setattr(sys, "argv", ["upload.py", str(archive)])
    monkeypatch.setattr(upload, "output", Mock(side_effect=["test-bucket", "test-instance"]))
    monkeypatch.setattr(upload, "boto3", SimpleNamespace(client=Mock(return_value=client)))
    monkeypatch.setattr(upload, "time", SimpleNamespace(sleep=Mock()))
    if pins != 1:
        with pytest.raises(RuntimeError, match="Do not install"):
            upload.main()
        assert "Staged image ID" not in capsys.readouterr().out
        return
    upload.main()
    assert f"Staged image ID: {NEW}" in capsys.readouterr().out
    [script] = client.send_command.call_args.kwargs["Parameters"]["commands"]
    assert "-e APP_ENV=demo" in script and "-e DEMO_MODE_ENABLED=true" in script
    assert script.index("flock -n 9") < script.index("docker load") < script.index(" preflight")
    assert script.index("set -eu") < script.index(" preflight") < script.index("verified-image")
    assert script.rindex("verified-image") < script.index("VOICE_STAGED_IMAGE=")
