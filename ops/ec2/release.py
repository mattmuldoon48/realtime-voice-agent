"""Standalone host-side installer embedded by install.py. Requires Python 3.9+ on EC2."""

import re
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Release phase expired")
    return seconds


def command(deadline: float, *args: str) -> bytes:
    return subprocess.run(  # noqa: S603 - fixed commands, no shell
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        timeout=remaining(deadline),
        check=True,
    ).stdout


def check_image(deadline: float, image: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Invalid image pin")
    command(deadline, "/usr/bin/docker", "image", "inspect", image)


def require_running(deadline: float, image: str) -> None:
    identity = command(
        deadline,
        "/usr/bin/docker",
        "container",
        "inspect",
        "--format",
        "{{.Image}} {{.State.Running}}",
        "voice-demo",
    )
    if identity.strip() != f"{image} true".encode():
        raise RuntimeError("voice-demo must be running the pinned image")


def write_atomic(path: Path, contents: bytes) -> None:
    # A systemd restart must never read a partially written file.
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            stream.write(contents)
        staged.chmod(mode)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def start(deadline: float, image: str) -> None:
    command(deadline, "/usr/bin/systemctl", "daemon-reload")
    command(deadline, "/usr/bin/systemctl", "enable", "voice.service")
    command(deadline, "/usr/bin/systemctl", "restart", "voice.service")
    while True:
        try:
            status = command(
                deadline,
                "/usr/bin/curl",
                "--silent",
                "--noproxy",
                "*",
                "--max-time",
                "6",
                "--output",
                "/dev/null",
                "--write-out",
                "%{http_code}",
                "http://127.0.0.1:8000/ready",
            )
        except subprocess.CalledProcessError:
            status = b""  # The new process may still be starting.
        if status == b"200":
            require_running(deadline, image)
            return
        time.sleep(min(2, remaining(deadline)))


def install(
    root: Path,
    host: str,
    launcher: bytes,
    unit: bytes,
    replace: bool,
    phase_seconds: int,
    expected_image: str,
) -> None:
    state = root / "var/lib/voice"
    app = root / "opt/voice"
    service = root / "etc/systemd/system/voice.service"
    env = app / "host.env"
    deadline = time.monotonic() + phase_seconds
    # The exclusive directory also blocks concurrent installs and retries after interruption.
    pending = state / "pending-release"
    pending.mkdir(mode=0o700)
    keep_backup = False
    try:
        image = (state / "verified-image").read_text().strip()
        if image != expected_image:
            raise RuntimeError("Staged image differs from the requested preflight image")
        files = {
            app / "serve.py": launcher,
            env: f"VOICE_DOMAIN={host}\nVOICE_IMAGE={image}\n".encode(),
            service: unit,
        }
        for path in files:
            if path.is_symlink() or (path.exists() != replace) or (replace and not path.is_file()):
                raise RuntimeError("Expected a complete prior release only with --replace")
        check_image(deadline, image)
        if replace:
            # upload.py already staged the candidate. Only accept the installed env
            # as a rollback target when it matches the currently running container.
            [previous] = re.findall(r"^VOICE_IMAGE=(.*)$", env.read_text(), re.MULTILINE)
            check_image(deadline, previous)
            require_running(deadline, previous)
            for path in files:
                shutil.copy2(path, pending / path.name)
        if not app.exists():
            app.mkdir(mode=0o755, parents=True)
            app.chmod(0o755)  # Allow the container's unprivileged user to read its launcher.
        remaining(deadline)
        keep_backup = True
        try:
            for path, contents in files.items():
                write_atomic(path, contents)
            start(deadline, image)
        except Exception:
            recovery = min(time.monotonic(), deadline) + phase_seconds
            if replace:
                for path in files:
                    write_atomic(path, (pending / path.name).read_bytes())
                start(recovery, previous)
                print("VOICE_ROLLBACK_READY")
            else:
                if service.exists():
                    command(recovery, "/usr/bin/systemctl", "disable", "--now", "voice.service")
                for path in files:
                    path.unlink(missing_ok=True)
                command(recovery, "/usr/bin/systemctl", "daemon-reload")
                print("VOICE_INITIAL_INSTALL_REVERTED")
            keep_backup = False
            raise  # Report the failed candidate even if recovery succeeded.
        keep_backup = False
    finally:
        if not keep_backup:
            shutil.rmtree(pending)
