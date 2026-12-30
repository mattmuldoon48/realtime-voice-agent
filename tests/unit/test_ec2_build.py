"""Exercise the release builder with a disposable Git repository and a fake Docker CLI."""

import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Requires Bash and POSIX tools")
SCRIPT = Path("ops/ec2/build.sh")
INPUTS = {".dockerignore", "Dockerfile", "README.md", "pyproject.toml", "uv.lock", "src/app.py"}
IMAGE = "sha256:" + "a" * 64
TAG = "realtime-voice-agent:ec2"

DOCKER = """#!/bin/sh
set -eu
echo "$*" >> "$HOME/calls"
case "$*" in
  build*) cat > "$HOME/context.tar" ;;
  "image inspect"*)
    platform=linux/arm64
    if [ "$FAULT" = platform ]; then platform=linux/amd64; fi
    if [ "$FAULT" = drift ] && [ -e "$HOME/saved" ]; then IMAGE="$OTHER"; fi
    echo "$platform $(cat "$HOME/revision") $IMAGE" ;;
  run*) cat > "$HOME/smoke"; if [ "$FAULT" = smoke ]; then exit 3; fi ;;
  "image save"*)
    touch "$HOME/saved"
    echo archive
    if [ "$FAULT" = save ]; then exit 4; fi ;;
  *) exit 5 ;;
esac
"""


def run(root: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed test commands with an isolated environment
        args,
        cwd=root,
        env={
            "HOME": str(root.parent),
            "PATH": f"{root.parent}{os.pathsep}{os.defpath}",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            **env,
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "voice repo"
    (root / SCRIPT.parent).mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / SCRIPT, root / SCRIPT)
    (root / "src").mkdir()
    for name in INPUTS | {"ops/ec2/smoke.py", "other.txt"}:
        (root / name).write_text(name)
    run(root, "git", "init").check_returncode()
    run(root, "git", "add", ".").check_returncode()
    identity = ("-c", "user.name=Test", "-c", "user.email=x@example.invalid")
    run(root, "git", *identity, "commit", "-m", "Fixture").check_returncode()
    (tmp_path / "revision").write_text(run(root, "git", "rev-parse", "HEAD").stdout.strip())
    (root / "src/local.py").write_text("untracked")
    docker = tmp_path / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o700)
    return root


def build(repo: Path, *args: str, fault: str = "") -> subprocess.CompletedProcess[str]:
    return run(
        repo,
        "bash",
        str(SCRIPT),
        *args,
        IMAGE=IMAGE,
        OTHER="sha256:" + "b" * 64,
        FAULT=fault,
    )


@pytest.mark.parametrize("portable", [False, True])
def test_build_committed_inputs_only(repo: Path, portable: bool) -> None:
    rev = (repo.parent / "revision").read_text()
    if portable:
        build(repo, "--prepare").check_returncode()
        assert not (repo.parent / "calls").exists()
        (repo / ".git").rename(repo.parent / "removed-git")
        (repo / "src/app.py").write_text("modified")
        result = build(repo, "--from-export")
    else:
        result = build(repo)
    assert result.returncode == 0, result.stderr
    with tarfile.open(repo.parent / "context.tar") as archive:
        assert {member.name for member in archive if member.isfile()} == INPUTS
        assert archive.extractfile("src/app.py").read() == b"src/app.py"
    assert (repo.parent / "smoke").read_text() == "ops/ec2/smoke.py"
    calls = (repo.parent / "calls").read_text().splitlines()
    label = f"org.opencontainers.image.revision={rev}"
    assert calls[0] == f"build --platform linux/arm64 --label {label} --tag {TAG} -"
    assert calls[2] == (
        "run --rm -i --pull=never --platform linux/arm64 --network none --read-only "
        "--cap-drop ALL --security-opt no-new-privileges --memory 600m --pids-limit 140 "
        f"--tmpfs /tmp:rw,nosuid,nodev,noexec,size=12m {IMAGE} python -I -"
    )
    assert calls[3] == f"image save --platform linux/arm64 {TAG}"
    out = repo / "dist" / f"ec2-{rev}"
    assert gzip.decompress((out / "voice.tar.gz").read_bytes()) == b"archive\n"
    assert (out / "BUILD").read_text() == f"linux/arm64 {rev} {IMAGE}\n"
    assert (out / "SHA256SUMS").read_text().splitlines() == [
        f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}"
        for name in ("voice.tar.gz", "BUILD")
    ]
    retry = build(repo, "--from-export") if portable else build(repo)
    assert retry.returncode != 0
    assert (repo.parent / "calls").read_text().splitlines() == calls


@pytest.mark.parametrize("truncate", [False, True])
def test_reject_dirty_checkout_and_modified_export(repo: Path, truncate: bool) -> None:
    build(repo, "--prepare").check_returncode()
    (repo / "src/app.py").write_text("edited")
    assert build(repo).returncode != 0
    export = repo / "dist/ec2-source"
    if truncate:
        sums = export / "SHA256SUMS"
        sums.write_text(sums.read_text().splitlines(keepends=True)[0])
    else:
        (export / "context.tar").write_bytes(b"tampered")
    assert build(repo, "--from-export").returncode != 0
    assert not (repo.parent / "calls").exists()


@pytest.mark.parametrize("fault", ["platform", "smoke", "save", "drift"])
def test_failure_leaves_no_release_or_staging_files(repo: Path, fault: str) -> None:
    assert build(repo, fault=fault).returncode != 0
    assert (repo.parent / "saved").exists() == (fault in {"save", "drift"})
    assert not list((repo / "dist").iterdir())
