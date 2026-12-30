"""Keep offline tests independent of the developer's AWS account and network."""

import os
import socket

import pytest


def pytest_configure(config: pytest.Config) -> None:
    # SDK clients can start resolving credentials during module import, before fixtures.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for name in tuple(os.environ):
        if name.startswith("AWS_") or name == "NOVA_USE_EC2_ROLE":
            patch.delenv(name)
    patch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    for name in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE", "BOTO_CONFIG"):
        patch.setenv(name, os.devnull)


@pytest.fixture(autouse=True)
def offline_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    # TestClient runs in process. Only the isolated smoke subprocess uses loopback.
    def reject_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("Use a fake client instead of connecting to an external service")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_connection)
