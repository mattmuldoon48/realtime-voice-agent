"""Smoke-test an installed worker on loopback inside a network-isolated container."""

import asyncio
import json
import os
import secrets
import socket
from contextlib import chdir, closing
from http.client import HTTPConnection
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import awscrt.io  # type: ignore[import-untyped]  # noqa: F401
import pyaudio  # type: ignore[import-untyped]
import uvicorn
from twilio.request_validator import RequestValidator  # type: ignore[import-untyped]

ORIGIN = "https://smoke.invalid"


def check_routes(port: int, token: str) -> None:
    form = {"CallSid": "CA" + "0" * 32}
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as client:
        client.request("GET", "/health")
        response = client.getresponse()
        expected = {"status": "ok", "environment": "smoke"}
        if response.status != 200 or json.load(response) != expected:
            raise RuntimeError(f"Unexpected GET /health response (HTTP {response.status})")

        client.request("POST", "/voice", urlencode(form), headers)
        response = client.getresponse()
        response.read()
        if response.status != 403:
            raise RuntimeError(f"Unsigned POST /voice returned {response.status}, expected 403")

        headers["X-Twilio-Signature"] = RequestValidator(token).compute_signature(
            f"{ORIGIN}/voice", form
        )
        client.request("POST", "/voice", urlencode(form), headers)
        response = client.getresponse()
        stream = b'<Stream url="wss://smoke.invalid/media"'
        if response.status != 200 or stream not in response.read():
            raise RuntimeError(f"Unexpected signed POST /voice response (HTTP {response.status})")


async def run_worker(token: str) -> None:
    server = uvicorn.Server(
        uvicorn.Config("realtime_voice_agent.main:app", log_level="warning", access_log=False)
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        worker = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(20):
                while not server.started:
                    if worker.done():
                        raise RuntimeError("Uvicorn exited before startup")
                    await asyncio.sleep(0.05)
                await asyncio.to_thread(check_routes, port, token)
        finally:
            server.should_exit = True
            await asyncio.wait_for(worker, timeout=5)


if __name__ == "__main__":
    # Never pick up a developer's .env, credential chain or telemetry settings.
    token = secrets.token_hex(16)
    with TemporaryDirectory() as home, chdir(home):
        os.environ.clear()
        os.environ.update(
            HOME=home,
            AWS_EC2_METADATA_DISABLED="true",
            AWS_REGION="us-east-1",
            APP_ENV="smoke",
            LOG_LEVEL="WARNING",
            CLOUDWATCH_ENABLED="false",
            DEMO_MODE_ENABLED="false",
            TWILIO_ACCOUNT_SID="AC" + "0" * 32,
            TWILIO_AUTH_TOKEN=token,
            TWILIO_VALIDATE_SIGNATURES="true",
            PUBLIC_BASE_URL=ORIGIN,
        )
        print(f"PortAudio {pyaudio.get_portaudio_version()} and AWS CRT loaded")
        asyncio.run(run_worker(token))
    print("Offline smoke passed: health, unsigned rejection and signed TwiML. No live checks.")
