"""Single-worker EC2 entrypoint. Read the signing credentials directly into memory."""

import json
import os
import re

import boto3  # type: ignore[import-untyped]
import uvicorn

from realtime_voice_agent.config import AppSettings
from realtime_voice_agent.main import create_app


def load_twilio() -> tuple[str, str]:
    data = boto3.client("ssm", region_name="us-east-1").get_parameter(
        Name="/realtime-voice-agent/demo/twilio", WithDecryption=True
    )
    values = json.loads(data["Parameter"]["Value"])
    sid, token = values["account_sid"], values["auth_token"]
    if not re.fullmatch(r"AC[\da-fA-F]{32}", sid) or not re.fullmatch(r"[\da-fA-F]{32}", token):
        raise ValueError("Twilio account configuration is invalid")
    return sid, token


def main() -> None:
    domain = os.environ["VOICE_DOMAIN"]
    if not re.fullmatch(r"d[a-z0-9]+\.cloudfront\.net", domain):
        raise ValueError("Unexpected CloudFront hostname")
    sid, token = load_twilio()
    settings = AppSettings(
        app_env="demo",
        aws_region="us-east-1",
        twilio_validate_signatures=True,
        twilio_account_sid=sid,
        twilio_auth_token=token,
        public_base_url=f"https://{domain}",
        public_media_ws_url=f"wss://{domain}/media",
        demo_mode_enabled=True,
        demo_rate_limit_max_calls=3,
        demo_budget_max_calls_per_caller=3,
        demo_budget_max_calls=10,
        demo_budget_window_seconds=86400,
        demo_max_call_duration_seconds=180,
        demo_global_concurrency_limit=1,
        demo_persist_transcripts=False,
        store_phone_numbers=False,
        cloudwatch_enabled=False,
    )
    # Expose just the application endpoints, without the interactive API docs.
    application = create_app(settings)
    allowed = {"/voice", "/media", "/select-persona", "/health", "/ready", "/demo-status"}
    application.router.routes[:] = [
        route for route in application.router.routes if getattr(route, "path", "") in allowed
    ]
    uvicorn.run(
        application,
        host="0.0.0.0",  # noqa: S104 - Security group only admits the VPC origin.
        port=8000,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        ws_max_size=65536,
    )


if __name__ == "__main__":
    main()
