"""Start or deliberately replace the existing EC2 voice container via Systems Manager."""

import argparse
import re
import time
from pathlib import Path

import boto3  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parent
PHASE_SECONDS = 135
EXECUTION_SECONDS = 2 * PHASE_SECONDS + 30
DELIVERY_SECONDS = 60


def output(stack: str, key: str) -> str:
    cf = boto3.client("cloudformation", region_name="us-east-1")
    info = cf.describe_stacks(StackName=stack)["Stacks"][0]
    if info["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        raise RuntimeError(f"{stack} rollout is incomplete")
    return next(str(row["OutputValue"]) for row in info["Outputs"] if row["OutputKey"] == key)


def release_script(host: str, replace: bool, image: str) -> str:
    if not re.fullmatch(r"d[a-z0-9]+[.]cloudfront[.]net", host):
        raise ValueError("Invalid CloudFront hostname")
    launcher = (ROOT / "serve.py").read_bytes()
    unit = (ROOT / "voice.service").read_bytes()
    return f"""
set -eu
/usr/bin/python3 -I - <<'VOICE_RELEASE_PY'
{(ROOT / "release.py").read_text()}
install(Path("/"), {host!r}, {launcher!r}, {unit!r}, {replace}, {PHASE_SECONDS}, {image!r})
VOICE_RELEASE_PY
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="the exact image ID printed by upload.py")
    parser.add_argument(
        "--replace", action="store_true", help="restarts the existing voice service"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image):
        parser.error("Expected the sha256: image ID from a successful upload")
    target = output("VoiceDemoHost", "Instance")
    host = output("VoiceDemoEdge", "Domain")
    script = release_script(host, args.replace, args.image)
    ssm = boto3.client("ssm", region_name="us-east-1")
    response = ssm.send_command(
        InstanceIds=[target],
        DocumentName="AWS-RunShellScript",
        TimeoutSeconds=DELIVERY_SECONDS,
        Parameters={"commands": [script], "executionTimeout": [str(EXECUTION_SECONDS)]},
    )
    command = response["Command"]["CommandId"]
    deadline = time.monotonic() + DELIVERY_SECONDS + EXECUTION_SECONDS + 30
    while time.monotonic() < deadline:
        time.sleep(2)
        try:
            result = ssm.get_command_invocation(InstanceId=target, CommandId=command)
        except ssm.exceptions.InvocationDoesNotExist:
            continue
        if result["Status"] in ("Pending", "InProgress", "Delayed"):
            continue
        if result["Status"] == "Success":
            print(f"Voice service ready on the instance. Verify https://{host}/ready next.")
            return
        markers = result.get("StandardOutputContent", "").splitlines()
        if "VOICE_ROLLBACK_READY" in markers:
            raise RuntimeError("Update failed. Previous release restored and ready locally.")
        if "VOICE_INITIAL_INSTALL_REVERTED" in markers:
            raise RuntimeError("Initial service installation failed and was reverted.")
        raise RuntimeError(
            f"Service installation failed ({result['Status']}). "
            f"Inspect SSM command {command} and the current release before retrying."
        )
    raise TimeoutError(f"Check SSM command {command} and the current release before retrying")


if __name__ == "__main__":
    main()
