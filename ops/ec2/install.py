"""Start or deliberately replace the existing EC2 voice container via Systems Manager."""

import argparse
import re
import time
from pathlib import Path

import boto3  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parent


def output(stack: str, key: str) -> str:
    cf = boto3.client("cloudformation", region_name="us-east-1")
    info = cf.describe_stacks(StackName=stack)["Stacks"][0]
    if info["StackStatus"] not in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
        raise RuntimeError(f"{stack} rollout is incomplete")
    return next(str(row["OutputValue"]) for row in info["Outputs"] if row["OutputKey"] == key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replace", action="store_true", help="restarts the existing voice service"
    )
    args = parser.parse_args()
    target = output("VoiceDemoHost", "Instance")
    host = output("VoiceDemoEdge", "Domain")
    if not re.fullmatch(r"d[a-z0-9]+[.]cloudfront[.]net", host):
        raise ValueError("Invalid CloudFront hostname")
    guard = "" if args.replace else "test ! -e /etc/systemd/system/voice.service"
    script = f"""
set -eu
{guard}
image=$(cat /var/lib/voice/verified-image)
echo "$image" | grep -Eq '^sha256:[0-9a-f]{{64}}$'
docker image inspect "$image" >/dev/null
install -d -m 755 /opt/voice
cat > /opt/voice/serve.py <<'VOICE_PY'
{(ROOT / "serve.py").read_text()}
VOICE_PY
chmod 644 /opt/voice/serve.py
echo VOICE_DOMAIN={host} > /opt/voice/host.env.tmp
echo VOICE_IMAGE="$image" >> /opt/voice/host.env.tmp
mv /opt/voice/host.env.tmp /opt/voice/host.env
cat > /etc/systemd/system/voice.service <<'VOICE_UNIT'
{(ROOT / "voice.service").read_text()}
VOICE_UNIT
systemctl daemon-reload
systemctl enable voice.service
systemctl restart voice.service
for i in $(seq 1 45); do
  if curl -fs --max-time 6 http://127.0.0.1:8000/ready; then exit 0; fi
  sleep 2
done
exit 1
"""
    ssm = boto3.client("ssm", region_name="us-east-1")
    response = ssm.send_command(
        InstanceIds=[target],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [script], "executionTimeout": ["180"]},
    )
    command = response["Command"]["CommandId"]
    for _ in range(100):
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
        raise RuntimeError(f"Service installation failed: {result['Status']}")
    raise TimeoutError("Check the SSM command before retrying")


if __name__ == "__main__":
    main()
