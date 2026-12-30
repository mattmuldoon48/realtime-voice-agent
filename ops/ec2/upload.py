"""Stage an ARM64 Docker archive, verify its digest on EC2, and run the app preflight."""

import argparse
import hashlib
import re
import time
from pathlib import Path

import boto3  # type: ignore[import-untyped]
from install import output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive = parser.parse_args().archive
    bucket = output("VoiceDemoHost", "BundleBucket")
    target = output("VoiceDemoHost", "Instance")
    with archive.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    key = f"release/{digest}.tar.gz"
    s3 = boto3.client("s3", region_name="us-east-1")
    s3.upload_file(str(archive), bucket, key, ExtraArgs={"ServerSideEncryption": "AES256"})
    script = f"""
set -eu
cloud-init status --wait
systemctl is-active docker
work=$(mktemp -d)
trap 'rm -f "$work/voice.tar.gz"; rmdir "$work"' EXIT
cd "$work"
aws s3 cp s3://{bucket}/{key} voice.tar.gz --region us-east-1 --only-show-errors
echo '{digest}  voice.tar.gz' | sha256sum -c -
install -d -m 700 /var/lib/voice
# Concurrent loads would race to set the shared Docker tag before inspect.
exec 9>/var/lib/voice/upload.lock
flock -n 9 || exit 1
loaded=$(docker load -i voice.tar.gz)
echo "$loaded" | grep -Fx 'Loaded image: realtime-voice-agent:ec2'
image=$(docker image inspect realtime-voice-agent:ec2 --format '{{{{.Id}}}}')
docker image inspect "$image" --format '{{{{.Architecture}}}}' | grep -x arm64
docker run --rm --network host -e AWS_REGION=us-east-1 -e AWS_DEFAULT_REGION=us-east-1 \\
  -e NOVA_USE_EC2_ROLE=true -e APP_ENV=demo -e DEMO_MODE_ENABLED=true "$image" \\
  python -c 'from realtime_voice_agent.admin.cli import main; main()' preflight
echo "$image" > /var/lib/voice/verified-image.tmp
mv /var/lib/voice/verified-image.tmp /var/lib/voice/verified-image
echo "VOICE_STAGED_IMAGE=$image"
"""
    ssm = boto3.client("ssm", region_name="us-east-1")
    response = ssm.send_command(
        InstanceIds=[target],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": [script], "executionTimeout": ["900"]},
    )
    command = response["Command"]["CommandId"]
    for _ in range(320):
        time.sleep(3)
        try:
            result = ssm.get_command_invocation(InstanceId=target, CommandId=command)
        except ssm.exceptions.InvocationDoesNotExist:
            continue
        if result["Status"] in ("Pending", "InProgress", "Delayed"):
            continue
        if result["Status"] == "Success":
            pins = re.findall(
                r"^VOICE_STAGED_IMAGE=(sha256:[0-9a-f]{64})$",
                result.get("StandardOutputContent", ""),
                re.MULTILINE,
            )
            if len(pins) != 1:
                raise RuntimeError("Missing or ambiguous preflight image ID. Do not install.")
            print("Archive verified, ARM64 image loaded, and preflight passed")
            print(f"Staged image ID: {pins[0]}")
            return
        raise RuntimeError(f"Image load failed: {result['Status']}")
    raise TimeoutError("Check the SSM command before retrying")


if __name__ == "__main__":
    main()
