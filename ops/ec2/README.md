# EC2 voice demo

This deployment runs one ARM64 worker in us-east-1. CloudFront terminates public HTTPS and WSS, forwards viewer headers except Host, disables caching, and uses its private VPC origin for HTTP on port 8000. The origin application port accepts only the service-managed CloudFront security group. There is no public SSH or public application listener in the security group. The instance uses outbound internet access for AWS APIs and updates. The public IPv4 address can change. Keep the CloudFront hostname in Twilio.

A systemd unit runs the non-root Docker image on the host network with IMDSv2 required, a read-only filesystem, no Linux capabilities and a 600 MiB memory limit. The worker obtains the encrypted signing configuration from Parameter Store at startup and uses the EC2 role for DynamoDB and Nova. No credentials belong in the image or the templates. A reboot or a redeployment interrupts an active call.

## Limits and privacy

- One simultaneous reservation or media session. Callers select one of four personas from the keypad menu.
- Each accepted initial webhook uses a slot, even when the caller hangs up at the menu. DynamoDB permits three admissions per caller and ten total over a rolling 24 hours. Signed retries of a call do not consume extra slots. The separate hourly attempt limit resets on restart.
- The three-minute deadline starts at the menu. Twilio can bill time spent playing notices or rejection messages. These limits cannot guarantee a maximum phone bill.
- The app stores session metadata and keyed admission identifiers. Phone-number storage and transcript-content writes are disabled. Twilio maintains its own call records. This configuration uses bounded local logs instead of publishing custom CloudWatch metrics.
- Use one application worker. Pending menu selections and active sessions are held in memory. Keep a fallback greeting independent of the instance if uninterrupted phone availability is required.

## Inspect a running service

Use a non-root deployment identity. Commands assume the repository root and an active AWS session in the correct account.

```bash
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
DOMAIN=$(aws cloudformation describe-stacks --stack-name VoiceDemoEdge \
  --query "Stacks[0].Outputs[?OutputKey=='Domain'].OutputValue | [0]" --output text)
curl --fail --max-time 10 "https://$DOMAIN/health"
curl --fail --max-time 10 "https://$DOMAIN/ready"
curl --fail --max-time 10 "https://$DOMAIN/demo-status"
curl -sS -o /dev/null -w '%{http_code}\n' -X POST "https://$DOMAIN/voice"
```

The three GET requests should return 200 and the unsigned POST should return 403. The public `/demo-status` endpoint reports `available`, `busy`, `daily_limit` or `unknown` with anonymous worker totals. Only that endpoint permits cross-origin browser reads from the portfolio origin. The website polls every 30 seconds while visible. The worker shares dependency checks for 15 seconds and checks local occupancy immediately. Status reads never open a call, consume an admission or invoke the model. The normal readiness check and each configured persona must be available for a green indicator. Caller-specific limits still apply.

The [measurement definitions](../../README.md) distinguish simulated checks from live calls. The public sample window lives in memory. Restarting the worker resets those counters. Admission budgets survive restarts. Check for any active telephone calls and recent admissions before replacement.

A full test also needs persona selection, a WebSocket connection and audible model output. Use a short inbound call with synthetic questions. In Systems Manager Run Command, inspect the instance from the VoiceDemoHost stack with `systemctl status voice`, `docker stats --no-stream voice-demo` or `journalctl -u voice --since '15 min ago'`. Avoid exporting logs or credentials.

## Ship an update to the same host

Inspect the working tree first. The Docker context includes uncommitted files under src. Use a Linux ARM64 Docker builder. Confirm the selected Docker context, the target AWS account and the absence of live calls before replacing the worker.

```bash
uv run --frozen pytest -q
docker build --platform linux/arm64 -t realtime-voice-agent:ec2 .
archive=$(mktemp)
docker save realtime-voice-agent:ec2 | gzip > "$archive"
uv run --frozen python ops/ec2/upload.py "$archive"
```

Verify that upload and preflight succeeded. Only then replace the worker.

```bash
uv run --frozen python ops/ec2/install.py --replace
rm -f "$archive"
```

The running unit pins the approved image ID. Staging a new image does not change what boots until the installation step. The upload script stages a digest-checked archive in the private stack bucket. A lifecycle rule expires staged releases after one day. Recheck both endpoints and a real call. Rebuild a known working revision and repeat these steps if an update fails. Refresh the running process after changing the signing parameter. The Twilio webhook stays the same for application-only updates.

## Resource map for a fresh environment

1. **VoiceDemoData** uses `tables.yml`. Check for existing tables before creating a new stack. For empty tables, run the persona import in the root README, list versions and activate one persona. The demo resolves all four by ID.
2. **VoiceDemoHost** uses `host.yml` with `CAPABILITY_IAM`. Supply a VPC with DNS and an internet gateway, an outbound-capable subnet with free private IPs, and a current Amazon Linux 2023 ARM64 AMI. Use an availability zone that offers t4g.micro. The instance profile has no account-wide administrator policy.
3. **VoiceDemoEdge** uses `edge.yml` and the host outputs. Run `bash ops/ec2/edge-up.sh` once after the host is ready. CloudFront can take several minutes to create its VPC origin.
4. **VoiceDemoAccess** uses `access.yml`. Supply the host security group and the actual service-managed CloudFront VPC origin group in the same VPC. No internet-wide ingress is needed.
5. Create a Standard SecureString in Parameter Store at `/realtime-voice-agent/demo/twilio` with the live account's `account_sid` and `auth_token` as JSON fields. Use a secure input form. Never pass values on the command line. Build and upload as above, then run install.py without --replace for first installation.
6. Verify the new hostname, the signed menu and media stream before setting the demo number to POST to `https://<distribution-hostname>/voice`. Keep signature validation enabled.

## Stop paying for compute

Move the phone route to a working alternative first. Stopping the instance releases its automatically assigned public address and stops on-demand compute charges. EBS, storage and the phone number can still incur charges. For permanent teardown, inspect retained data and any pending releases first. Remove the access rule before deleting the edge stack, then retire the host only after CloudFront has removed the VPC origin. The data stack retains all three tables on deletion. The signing parameter and Twilio number have independent lifecycles.
