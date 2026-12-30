# EC2 voice demo

This deployment runs one ARM64 worker in us-east-1. CloudFront terminates public HTTPS and WSS, forwards viewer headers except Host, disables caching, and uses its private VPC origin for HTTP on port 8000. The origin application port accepts only the service-managed CloudFront security group. There is no public SSH or public application listener in the security group. The instance uses outbound internet access for AWS APIs and updates. The public IPv4 address can change. Keep the CloudFront hostname in Twilio.

A systemd unit runs the non-root Docker image on the host network with IMDSv2 required, a read-only filesystem, no Linux capabilities and a 600 MiB memory limit. The worker obtains the encrypted signing configuration from Parameter Store at startup and uses the EC2 role for DynamoDB and Nova. No credentials belong in the image or the templates. A reboot or a redeployment interrupts an active call.

## Limits and privacy

- One simultaneous reservation or media session. Callers select one of four personas from the keypad menu.
- The worker checks the menu before charging an admission. Each accepted initial webhook uses a slot, even when the caller hangs up at the menu. DynamoDB permits three admissions per caller and ten total over a rolling 24 hours. Signed retries of a call do not consume extra slots. The separate hourly attempt limit resets on restart.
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

The three GET requests should return 200 and the unsigned POST should return 403. The public `/demo-status` endpoint reports `available`, `busy`, `daily_limit` or `unknown` with anonymous worker totals. Only that endpoint permits cross-origin browser reads from the portfolio origin. The website polls every 30 seconds while visible. The worker shares dependency checks for 15 seconds and checks local occupancy immediately. Status reads never open a call, consume an admission or invoke the model. The demo readiness check requires the configured personas and a readable admission ledger. A full ledger can still pass readiness because the daily cap is a separate availability condition. Caller-specific limits still apply.

The [measurement definitions](../../README.md) distinguish simulated checks from live calls. The public sample window lives in memory. Restarting the worker resets those counters. Admission budgets survive restarts. Check for any active telephone calls and recent admissions before replacement.

A full test also needs persona selection, a WebSocket connection and audible model output. Use a short inbound call with synthetic questions. In Systems Manager Run Command, inspect the instance from the VoiceDemoHost stack with `systemctl status voice`, `docker stats --no-stream voice-demo` or `journalctl -u voice --since '15 min ago'`. Avoid exporting logs or credentials.

## Prepare the ARM64 worker without AWS

Build on a development machine or a GitHub runner. Keep the running demo out of the build process. No AWS session, Twilio credentials or local `.env` file is needed. Docker needs network access to fetch the pinned base images, packages and locked dependencies. The smoke test runs on loopback with external networking disabled.

**From a Git checkout** use a clean, reviewed commit. Check the active Docker context first. Use Bash, Git, `shasum` and a Docker engine that can run Linux ARM64 containers and supports [saving one platform](https://docs.docker.com/reference/cli/docker/image/save/#platform). An Apple silicon Mac with current Docker Desktop works as an ARM64 builder.

```bash
uv lock --check
uv run --frozen pytest -q
docker context show
bash ops/ec2/build.sh
```

**From a portable source kit** with a prebuilt `dist/ec2-source` folder, run the following from the extracted project root. This builds the frozen snapshot, ignoring subsequent source edits. To generate a new snapshot, run `bash ops/ec2/build.sh --prepare` from the reviewed Git checkout and keep the matching release scripts with it. Preparation needs neither Docker nor AWS.

```bash
bash ops/ec2/build.sh --from-export
```

**From GitHub Actions** once the workflow is on the default branch, select **Actions → Build EC2 worker → Run workflow**. Select the reviewed revision with passing CI. Download and extract the `voice-linux-arm64-<commit>` artifact to `dist/ec2-<commit>/` in the matching checkout. The manual workflow retains the artifact for three days. It does not publish to a registry, access AWS or replace the worker. Treat artifacts from public repositories as public.

All paths use a Git snapshot limited to the Docker inputs. The builder checks Linux ARM64 and the source revision, starts Uvicorn under the container limits and checks health, signed TwiML and unsigned rejection. The smoke test uses temporary credentials generated locally, with demo mode disabled. It never opens a phone call, reads the admission ledger or tests Nova. On success, `dist/ec2-<commit>/` contains the tagged `voice.tar.gz`, the builder's platform, revision and image ID in `BUILD`, and `SHA256SUMS`. Preserve prior outputs separately before rebuilding the same revision.

## Ship an update to the same host

Use a non-root session for the correct account and the same source revision as the build. Check that CI passed. Set `revision` from the checkout, or use `revision=$(cat dist/ec2-source/REVISION)` in the portable kit. Compare the revision and archive checksum with the trusted build output. A checksum beside an archive alone cannot authenticate its source.

```bash
revision=$(git rev-parse HEAD)
bundle="dist/ec2-$revision"
(cd "$bundle" && shasum -a 256 -c SHA256SUMS && cat BUILD SHA256SUMS)
```

Stop if verification fails. The next command uploads the archive to S3 and uses Systems Manager to stage the image. It does not restart the service.

```bash
uv run --frozen python ops/ec2/upload.py "$bundle/voice.tar.gz"
```

The upload runs preflight with `APP_ENV=demo` and `DEMO_MODE_ENABLED=true`. It checks all four menu entries and reads the admission ledger before staging the new image ID. A failed preflight can leave an earlier staging ID in place. Continue only after success. Copy **Staged image ID** from this upload, including the `sha256:` prefix. Use the ID reported by the host, not the archive checksum.

Before replacing the single worker, check for active telephone calls and recent admissions. Replacement interrupts any call in progress. The installer requires `--image` and rejects a different staged image before modifying service files or restarting. After a mismatch, identify which upload succeeded before proceeding.

```bash
printf 'Staged image ID from this upload: '
IFS= read -r image
uv run --frozen python ops/ec2/install.py --replace --image "$image"
```

The installer runs a standalone Python 3.9+ script on the instance through Systems Manager. First installation requires an empty destination. `--replace` requires the previous launcher, environment file and unit. The installer checks both Docker images and confirms that `voice-demo` is running the image pinned by the installed `host.env`. If the container is stopped, missing or running another image, replacement stops before writing release files or restarting the service. Reconcile the running container and the installed configuration before retrying. Once the checks pass, the installer saves the previous files in `/var/lib/voice/pending-release` before changing the service. Avoid overlapping uploads or pruning local images during the rollout.

The installer allows 135 seconds for the candidate and another 135 for recovery inside a 300-second execution timeout. For both candidate and recovery, it requires a local HTTP 200 from `/ready`, then verifies that Docker reports `State.Running=true` and the expected image ID for `voice-demo`. Check the public endpoints and make a short call after an update. The Twilio webhook stays the same for application-only updates. Refresh the worker after changing the signing parameter.

### Recover from an installation failure

- If the candidate fails during replacement, the installer restores the saved launcher, `host.env` including the previous image ID, and systemd unit. It restarts the worker and repeats the local checks. A successful recovery still reports a failed update. Verify public availability and fix the candidate before retrying. A failed first install instead attempts to disable and remove its new service.
- If recovery fails or the command is interrupted, inspect the command status, service, container image ID and pending files through Systems Manager. The pending directory blocks further installs. After confirming the command has stopped, use the saved files to recover a complete previous release if necessary. Verify readiness and the image ID before archiving the pending directory outside the application path. A hard host failure can interrupt automatic recovery.
- The running unit pins its image through `/opt/voice/host.env`. Recovery leaves `/var/lib/voice/verified-image` pointing to the staged image, so upload the corrected image again before retrying. Staged archives in the private stack bucket expire after one day. Rollback only covers local release files and the image selection. It cannot reverse changes to the signing parameter, DynamoDB or upstream services.

## Resource map for a fresh environment

1. **VoiceDemoData** uses `tables.yml`. Check for existing tables before creating a new stack. For empty tables, run the persona import in the root README, list versions and activate one persona. The demo resolves all four by ID.
2. **VoiceDemoHost** uses `host.yml` with `CAPABILITY_IAM`. Supply a VPC with DNS and an internet gateway, an outbound-capable subnet with free private IPs, and a current Amazon Linux 2023 ARM64 AMI. Use an availability zone that offers t4g.micro. The instance profile has no account-wide administrator policy.
3. **VoiceDemoEdge** uses `edge.yml` and the host outputs. Run `bash ops/ec2/edge-up.sh` once after the host is ready. CloudFront can take several minutes to create its VPC origin.
4. **VoiceDemoAccess** uses `access.yml`. Supply the host security group and the actual service-managed CloudFront VPC origin group in the same VPC. No internet-wide ingress is needed.
5. Create a Standard SecureString in Parameter Store at `/realtime-voice-agent/demo/twilio` with the live account's `account_sid` and `auth_token` as JSON fields. Use a secure input form. Never pass values on the command line. Build and upload as above, then run `install.py --image "$image"` without `--replace` for first installation.
6. Verify the new hostname, the signed menu and media stream before setting the demo number to POST to `https://<distribution-hostname>/voice`. Keep signature validation enabled.

## Stop paying for compute

Move the phone route to a working alternative first. Stopping the instance releases its automatically assigned public address and stops on-demand compute charges. EBS, storage and the phone number can still incur charges. For permanent teardown, inspect retained data and any pending releases first. Remove the access rule before deleting the edge stack, then retire the host only after CloudFront has removed the VPC origin. The data stack retains all three tables on deletion. The signing parameter and Twilio number have independent lifecycles.
