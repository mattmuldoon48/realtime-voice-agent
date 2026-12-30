# Real-Time Voice Agent

This Python service connects an inbound Twilio call to Amazon Nova 2 Sonic. Callers choose one of four personas and can interrupt the agent mid-sentence. The [public demo](ops/ec2/README.md) runs on a single ARM64 EC2 instance behind CloudFront and accepts one conversation at a time.

**Live project page:** [mattmuldoon48.github.io/realtime-voice-agent](https://mattmuldoon48.github.io/realtime-voice-agent/)

The [landing page](site/) deploys to GitHub Pages when site changes reach `main`. The animated circuit previews the route selected by the visitor. The phone keypad chooses the actual persona. The diagram is illustrative and respects reduced motion. The phone links, native persona selector, architecture details and simulated benchmark work even with JavaScript disabled.

A small local script checks [demo capacity](https://di4n2g21j73ul.cloudfront.net/demo-status) every 30 seconds while the page is visible. Available means the service passed its dependency and menu checks, has a free call slot and has room in the rolling global allowance. The check makes no reservation. Individual caller limits and phone carrier connectivity are outside its scope. Read failures show an unknown state.

**Performance measurements.** The static benchmark covers three signed synthetic WebSocket streams on December 12, 2026. First incoming audio reached the test client 854, 878 and 868 ms after stream start (median 868 ms). The test used silence and skipped the telephone network. The live counters are separate. They count cleanly stopped demo streams with sustained caller audio, final turns from both participants and outbound model audio. After five qualifying conversations, the page shows the median time from server session creation to first model audio and the number of playback clear commands sent to Twilio for interruptions. These measure server behavior, excluding dialing and menu time. The count covers this worker's lifetime. Timing and clear totals cover its latest 100 qualifying conversations. Restarting the worker clears these anonymous counters but preserves admission limits in DynamoDB.

Run `python scripts/build_site.py` to package the page and version the stylesheet, script, favicon and evaluation report by content. Preview with `python -m http.server 4174 --directory dist/site`. The production status endpoint permits browser reads only from the portfolio origin. Use a local test response for live states in a preview.

## V2.3 monitoring and portfolio results

The [V2.3 evaluation report](site/evaluation.json) records 240 passing scripted calls across four personas and six scenarios. The [reproduction guide](docs/evaluations.md) explains what the timings cover. The page shows these checks separately from live conversations and the December 12 benchmark.

CloudWatch setup preserves configured notifications and thresholds. The [offline cost estimator](docs/cost-estimates.md) uses observed speech and text counts, rates you enter and optional billed phone time. It leaves estimates blank when their inputs are incomplete.

## V2.2 offline call evaluations

From a development checkout with the locked dependencies installed, run the [scripted call matrix](docs/evaluations.md).

```bash
uv run --frozen python scripts/evaluate.py --repeats 10 --output dist/evaluation.json
```

Each repetition exercises six scenarios across all four keypad routes. The runner checks the signed webhooks, stream, selected persona, playback, turn counts, privacy settings and cleanup. It reports failures and timeouts alongside local median and p95 timings. Scripted provider replies let the test run without credentials. The measurements exclude the phone network and live inference.

## V2.1 audio and conversation continuity

The phone output filter reduces high-frequency sounds that would otherwise fold into the speech band. It adds 2.5 ms of signal delay. Lost playback acknowledgements now use the queued audio duration plus a 250 ms allowance, so the idle check can resume. During a long call, the original stream continues to handle turns while its replacement starts. The [handoff design](docs/architecture.md#long-call-continuation) explains the replay limit and failure cases.

## V2.0 reliability changes

- The Nova reader stops at end-of-stream. During hangup the agent drops queued playback and still counts final turns and usage from the closing conversation.
- Demo readiness verifies the full menu and reads the admission ledger. A missing menu entry stops a new call before it spends an admission.
- A failed activation or transcript write during cleanup can trigger a bounded final update for a confirmed session. Admin lookups follow every result page and exclude expired data.
- The [EC2 installer](ops/ec2/README.md#recover-from-an-installation-failure) checks the running image before replacement. If a replacement fails, it attempts to restore and verify the previous release.

These changes take effect when the updated application and deployment tools are installed. The benchmark above predates V2.0.

## What it demonstrates

- **Real-time bidirectional audio:** Twilio G.711 μ-law at 8 kHz ↔ Nova PCM16LE at 16/24 kHz.
- **Per-call isolation:** one `CallSession` owns stream IDs, resamplers, bounded queues, tasks, persistence ordering, and cleanup.
- **Configurable domain personas:** versioned prompts and voices live in DynamoDB; a JSON catalog imports multiple personas without a deployment.
- **Safe inbound public demo:** one Twilio number presents a four-persona DTMF menu, spoken privacy warning, durable admission budget, bounded menu retries, inactivity handling, and a three-minute total-call deadline.
- **Conversation lifecycle:** session outcomes, aggregate turn counts, and observed Nova token usage persist with deterministic ordering and TTL retention; public-demo transcript text defaults off.
- **Operational controls:** redacted local logs, bounded background workers and optional CloudWatch metrics, alarms and dashboards.
- **Security at the edge:** the service verifies signed webhooks before admission and checks the stream signature, Account SID, media format and reservation before starting Nova.
- **Resilient streaming:** barge-in clears stale playback; long calls rotate Nova sessions while retaining bounded conversation history.

```mermaid
flowchart LR
    Caller((Caller)) <--> Twilio[Twilio Voice]
    Twilio -->|signed POST /voice and /select-persona| API[FastAPI]
    API --> Admission[Demo admission and DTMF selection]
    Twilio <-->|signed WSS /media<br/>μ-law 8 kHz| Session[CallSession]
    Admission --> Session
    Session <-->|PCM16LE<br/>16 kHz in / 24 kHz out| Nova[Amazon Nova 2 Sonic]
    Admission -->|limits and personas| Dynamo[(DynamoDB<br/>personas, sessions, optional transcripts)]
    Session -->|bounded worker| Dynamo
    Session -.->|optional| CloudWatch[CloudWatch<br/>logs, metrics, alarms]
    Admin[Local admin CLI] --> Dynamo
```

**Tech stack:** Python 3.12, FastAPI, Uvicorn, Twilio Media Streams, Amazon Bedrock Nova 2 Sonic, DynamoDB, EC2, CloudFront, CloudFormation, pytest, Ruff, mypy, and `uv`. An optional AWS CDK deployment uses ECS/Fargate and CloudWatch.

## Quick start

```bash
# macOS system dependency used by the standalone microphone/speaker smoke test
brew install portaudio

uv python install 3.12
uv sync --all-groups --frozen
cp -n .env.example .env
```

Set these values in the ignored `.env`:

```dotenv
AWS_REGION=YOUR_NOVA_SUPPORTED_REGION
TWILIO_ACCOUNT_SID=YOUR_TWILIO_ACCOUNT_SID
TWILIO_AUTH_TOKEN=YOUR_TWILIO_AUTH_TOKEN
PUBLIC_BASE_URL=https://YOUR_PUBLIC_HOST
PUBLIC_MEDIA_WS_URL=wss://YOUR_PUBLIC_HOST/media
DEMO_MODE_ENABLED=true
DEMO_MAX_CALL_DURATION_SECONDS=180
DEMO_PERSIST_TRANSCRIPTS=false
```

Use a non-root AWS identity and keep AWS keys out of `.env`. The commands below assume empty tables. On an existing deployment, check the stored versions before importing updates or activating a persona.

```bash
uv run python scripts/admin.py tables ensure
uv run python scripts/admin.py personas import --file config/personas.example.json
uv run python scripts/admin.py personas list
uv run python scripts/admin.py personas activate care-coordinator --expected-version 1
```

For local testing, start a TLS tunnel such as `ngrok http 8000` in a separate terminal. Use its current host in both public URLs in `.env` before starting the service.

```bash
uv run uvicorn realtime_voice_agent.main:app --app-dir src --host 0.0.0.0 --port 8000
```

Configure one voice-capable Twilio number's incoming webhook as `POST https://YOUR_PUBLIC_HOST/voice`. Demo mode speaks the safety disclaimer and presents the configured persona menu before returning `<Connect><Stream>` for `wss://YOUR_PUBLIC_HOST/media`. This service has no outbound-call path.

## Public demo flow

1. Twilio signs `POST /voice`. The application validates the exact public URL, HMACs the caller/call identifiers, checks caller limits and capacity, verifies ledger eligibility and loads every menu label. It checks capacity again and atomically charges the durable budget before presenting the menu.
2. The caller hears the portfolio/privacy disclaimer and presses one digit for Care Coordinator, Financial Services Assistant, Travel Concierge, or History Guide. The menu allows at most three selections within 45 seconds; retries do not reset its deadline.
3. Signed `POST /select-persona` maps the digit to a configured persona ID, reloads its current version from DynamoDB, and reserves one short-lived global slot.
4. Twilio receives `<Connect><Stream>` with only an opaque reservation parameter. Persona IDs and prompts are not placed in the media URL.
5. `/media` validates the WebSocket signature, Account SID, fixed μ-law format, reservation, and selected persona version before persistence or Nova starts.
6. `CallSession` sends one interactive `Hello` text turn to Nova before opening caller audio, causing Nova to greet in the selected voice.
7. The selected persona stays in the same codec, Nova, persistence, and telemetry pipeline used by the non-demo path; continuation streams do not repeat the greeting.
8. The duration guard performs bounded idempotent cleanup at the original entry deadline (`DEMO_MAX_CALL_DURATION_SECONDS`, default 180 seconds), not three minutes after menu selection. Inactive conversations receive a short check-in after 45 seconds and disconnect after a further 15 seconds without caller activity.
9. Capacity, rolling budget, and caller-rate rejection paths speak a short message and hang up without opening Nova.

Twilio may bill answered calls even if the caller hangs up at the menu or never reaches Nova. Configure Twilio Usage Triggers, balance alerts, geographic permissions, and AWS Budgets separately.

The default rolling 24-hour allowance is 3 admissions per caller and 10 total. A failed menu lookup counts toward the local hourly attempt limit and leaves the durable allowance intact. These limits include menu-only calls and abandoned menus. DynamoDB applies both limits in one conditional ledger update. The ledger uses keyed hashes and survives restarts. Replaying a call ID cannot buy a new deadline. A separate hourly attempt limit and the active-call leases run in memory.

Deadlines are enforced by the application at callbacks, during setup, and on active media. Twilio's remote menu speech, callback delivery, and bounded cleanup can outlast a deadline; these controls are not an exact PSTN billing cutoff.

See [`docs/architecture.md`](docs/architecture.md) for component boundaries, state machines, persistence schemas, failure behavior, and design rationale.

## Persona configuration

The runtime contains no domain-specific prompt branching. Demo mode maps DTMF digits to persona IDs through `DEMO_PERSONA_CHOICES`, then loads the selected DynamoDB persona and snapshots:

```text
persona_id + name + system_prompt + voice_id + version
```

When demo mode is disabled, calls continue to use the active-persona pointer.

[`config/personas.example.json`](config/personas.example.json) includes:

- Care Coordinator
- Financial Services Assistant
- Travel Concierge
- History Guide

The catalog asks for one or two short sentences and at most one focused question, without sacrificing safety guidance. Existing DynamoDB personas are not changed by deploying code: re-run `personas import --file config/personas.example.json` to apply these prompts.

Importing a catalog is idempotent for unchanged entries. Changed entries use the stored version as the optimistic-concurrency precondition and create a new version. Activation is explicit:

```bash
uv run python scripts/admin.py personas import --file config/personas.example.json
uv run python scripts/admin.py personas activate travel-concierge --expected-version 1
uv run python scripts/admin.py personas get travel-concierge
```

Create or update a single persona from a prompt file when a catalog is unnecessary:

```bash
uv run python scripts/admin.py personas put support-assistant \
  --name "Support Assistant" \
  --voice-id matthew \
  --prompt-file ./prompt.txt \
  --expected-version 0
```

The voice ID must be supported by Nova 2 Sonic in the selected Region.

## Configuration

`.env.example` contains non-secret defaults and blank credential placeholders. Important groups:

| Group | Variables |
| --- | --- |
| Runtime | `APP_ENV`, `LOG_LEVEL`, `SERVICE_NAME` |
| AWS/Nova | `AWS_PROFILE`, `AWS_REGION`, `NOVA_MODEL_ID`, `NOVA_VOICE_ID`, sample rates, chunk size, rotation interval |
| Twilio | `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_VALIDATE_SIGNATURES`, public HTTPS/WSS URLs |
| Public demo | mode flag, DTMF-to-persona mapping, total duration, menu attempts/deadline, inactivity/grace, caller window, global concurrency, durable rolling admission budget, reservation TTL, transcript persistence |
| DynamoDB | persona/session/transcript table names, retention, persistence queue and retry limits |
| CloudWatch | metric publishing flag, independent direct-log publishing flag, log group/stream, metric namespace, telemetry queue and retry limits |
| Backpressure | malformed-frame limit, inbound/outbound audio bounds, cleanup timeouts |

Configuration is validated before paid model streaming. `STORE_PHONE_NUMBERS=true` is rejected; the current persistence contract deliberately does not store phone numbers.

## AWS and Twilio setup

### AWS

Separate bootstrap permissions from runtime access. The [EC2 host template](ops/ec2/host.yml) scopes the worker to the resources it uses.

- `bedrock:InvokeModel` on `amazon.nova-2-sonic-v1:0` for the [bidirectional streaming API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModelWithBidirectionalStream.html)
- DynamoDB table administration for bootstrap. The EC2 worker reads table metadata, personas and the admission ledger, then writes ledger and session updates.
- `ssm:GetParameter` on the demo signing parameter for the EC2 worker
- CloudWatch Logs and `cloudwatch:PutMetricData` when CloudWatch publishing is enabled
- CloudWatch alarm/dashboard administration only for the observability bootstrap command

Confirm the model is available in the selected Region. Local runs use the AWS credential provider chain. The EC2 systemd unit sets `NOVA_USE_EC2_ROLE=true` so the Nova client can obtain short-lived instance credentials through IMDSv2.

Run a direct Nova microphone/speaker check independently of Twilio:

```bash
uv run python scripts/nova_smoke.py --timeout-seconds 120
```

### Twilio

- Attach exactly one inbound voice-capable number to `POST https://YOUR_PUBLIC_HOST/voice`.
- Do not configure or grant an outbound-calling path; this application contains no Twilio REST caller.
- Keep `TWILIO_VALIDATE_SIGNATURES=true`.
- Set `PUBLIC_MEDIA_WS_URL` to the exact URL placed in TwiML. Signature validation is URL-sensitive.
- Reconfigure both public URLs whenever a temporary tunnel hostname changes.
- Add Twilio Usage Triggers, balance alerts, and restrictive geographic permissions; application limits cannot prevent the initial PSTN charge.

## Health and readiness

```bash
curl -i http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
uv run python scripts/admin.py preflight
```

- `/health` is dependency-free process liveness.
- `/ready` and `admin.py preflight` share the same bounded, read-only AWS readiness service.
- Readiness checks AWS identity, DynamoDB table/index/TTL contracts and the active persona. In demo mode it also resolves every configured menu digit and reads the environment’s admission ledger. These checks make no calls to Nova and spend no admissions.
- A missing menu or unreadable ledger returns HTTP 503 with `DEMO_MENU_UNAVAILABLE` or `DEMO_LEDGER_UNAVAILABLE`. A busy worker or a full allowance can still pass readiness. Use `/demo-status` for caller availability.

## Persistence and transcript retrieval

Three DynamoDB tables separate access patterns:

- `RealtimeVoiceAgentPersonas`: versioned persona records plus one active-persona pointer.
- `RealtimeVoiceAgentSessions`: lifecycle metadata keyed by application session ID, with `CallSidIndex` for Twilio call lookup.
- `RealtimeVoiceAgentTranscriptTurns`: FINAL turns keyed by session ID and numeric turn number.

Session and transcript rows have a seven-day default TTL. Admin queries exclude expired sessions and turns even while DynamoDB deletion is pending. The call ID lookup returns the latest retained session across all pages. The admission ledger has its own rolling expiration.

The persistence queue must hold at least two data events. The retry base delay must be greater than zero and at most one second. The cleanup timeout must be finite and positive. Existing defaults meet these requirements.

With the default `DEMO_PERSIST_TRANSCRIPTS=false`, public-demo sessions retain lifecycle metadata, selected persona version, outcomes, and aggregate turn counts but do not write transcript-content rows. The disclaimer still instructs callers not to provide sensitive information.

```bash
uv run python scripts/admin.py transcripts get --session-id SESSION_ID
uv run python scripts/admin.py transcripts get --call-sid TWILIO_CALL_SID
```

## Observability

Local logs are newline-delimited JSON. The sanitizer recursively redacts auth material, credentials, phone fields, prompts, raw audio, and transcript text. Twilio identifiers are hashed before logging. Per-frame success logs are DEBUG-only; INFO retains lifecycle summaries and errors.

Enable CloudWatch in `.env`, then run the bootstrap command to configure log retention, create any missing alarms and update the dashboard. Run only one bootstrap at a time. Existing alarms keep their settings.

```bash
CLOUDWATCH_ENABLED=true
CLOUDWATCH_LOG_GROUP=/realtime-voice-agent/application
CLOUDWATCH_METRIC_NAMESPACE=RealtimeVoiceAgent/VoiceAgent
uv run python scripts/observability.py bootstrap
```

Metrics use only bounded `Environment`, `Component`, and optional `Outcome` dimensions. Call, session, stream, phone, and persona identifiers are intentionally excluded from metric dimensions.

`CLOUDWATCH_LOGS_ENABLED=false` disables direct application log delivery without disabling custom metrics. The CDK deployment sets this flag because ECS already forwards stdout to CloudWatch; enabling both paths duplicates application logs. Local runs can enable direct delivery when no host log collector exists.

Terminal session records and aggregate completion logs contain observed input/output speech/text token totals. `nova_usage_status` is `MISSING`, `PARTIAL`, or `OBSERVED`, with observed/expected stream counts. Counters include continuation streams and avoid summing cumulative totals repeatedly. `OBSERVED` means telemetry was received, not that the final bill is complete: reconcile with Bedrock and Twilio billing. No extra per-call CloudWatch metric dimensions are created.

## Deployment

You can [build and smoke-test the ARM64 worker](ops/ec2/README.md#prepare-the-arm64-worker-without-aws) without AWS credentials. The manual build produces a checksummed Docker archive. Upload and replacement are separate steps.

The [single-instance EC2 deployment](ops/ec2/README.md) uses a CloudFront VPC origin and one ARM64 worker. It allows one active or reserved media session at a time. The role retrieves the Twilio signing configuration from Parameter Store at startup.

Local Uvicorn plus a TLS tunnel is the shortest path for development. The optional CDK deployment uses exactly one ARM64 ECS/Fargate task (0.25 vCPU, 512 MiB) behind an Application Load Balancer and CloudFront, with Secrets Manager credentials, least-privilege task permissions, and non-root container execution. Container Insights is disabled; standard ECS service metrics and application metrics remain available. The single-task invariant makes process-local concurrency and caller-rate limits global; task autoscaling is intentionally disabled until a shared atomic lease store exists. The admission budget is durable independently of that invariant.

```bash
npx aws-cdk@2.1150.0 synth -c environment=deployment
```

For a deployment with an existing Twilio secret:

```bash
npx aws-cdk@2.1150.0 synth \
  -c environment=deployment \
  -c twilioSecretName=YOUR_SECRET_NAME
```

Review synthesized resources and costs before deployment.

For Fargate, validate the two-call workload and monitor CPU, memory, queue overflow and first-audio latency after deployment. Rotation defaults to 420 seconds, beyond the demo deadline but below the configured 450-second safety ceiling for longer non-demo calls.

A local ARM64 container check at 0.25 CPU/512 MiB sustained two real WebSocket connections for 60 seconds, processing 3,000 inbound and outbound audio frames per call without queue failure. Peak process RSS was 73.1 MiB; synthetic clients and synthetic upstream audio shared the same CPU quota. This verifies the local network/codec path, not live Bedrock/Twilio latency.

Use CDK only for the Fargate path. For the EC2 demo, follow the [image update and verification steps](ops/ec2/README.md#ship-an-update-to-the-same-host). Import changed persona definitions separately. Existing `.env` overrides take precedence over new defaults. Provider billing alerts, Twilio Usage Triggers, and notification recipients still require account-specific setup; this repository does not configure them automatically.

## Quality gates

The GitHub Actions workflow runs the same checks as local development:

```bash
uv lock --check
uv sync --all-groups --frozen
uv run ruff format --check .
uv run ruff check .
uv run python scripts/check_site.py
uv run mypy src
uv run pytest
```

The suite covers audio conversion, protocol parsing, signature rejection, lifecycle transitions, cleanup races, backpressure, persistence ordering and retries, persona import/versioning, observability redaction/cardinality, readiness, concurrency isolation, continuation, and synthesized infrastructure controls.

## Repository layout

```text
config/personas.example.json       example domain persona catalog
docs/architecture.md               design and operational rationale
ops/ec2/                            CloudFormation templates and EC2 release scripts
scripts/admin.py                    local persona/table/transcript CLI
scripts/nova_smoke.py               direct Nova audio smoke test
scripts/observability.py            CloudWatch bootstrap CLI
src/realtime_voice_agent/
  admin/                            local administration
  audio/                            μ-law/PCM conversion and resampling
  demo.py                           public-demo admission, deadlines, capacity, and leases
  deployment/                       AWS CDK application and stack
  nova/                             protocol, SDK transport, continuation
  observability/                    logging, metrics, CloudWatch workers
  persistence/                      DynamoDB personas, sessions, transcripts, and durable demo budget
  telephony/                        Twilio events, webhook, CallSession
  config.py                         validated environment boundary
  main.py                           FastAPI composition root
  readiness.py                      bounded dependency checks
tests/unit/                         deterministic behavioral tests
```

## Security and privacy posture

- Keep AWS keys, Twilio credentials, private caller numbers, real call IDs, raw audio and transcripts out of Git. The site publishes the dedicated demo number.
- `/voice`, `/select-persona`, and `/media` fail closed on invalid signatures.
- The service verifies the media format, Account SID, reservation and selected persona version before creating a demo session or starting Nova.
- The expiring admission ledger stores keyed hashes of caller and call identifiers with admission timestamps. The hourly attempt counters stay in memory.
- Demo transcript-content persistence defaults off.
- Blocking DynamoDB and CloudWatch calls are kept out of per-frame loops.
- Queue sizes, reservation lifetimes and the demo call duration have explicit limits.
- Raw audio and transcript text are not logged by default.
- Administration and transcript retrieval remain local-only.
- This project is not a compliance certification and should not be used for production regulated data without a separate threat model, controls review, and operational program.

## References

- [Amazon Nova 2 Sonic getting started](https://docs.aws.amazon.com/nova/latest/nova2-userguide/sonic-getting-started.html)
- [Bedrock bidirectional streaming API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModelWithBidirectionalStream.html)
- [Twilio Media Streams WebSocket messages](https://www.twilio.com/docs/voice/media-streams/websocket-messages)
- [Twilio `<Stream>` TwiML](https://www.twilio.com/docs/voice/twiml/stream)
- [FastAPI](https://fastapi.tiangolo.com/)
- [`uv`](https://docs.astral.sh/uv/)
