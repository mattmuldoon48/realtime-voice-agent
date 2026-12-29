# Real-Time Voice Agent Architecture

## System goals

The service maintains a low-latency, full-duplex voice path between Twilio Media Streams and Amazon Nova 2 Sonic while keeping persistence and telemetry out of the per-frame loop. Its primary invariants are:

1. Authenticate public telephony traffic before accepting media or touching AWS backends.
2. Preserve the exact audio contracts on both external boundaries.
3. Isolate all mutable state by call.
4. Bound memory, latency, retries, and cleanup waits.
5. Persist reproducible persona/session/transcript state without logging sensitive content.
6. Normalize external failures into controlled error and metric categories.

## System context

```mermaid
flowchart TB
    Caller((Telephone caller))
    Twilio[Twilio Voice and Media Streams]
    App[FastAPI application]
    Session[Per-call CallSession]
    Nova[Amazon Nova 2 Sonic]
    Personas[(DynamoDB Personas)]
    Sessions[(DynamoDB Sessions)]
    Turns[(DynamoDB Transcript Turns)]
    Telemetry[Optional CloudWatch logs, metrics and alarms]
    Admin[Local administration CLI]

    Caller <--> Twilio
    Twilio -->|signed POST /voice and /select-persona| App
    Twilio <-->|signed WSS /media| Session
    App --> Session
    Session <-->|bidirectional event stream| Nova
    App -->|menu and selection| Personas
    App -->|admission ledger| Sessions
    Session --> Personas
    Session --> Sessions
    Session -.->|when enabled| Turns
    Session -.-> Telemetry
    Admin --> Personas
    Admin --> Sessions
    Admin --> Turns
```

The application is one asynchronous Python process. The boundaries are modules and typed ports, not networked microservices. This avoids additional serialization and coordination in the audio path while preserving replaceable adapters around Twilio, Nova, DynamoDB, and CloudWatch.

## Component boundaries

| Component | Responsibility | Explicitly does not own |
| --- | --- | --- |
| `main.py` | FastAPI composition, lifespan, routes, WebSocket task orchestration | codec logic, Nova event encoding, DynamoDB schema logic |
| `telephony/webhook.py` | Twilio signature validation and `<Connect><Stream>` TwiML | session state |
| `telephony/events.py` | Parse/serialize typed Twilio events and commands | audio conversion |
| `telephony/session.py` | Per-call state machine, queues, resamplers, task ownership, persistence ordering, cleanup | global call registry, blocking AWS I/O |
| `audio/codecs.py` | raw μ-law/PCM conversion and stateful rate conversion | containers such as WAV or AU |
| `nova/events.py` | Nova event construction, protocol state, output parsing, FINAL transcript assembly | SDK credentials and network transport |
| `nova/aws_transport.py` | experimental AWS SDK adapter and credential resolution | call lifecycle policy |
| `nova/continuation.py` | bounded long-call stream rotation and history handoff | Twilio state |
| `persistence/*` | immutable persistence values, narrow ports, DynamoDB implementation | media processing |
| `observability/*` | sanitization, bounded publishing, fixed metrics, resource bootstrap | transcript or audio storage |
| `readiness.py` | bounded AWS, table, TTL, index, menu and ledger reads | liveness, model invocation |
| `admin/cli.py` | local persona/table/transcript operations and persona-catalog import | public HTTP administration |
| `deployment/*` | optional single-service AWS infrastructure | runtime business logic |

Keeping the experimental `aws-sdk-bedrock-runtime` types inside the Nova adapter is deliberate. SDK and event-shape changes should not propagate into call, telephony, or persistence code.

## Call sequence

This diagram shows the direct, active-persona flow with transcript persistence and telemetry enabled. The [public demo](#public-demo-call-entry) adds a keypad menu and reservation before the media stream opens. Its EC2 configuration disables transcript writes and custom CloudWatch publishing.

```mermaid
sequenceDiagram
    participant T as Twilio
    participant A as FastAPI
    participant P as Persona store
    participant C as CallSession
    participant N as Nova 2 Sonic
    participant D as Session/transcript store
    participant W as Telemetry worker

    T->>A: POST /voice + X-Twilio-Signature
    A->>A: Validate exact public URL signature
    A-->>T: TwiML Connect Stream
    T->>A: WSS /media handshake + signature
    A->>A: Validate signature before accept
    A->>P: Load active persona
    P-->>A: Versioned persona snapshot
    A->>C: Create isolated call state
    T->>C: start event
    C->>C: Validate Account SID and media format
    C->>D: Queue STARTING session record
    C->>N: Open stream and send persona prompt
    C->>D: Queue ACTIVE transition
    loop Caller speech
        T->>C: base64 μ-law media
        C->>C: decode and statefully resample
        C->>N: PCM16LE 16 kHz
    end
    loop Model output
        N->>C: PCM16LE 24 kHz and protocol events
        C->>C: statefully resample and μ-law encode
        C-->>T: media / mark / clear commands
        C->>D: Queue FINAL transcript turns
        C->>W: Queue bounded metrics and safe logs
    end
    T->>C: stop or socket close
    C->>N: End input and close stream
    C->>D: Drain accepted writes and conditionally finalize session
    C->>W: Emit exactly-once terminal metrics
```

## Public demo call entry

Demo mode adds an inbound-only admission layer before the existing media runtime. It does not create persona-specific services or modify the Nova/audio pipeline.

```mermaid
flowchart LR
    Call[One Twilio number] --> Voice[Signed POST /voice]
    Voice --> Gate[Admission controller]
    Gate -->|eligible| Prepare[Resolve every menu label]
    Prepare -->|complete| Charge[Recheck capacity and charge ledger]
    Charge -->|admitted| Menu[Spoken disclaimer and DTMF menu]
    Menu --> Select[Signed POST /select-persona]
    Select --> Personas[(Versioned persona store)]
    Select --> Reserve[Opaque short-lived reservation]
    Reserve --> Media[Signed WSS /media]
    Media --> Validate[Account, format, reservation, persona version]
    Validate --> Greeting[Interactive Hello to Nova]
    Greeting --> Runtime[Shared CallSession and Nova runtime]
    Gate -->|rate, capacity, or budget reached| Busy[Short Say and Hangup]
    Prepare -->|unavailable| Busy
    Charge -->|rejected| Busy
```

`DEMO_PERSONA_CHOICES` maps DTMF digits to persona IDs. Menu labels and the selected prompt, voice, and version are loaded from the existing persona repository. Application code contains no prompt branches. The selection callback places only an opaque reservation token in Twilio's `<Stream><Parameter>`; it does not expose the persona ID or prompt in the media URL.

After validation, `CallSession` sends one interactive USER text turn containing `Hello` before opening caller audio. Nova therefore produces the first spoken response with the selected Nova voice. Only the initial Nova stream receives this greeting request. Twilio voices the menu and rejection notices through `<Say>`.

The signed `/voice` form supplies `From` and `CallSid`. Both are immediately transformed into domain-separated HMAC keys using the Twilio auth token. Hourly attempt history, menu state, opaque reservations and active leases remain in process memory. The DynamoDB admission ledger stores both keyed hashes and the admission time to enforce per-caller and total limits across restarts. The ledger excludes caller phone numbers and raw call IDs.

| Limit | Environment variable | Default | Behavior |
| --- | --- | ---: | --- |
| total call duration | `DEMO_MAX_CALL_DURATION_SECONDS` | 180 | deadline starts at `/voice`, including menu and setup; closes with `DEMO_TIME_LIMIT` |
| caller call starts | `DEMO_RATE_LIMIT_MAX_CALLS` | 3 | rolling per-caller limit |
| caller window | `DEMO_RATE_LIMIT_WINDOW_SECONDS` | 3,600 | expires caller HMAC timestamps |
| active and pending calls | `DEMO_GLOBAL_CONCURRENCY_LIMIT` | 2 | rejects before Nova starts |
| admission budget | `DEMO_BUDGET_MAX_CALLS` | 10 | durable rolling allowance charged before the menu; no refunds |
| per-caller admissions | `DEMO_BUDGET_MAX_CALLS_PER_CALLER` | 3 | durable per-caller share of the rolling budget |
| budget window | `DEMO_BUDGET_WINDOW_SECONDS` | 86,400 | expires ledger admissions logically, independently of DynamoDB TTL deletion |
| reservation lifetime | `DEMO_RESERVATION_TTL_SECONDS` | 30 | recovers abandoned menu capacity |
| menu selections | `DEMO_MENU_MAX_ATTEMPTS` | 3 | rejects further selections without opening Nova |
| menu deadline | `DEMO_MENU_TIMEOUT_SECONDS` | 45 | original entry deadline, never reset by retries |
| conversational inactivity | `DEMO_IDLE_TIMEOUT_SECONDS` | 45 | warns after no caller speech or ordinary assistant playback |
| idle warning grace | `DEMO_IDLE_WARNING_SECONDS` | 15 | disconnects without renewed caller activity; warning playback does not restart the grace |
| transcript content | `DEMO_PERSIST_TRANSCRIPTS` | false | keeps session metadata/turn counts but skips transcript rows |

A signed entry must pass the local rate and capacity limits and a read-only caller-specific ledger check before loading any labels. Menu preparation uses the original entry deadline. Concurrent retries for the same call wait for that preparation. Other callers can still select a persona or release a lease. Capacity is checked again before the conditional ledger write. Selection callbacks cannot see an entry until the charge succeeds. Retries reuse only the digit and label pairs. A valid selection still fetches the current persona and pins its version.

Pending reservations count against concurrency, so simultaneous selection callbacks cannot oversubscribe Nova. A claimed lease remains active until the media route's `finally` block releases it. The duration guard calls the same idempotent `CallSession.close()` path used by disconnect and shutdown.

Admission budget operations use a conditional-update ledger in the sessions table keyed by `demo-budget#<environment>`. Concurrent updates retry within a bounded limit; storage failure rejects admission. Charges happen at initial `/voice`, so abandoned menus consume budget too. Existing calls within a process keep their original deadlines; a call replayed after process restart cannot spend its prior admission again to obtain a new deadline. Caller-rate counters and concurrency leases still require the single-task deployment invariant.

Inactivity detection observes sustained input PCM energy and model interruptions rather than treating silence frames or echoed USER text as caller speech. Assistant playback and marks prevent ordinary responses from triggering a premature check-in. All audio frames still reach Nova; this is a call-lifecycle policy, not silence suppression or a replacement for the model's turn detector. Background noise can extend apparent activity, so the hard application deadline remains the outer cost bound.

Each signed menu webhook has a ten-second processing deadline for admission and persona reads, measured from handler entry. A timeout returns a spoken rejection. A late failed callback cannot revoke a simultaneous successful reservation. This leaves time for network transit under the [Twilio voice webhook limit](https://www.twilio.com/docs/usage/webhooks/webhooks-connection-overrides). A claimed media slot is released even if setup fails or cleanup is cancelled.

Menu responses request callbacks even for no input and clip the gather wait to the remaining menu allowance. The application rejects expired callbacks and claims, bounds async setup, and disconnects active media at the original deadline. Remote Twilio speech playback, network delivery, and bounded cleanup may finish later; no outbound Twilio call-control watchdog is used, so the deadline is not an exact billed-PSTN-duration guarantee.

Twilio may emit `dtmf` events after the bidirectional stream starts. The parser validates the event shape, discards the pressed digit instead of retaining or logging it, and keeps the active voice session running.

Capacity and budget use the same public response to avoid exposing internal thresholds. Per-caller rejection has a distinct but still bounded message. Every rejection uses `<Say>` followed by `<Hangup>`; no Nova stream or persistence session is created.

There is no outbound-call route, TwiML dial operation, or Twilio REST client. The only telephone entry is an inbound webhook attached to one voice-capable Twilio number.

## Audio contracts

| Stage | Encoding | Rate | Channels | Width | Container |
| --- | --- | ---: | ---: | ---: | --- |
| Twilio inbound payload | G.711 μ-law | 8,000 Hz | 1 | 8-bit companded | none; raw bytes in base64 |
| Decoded inbound | signed PCM | 8,000 Hz | 1 | 16-bit | none |
| Nova input | PCM16LE | 16,000 Hz | 1 | 16-bit | none |
| Nova output | PCM16LE | 24,000 Hz | 1 | 16-bit | none |
| Resampled outbound | signed PCM | 8,000 Hz | 1 | 16-bit | none |
| Twilio outbound payload | G.711 μ-law | 8,000 Hz | 1 | 8-bit companded | none; raw bytes in base64 |

Inbound processing:

```text
base64 decode → μ-law decode → stateful 8 kHz to 16 kHz resample → Nova bytes
```

Outbound processing:

```text
Nova bytes → stateful 24 kHz to 8 kHz resample → μ-law encode → base64 encode
```

Base64 is transport encoding, not audio encoding. No WAV, AU, or other header is introduced. Resampler state remains attached to the call for its lifetime; treating each WebSocket frame as an independent clip would create discontinuities and incorrect boundary behavior.

Python is constrained to 3.12 because this implementation uses `audioop` for μ-law conversion and stateful rate conversion. Python 3.13 removed `audioop`; widening the version requires a replacement codec/resampler and revalidation of chunked conversion, latency, and audio quality.

## Per-call state and concurrency

`CallSession` owns:

- application session ID, Twilio call/stream IDs, and immutable persona snapshot
- lifecycle state and first terminal outcome
- inbound and outbound resampler state
- bounded inbound audio queue
- bounded generation-aware outbound command buffer
- bounded persistence command queue and worker
- Nova transport and continuation state
- transcript turn counter and source-event deduplication
- timestamps, task handles, failure code, and cleanup state

There is no module-level current-call state. Concurrent WebSockets construct independent `CallSession` objects, transports, buffers, and repositories. A failure or queue overflow terminates only its owning call.

### Lifecycle

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> STARTING: valid Twilio start
    STARTING --> ACTIVE: Nova and persistence ready
    ACTIVE --> CLOSING: stop, disconnect, shutdown
    CREATED --> FAILED: validation/setup failure
    STARTING --> FAILED: setup/queue/model failure
    ACTIVE --> FAILED: media/model/persistence failure
    CLOSING --> CLOSED: bounded cleanup completes
    FAILED --> CLOSED: bounded cleanup completes
```

The first terminal transition wins. Later stop, socket-close, model-error, or shutdown signals reuse idempotent cleanup rather than replacing the recorded outcome.

## Backpressure and non-blocking I/O

| Buffer | Producer | Consumer | Overflow behavior |
| --- | --- | --- | --- |
| inbound audio queue | Twilio reader | Nova input writer | fail the call with `TWILIO_AUDIO_QUEUE_OVERFLOW` |
| outbound command buffer | Nova observer | Twilio WebSocket writer | fail the call instead of accumulating playback latency |
| persistence queue | call coordinator | background DynamoDB worker | fail deterministically with `PERSISTENCE_QUEUE_OVERFLOW` |
| telemetry queue | application/session events | application-level CloudWatch worker | report once locally and drop additional telemetry; do not fail audio |

DynamoDB and CloudWatch clients are synchronous. Calls are dispatched from background workers or through `asyncio.to_thread`; neither runs in a per-frame read/write loop. Queue bounds convert overload into controlled failure instead of unbounded memory growth and ever-increasing conversation delay.

Persistence retries use bounded attempts and delay. Telemetry retries are also bounded, but telemetry failure is intentionally non-fatal to a call. Persistence failure is call-relevant because it compromises the recorded lifecycle/transcript contract.

## Telephone audio and playback

The 24 kHz model output goes through a stateful 121-tap low-pass filter before 3:1 decimation. It uses a Hann window and a 3.7 kHz cutoff. The 60-sample group delay is 2.5 ms. The converter keeps the sample phase and recent PCM across packet boundaries and clears that state on completion or interruption. The last 2.5 ms of filter tail is discarded at each reset to keep the wire duration unchanged. The inbound 8 to 16 kHz path is unchanged.

The session estimates playback time using queued and delivered μ-law bytes at 8,000 bytes per second. A mark can confirm playback early. If a mark or completion goes missing, the estimate plus a 250 ms allowance bounds the wait before the usual idle timer. A later mark covers earlier audio. An interruption resets the estimate, and acknowledgements from a cleared response cannot extend it. The warning keeps its original grace period.

## Interruption and outbound ordering

Nova interruption events advance a monotonically increasing playback generation. The outbound buffer atomically removes unsent media and marks from older generations, then sends Twilio `clear`. Marks correlate response playback without placing response IDs in metric dimensions.

Generation checks prevent a race in which stale model audio is emitted after the caller has interrupted. Only the active generation can enqueue playback commands.

## Long-call continuation

Nova bidirectional streams have a bounded connection lifetime. The continuation adapter rotates before that limit:

1. Retain only bounded immutable FINAL transcript history.
2. Start a replacement stream with the same persona snapshot and model configuration.
3. Keep the original stream active during startup. Send the snapshot and newly finalized turns as non-interactive history with the original speaker roles.
4. Open input, replay the bounded audio buffer and switch routing under one lock. Discard stale playback still queued in the application. Audio already delivered to Twilio can still play. Continue recording its usage separately.
5. Retire the previous stream with bounded cleanup.

The replacement has 10 seconds to start. Catching up on newly finalized history, opening input and replaying up to three seconds of audio share a one-second switch deadline. Retirement has a separate two-second limit. If the new stream cannot carry the final turns, the unfinalized input overruns the replay window during startup, or a turn arrives too late to append, the call reports a continuation failure. The replay buffer can overlap finalized speech because the provider does not give this adapter exact audio boundaries.

Twilio state, application session identity, resamplers, persistence ordering, and turn counters remain unchanged. Startup and handoff failures are normalized separately so the call can record a precise terminal cause.

The default rotation interval is 420 seconds; normal three-minute demos therefore avoid an unnecessary replacement. Long non-demo calls retain bounded history and replay. Usage observations from retiring streams remain attributable to their generation even though stale audio/transcripts are suppressed. Per-stream cumulative high-water marks prevent duplicate observations from inflating token counts.

## Persona model

Domain behavior is data, not application branching. A persona contains:

| Field | Purpose |
| --- | --- |
| `persona_id` | stable administration identifier |
| `name` | operator-facing label |
| `system_prompt` | model behavior and boundaries |
| `voice_id` | Nova voice selection |
| `version` | optimistic-concurrency and reproducibility value |
| `active` | whether the active pointer selects this persona |
| timestamps | audit-friendly creation/update times |

`config/personas.example.json` is a generic catalog consumed by `personas import`. The loader forbids unknown fields, blank values, empty catalogs, and duplicate IDs. Import compares each definition with the stored value, skips unchanged records, and supplies the current version when an update is required.

Activation is a separate optimistic operation. Direct calls use the active persona. Demo calls use the selected persona after verifying its reserved version. Each call snapshots the persona and persists its ID and version. Mid-call edits cannot change active behavior or make the transcript/session record ambiguous.

## Persistence model

### Personas table

Partition key: `persona_id`.

Normal rows store the versioned persona fields. A reserved pointer row identifies the active persona. Optimistic conditions prevent stale updates from silently replacing newer changes.

### Sessions table

Partition key: `session_id`. `CallSidIndex` supports lookup by Twilio call SID.

Stored call data includes Twilio call and stream identifiers, persona ID/version, model ID, lifecycle timestamps, status, bounded outcome/reason/error codes, turn counts, duration, observed Nova input/output speech/text token counts, usage coverage status and stream counts, and TTL. Phone numbers are not stored. Usage status distinguishes missing/partial telemetry from observed usage, but never certifies final billing completeness.

The terminal update requires an existing session without an end timestamp. After a confirmed create, an activation or transcript failure can trigger a single conditional recovery attempt. A failed or unconfirmed create never authorizes recovery. An in-flight terminal write with an uncertain result is not replayed by cleanup. Review the session record and logs after an ambiguous write or prolonged outage.

The reserved `demo-budget#<environment>` ledger row has no `call_sid`, so it does not enter `CallSidIndex`. Its TTL follows the rolling budget window rather than transcript retention. Conditional writes provide durable admission accounting across restarts without adding a provisioned database or new table. The configured admission limit is bounded to keep the ledger within DynamoDB's item-size limit.

### Transcript turns table

Partition key: `session_id`; sort key: numeric `turn_number`.

When transcript persistence is enabled, only FINAL caller and agent turns are stored. One per-call coordinator assigns deterministic order. Stable upstream source-event IDs are used for deduplication when available. The admin reader follows the pagination cursor through empty and nonempty pages, then orders retained turns numerically.

All three tables use configurable names. Session and transcript data default to a seven-day TTL. Each lookup uses a single time cutoff. The reader skips expired records and excludes the reserved admission ledger. For legacy sessions without an expiry field, the cutoff uses the start time plus the configured retention period. When a call ID matches several sessions, the latest retained start time wins.

## Security and privacy boundaries

### Public entrypoints

- `POST /voice` uses Twilio's official `RequestValidator` and the exact configured public HTTPS URL.
- Demo-mode `POST /select-persona` independently validates its exact callback URL before accepting DTMF.
- `/media` validates the lowercase `x-twilio-signature` against the exact WSS URL before WebSocket acceptance.
- The Twilio `start.accountSid` and fixed media format are checked before claiming a reservation.
- An unexpired opaque reservation and matching stored persona version are required before persistence or Nova starts.
- Signature validation is enabled by default and can only be disabled explicitly for isolated tests/development.

### Credentials

- Local runs use the AWS credential chain or a named profile. Deployed clients use the EC2 instance role or the Fargate task role.
- The signing credentials come from an ignored environment file locally, an encrypted Parameter Store value on EC2 or Secrets Manager on Fargate.
- The application does not accept raw AWS access keys as settings.
- Errors are normalized before logging; external exception text is not treated as safe output.

### Sensitive data

- Raw audio, complete prompts, transcript text, credentials, request headers, and phone numbers are excluded from default logs.
- The admission ledger stores HMACs of caller and call identifiers with each admission timestamp. It expires through DynamoDB TTL. The separate hourly attempt history stays in memory.
- Demo transcript-content persistence defaults off; session outcome, selected persona version, and aggregate turn counts remain observable.
- The sanitizer recursively redacts sensitive fields before local or CloudWatch output. Only four recognized top-level Nova token counters can retain bounded nonnegative integer values. See the [offline estimator](cost-estimates.md) for the field names.
- Twilio identifiers are hashed for log correlation.
- Metric dimensions are fixed and low-cardinality: `Environment`, `Component`, and optional `Outcome`.
- Administration and transcript retrieval are local CLI operations, not public routes.
- `STORE_PHONE_NUMBERS=true` is rejected at configuration validation.

## Observability model

Every local event is one JSON object with UTC timestamp, level, service, environment, event name, and bounded context. Per-frame successful media events are DEBUG-only. Local runs can enqueue a sanitized copy for direct CloudWatch delivery. ECS sets `CLOUDWATCH_LOGS_ENABLED=false` and collects stdout with `aws_logs`, avoiding duplicate ingestion while leaving `CLOUDWATCH_ENABLED=true` for custom metrics.

Namespace: `RealtimeVoiceAgent/VoiceAgent`.

Representative metrics:

- calls started, completed, failed, and disconnected
- call start to first audio and total duration
- Nova, Twilio, audio, persistence, and queue errors
- barge-ins
- continuation attempts, successes, and failures

Terminal call metrics are guarded for exactly-once publication. The bootstrap command manages the following resources.

- a seven-day CloudWatch log group retention policy
- one failed-call alarm
- one call-start-to-first-audio alarm
- a reliability dashboard with call outcomes, latency, error components, and continuation health

New alarms start with actions disabled. Set notification targets and tune thresholds using real traffic. Bootstrap checks metric identity, creates only missing alarms and verifies the result. Matching alarms keep their notifications, thresholds and evaluation settings. Coordinate initial setup so another operator cannot create alarms between inspection and creation.

## Liveness and readiness

`GET /health` has no external dependencies. It answers whether the process can serve requests.

`GET /ready` and `admin.py preflight` share one bounded, read-only service that checks:

- AWS identity is available and not the account root identity
- all configured tables exist and are active
- table key schemas match
- `CallSidIndex` exists, is active, and has the expected schema
- TTL is configured correctly
- the active persona exists and can produce a valid immutable snapshot
- in demo mode, every configured digit resolves to its persona and the environment’s admission ledger can be read

Readiness does not invoke Nova or mutate resources. A full ledger is a valid read. A busy worker can still pass a release check. The deadline covers client creation and the combined probes. Synchronous SDK reads already in progress may finish after cancellation, so the CLI can take longer to exit while Python waits for its worker threads.

## Public demo status

The Pages site reads `GET /demo-status` while visible. The endpoint is available only in demo mode. It checks live reservations and leases, reads the global ledger without charging it, then verifies readiness and the configured menu. The worker coalesces concurrent requests and caches results for up to 15 seconds. Successful menu admission and uncertain write results invalidate the cached budget check. Busy slots take precedence. An unverified state displays as unknown. The public status cannot predict an individual caller’s eligibility or reserve a conversation.

After a normal Twilio stop, the worker counts conversations with sustained inbound audio, both speakers’ final turns and outbound model audio. It keeps only the time to first model audio and the number of interruption clears sent for the most recent 100 qualifying conversations. The public summary shows their median latency and total clears after five conversations. These counters are independent of transcript retention and reset on worker restart. No identity, raw sample, persona, phone number or transcript is included in the response.

## Cleanup semantics

Cleanup may be triggered by a Twilio stop event, socket close, Nova failure, queue overflow, cancellation, or process shutdown. `CallSession.close()` serializes cleanup with a lock and tolerates repeated calls.

1. Preserve the first call outcome, stop accepting media and cancel the idle guard.
2. Cancel blocked startup work before closing its transport. For an established call, cancel the audio writer and keep its observer available.
3. End the reader when the SDK signals end-of-stream. During close, discard playback, accept remaining final turns from the current unsuppressed generation and account for usage across generations. Drain time is limited.
4. Signal the persistence worker through a reserved control slot. Drain accepted writes in order and construct the terminal update with the final counts and cleanup status. An eligible recovery attempt gets its own cleanup timeout.
5. Log the final outcome and complete cleanup. Repeated close requests do not start another drain.

The queue bound applies to data events. The worker needs room for both the creation and activation events at startup, so the minimum is two plus the internal control slot. The timeout applies to each bounded step, so the total shutdown time can exceed one timeout interval.

## Deployment model

### Public demo on EC2

The [EC2 deployment](../ops/ec2/README.md) runs one ARM64 container under systemd. CloudFront terminates HTTPS and WSS and forwards requests through a VPC origin. The instance allows port 8000 only from the CloudFront service security group. The app verifies Twilio signatures against the public URLs.

This deployment overrides the default concurrency limit of two and permits one reserved or active media session. It uses bounded local logs and DynamoDB session metadata. The worker reads its signing configuration at startup through the instance role. Restarting the worker interrupts any active conversation. The installer checks the installed image pin against the running container before replacing local files. A failed update attempts to restore the saved files and verify both readiness and the previous image ID. See the [recovery procedure](../ops/ec2/README.md#recover-from-an-installation-failure) if either step fails.

### Local development and optional Fargate deployment

For development, run Uvicorn behind a TLS tunnel. The optional CDK stack adds the following resources and settings.

- VPC and Application Load Balancer
- exactly one ARM64 ECS/Fargate task (0.25 vCPU, 512 MiB) using a non-root container user
- CloudFront public HTTPS/WSS endpoint
- Secrets Manager integration for Twilio credentials
- permissions for three separately bootstrapped DynamoDB tables with TTL and the call-SID index
- least-privilege task permissions for Nova, table access, and the fixed metric namespace; the execution role collects stdout logs
- Container Insights disabled; standard ECS service metrics remain available

Concurrency and the hourly attempt limit are process-local, so the public-demo stack fixes desired and maximum deployment capacity at one task and disables task autoscaling. A deployment may briefly stop serving while replacing that task; this is safer than silently multiplying concurrency limits. Horizontal scaling requires a shared atomic reservation/lease store first. The rolling admission budget already uses a shared durable ledger and does not reset on restart.

The CDK stack outputs public URLs and the name of the Twilio secret. Credential values stay in Secrets Manager. Infrastructure is optional; no runtime module depends on CDK. Twilio Usage Triggers, balance alerts, geographic permissions, and AWS Budgets remain external controls because application admission occurs after PSTN billing begins.

## Design decisions and tradeoffs

### One process, typed boundaries

A single process minimizes real-time coordination and failure surfaces. Typed protocols around model transport, persistence, telemetry, and readiness retain testability and allow adapter replacement without paying a network hop on every frame.

### DynamoDB instead of per-call files

DynamoDB matches the stable key access patterns, conditional terminal update, optimistic persona versions, TTL retention, and ordered transcript queries. Local files would make concurrency, cleanup races, and deployed access harder to reason about.

### Local administration instead of public admin routes

Persona mutation and transcript retrieval do not need public exposure for this service. Keeping them in a local CLI removes an authentication surface and makes the intended trust boundary explicit.

### Fail calls on media/persistence overload; degrade telemetry

Unbounded buffering makes real-time audio increasingly stale. Media and persistence overload therefore end the affected call with a clear outcome. Telemetry is diagnostic rather than part of the call contract, so telemetry overload drops bounded data and leaves the call running.

### Final transcripts only

Partial recognition/model output can be repeated or revised. Persisting FINAL events only, with source-event deduplication and a single numeric turn allocator, produces deterministic transcripts without update churn.

### Fixed metric dimensions

Call and stream identifiers belong in sanitized logs, not metric dimensions. Fixed dimensions bound CloudWatch time-series count and cost while retaining service-level health signals.

## Known constraints

- Python must remain on 3.12 until `audioop` is replaced.
- Nova model/voice/Region availability is controlled by AWS and must be checked before deployment.
- Temporary tunnel URLs require Twilio and environment reconfiguration because signature validation uses exact URLs.
- CloudWatch alarm thresholds are initial operational signals, not universal service-level objectives.
- The system minimizes sensitive data but is not a compliance certification or a substitute for a deployment-specific threat model.
- In-process hourly counters and leases reset on restart and require one worker. The daily per-caller and total limits survive restarts and fail closed when DynamoDB is unavailable.
- Application limits cannot prevent the initial Twilio inbound-call charge; provider-level spend controls are still required.
