# Offline call evaluations

Run these checks after installing the development dependencies. The basic run covers 24 cases. A ten-repeat run covers 240 cases and writes a JSON file under the ignored build directory.

```bash
uv sync --all-groups --frozen
uv run --frozen python scripts/evaluate.py
uv run --frozen python scripts/evaluate.py --repeats 10 --output dist/evaluation.json
```

The runner reads [the example persona catalog](../config/personas.example.json). Each case starts a new application and signs local `/voice`, `/select-persona` and `/media` requests. It exercises the real FastAPI handlers, reservation and lease logic, audio conversion, Nova continuation wrapper, call state machine and terminal accounting. An in-memory store, an in-process socket and a scripted Nova transport replace the external services. Host application settings and credentials are ignored.

## Scenario matrix

Every scenario runs once per repetition for each of the four keypad choices. Inputs are synthetic 20 ms μ-law packets. Each turn contains six packets. Repetitions vary the frequency of the input tone. The provider double checks that silent input remains silent and that tone packets contain a signal after decoding and resampling. No saved caller audio, transcripts, AWS access or telephone calls are required.

| Scenario | Behavior being checked |
| --- | --- |
| Single exchange | Selected persona, greeting, voiced input, reply, playback marks and normal stop |
| Follow-up | Two exchanges with repeated transcript event IDs, with each turn counted once |
| Interruption | Outstanding greeting mark, one clear before replacement audio and a delayed acknowledgement |
| Silence | Silent input and greeting only, excluded from completed conversation metrics |
| Menu retry | One invalid digit followed by the intended persona and an exchange |
| Disconnect | Abrupt socket close after the reply, recorded as disconnected and excluded from completion metrics |

All cases check the selected prompt and version, input and output formats, one start and one terminal record, no transcript writes, provider close, completion count and capacity release. The integration suite runs one matrix automatically and blocks outbound socket connections.

## Reading the results

The runner prints summary timings and exits nonzero if any case fails. Set `--timeout` to change the per-case deadline from three seconds. JSON includes case labels, timing samples, fixed failure categories, counts, medians and nearest-rank p95 by persona and scenario. Each latency distribution includes successful cases with that measurement. An empty distribution has a count of zero and null timings. Timeouts and other failures remain in the totals.

| Field | Timing boundary | Samples per complete run |
| --- | --- | ---: |
| `greeting_ms` | Enqueue the stream start event to receipt and validation of the first audio frame | 24 |
| `reply_ms` | Enqueue the last packet of the first voiced turn to receipt and validation of the first reply frame | 20 |
| `clear_ms` | Script emits an interruption to receipt of the playback clear command | 4 |

Packets run as quickly as the local event loop allows. The timings measure local software overhead with an immediate scripted provider. They exclude carrier transit, real-time speech, model inference and production database latency. Compare repeated runs on the same machine under similar load. The cases test how the software handles responses. The script chooses when to interrupt or stay silent. These cases cannot measure voice detection accuracy or score the quality of a model’s answers.

## V2.3 portfolio snapshot

The [December 29, 2026 report](../site/evaluation.json) covers ten repetitions. All 240 cases passed, including 40 interruptions. Each persona passed 60 cases. The results below measure local processing time on one development machine.

| Measurement | Samples | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Greeting | 240 | 1.90 | 3.24 |
| First reply | 200 | 1.02 | 1.69 |
| Interruption to clear | 40 | 0.80 | 1.30 |

A new run will have different timings. To verify the checked-in snapshot, run `python scripts/check_site.py` and `uv run --frozen pytest tests/integration/test_evaluate.py`. The checks verify scenario coverage and recompute the summaries from the saved samples.

## Investigating failures

Start with the persona, scenario and repetition printed by the command. Inspect the named check and the corresponding test. A timeout may indicate a missing frame or a stalled shutdown. For call lifecycle and handoff changes, also run the focused provider tests.

```bash
uv run --frozen pytest tests/integration/test_evaluate.py tests/unit/test_call_session.py tests/unit/test_nova_continuation.py
```

The generated output contains no webhook signatures, phone numbers, stream IDs, transcript text, prompts or audio payloads.
