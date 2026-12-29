# Estimate one call locally

The [estimator](../scripts/estimate_cost.py) uses four aggregate Nova token counts and rates you supply. It can add a separate inbound voice charge. It runs offline and has no built-in price list. The example below uses invented rates to verify arithmetic. For a real estimate, enter the rates for your model, region and phone plan.

## Example

From the repository root, run this in a POSIX shell.

```bash
python3 scripts/estimate_cost.py \
  --input-speech-per-million 1 --input-text-per-million 2 \
  --output-speech-per-million 3 --output-text-per-million 4 \
  --inbound-per-minute 0.02 --billed-seconds 90 <<'JSON'
{
  "nova_usage_status": "OBSERVED",
  "nova_usage_observed_streams": 1,
  "nova_usage_expected_streams": 1,
  "nova_input_speech_tokens": 1000,
  "nova_input_text_tokens": 2000,
  "nova_output_speech_tokens": 3000,
  "nova_output_text_tokens": 4000
}
JSON
```

Multiply each count by its USD rate per million tokens, add those products and divide by one million. This example gives $0.03 for the model. The example phone charge is 90 billed seconds divided by 60, multiplied by $0.02 per minute. That adds $0.03 and gives a combined estimate of $0.06.

## Using observed data

Pass a local JSON file as the first argument or pipe one JSON object into the command. Use aggregate fields from a terminal session record or a single `call_session_closed` log. The estimator also accepts the admin export’s nested `session` field. Prefer the seven aggregate fields shown above. Keep all caller data and exports out of Git.

- Supply the four Nova rates explicitly, including zero if a specific rate really is zero.
- Use provider-billed seconds, which may include menu time and plan-specific rounding. Omit both phone flags when those figures are unknown. Phone and combined estimates will be null.
- Incomplete counts, a nonpositive observed stream count, a stream mismatch or missing or partial coverage leave the model and combined estimates null. Invalid numeric inputs fail validation.
- The command uses decimal arithmetic and writes estimated amounts as decimal strings. It excludes infrastructure, number rental, taxes and other charges. Observed usage can miss a provider’s final billing adjustment. Verify the totals against provider records.

## Monitoring changes in V2.3

The logger keeps only the four recognized top-level token counts when they are nonnegative integers in range. Credentials, arbitrary token fields and nested counters stay redacted.

The CloudWatch bootstrap checks the identities of existing metric alarms before updating the dashboard. It creates missing alarms with actions disabled and leaves existing targets, enablement, thresholds and evaluation settings intact. It reads the alarms again to detect changes. Coordinate first-time bootstrap with other operators to avoid competing writes. The EC2 demo keeps CloudWatch publishing disabled by default.
