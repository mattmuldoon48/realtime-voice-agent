"""Estimate observed Nova usage and optional inbound charges offline from one JSON record."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from decimal import Decimal, localcontext
from pathlib import Path

_MODES = ("input_speech", "input_text", "output_speech", "output_text")
_COUNTERS = tuple(f"nova_{mode}_tokens" for mode in _MODES)
_OBSERVED = "nova_usage_observed_streams"
_EXPECTED = "nova_usage_expected_streams"
_STATUS = "nova_usage_status"


def _rate(value: str) -> Decimal:
    if not re.fullmatch(r"[0-9]{1,12}(?:[.][0-9]{1,12})?", value):
        raise argparse.ArgumentTypeError("use a nonnegative USD decimal with up to 12 places")
    return Decimal(value)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return row


def _read_usage(source: str) -> dict[str, object]:
    raw = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    row = json.loads(raw, object_pairs_hook=_unique_fields)
    if isinstance(row, dict) and "session" in row:
        row = row["session"]  # Admin export. Ignore transcript content and identifiers.
    if not isinstance(row, dict) or row.get(_STATUS, "MISSING") not in (
        "MISSING",
        "PARTIAL",
        "OBSERVED",
    ):
        raise ValueError("Invalid session")
    for key in (*_COUNTERS, _OBSERVED, _EXPECTED):
        value = row.get(key, 0)
        if type(value) is not int or not 0 <= value <= 2**63 - 1:
            raise ValueError("Invalid aggregate count")
    return row


def _amount(value: Decimal | None) -> str | None:
    if value is None:
        return None
    # Retain sub-cent token costs and bound repeating fractions of billed minutes.
    return format(value.quantize(Decimal("1e-18")).normalize(), "f")


def run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usage", nargs="?", default="-", help="JSON file or - for stdin")
    for mode in _MODES:
        parser.add_argument(
            f"--{mode.replace('_', '-')}-per-million",
            dest=mode,
            required=True,
            type=_rate,
            metavar="USD",
            help="USD per million tokens",
        )
    parser.add_argument("--inbound-per-minute", type=_rate, metavar="USD")
    parser.add_argument("--billed-seconds", help="provider-billed whole seconds")
    args = parser.parse_args(argv)
    if (args.inbound_per_minute is None) != (args.billed_seconds is None):
        parser.error("supply --inbound-per-minute and --billed-seconds together")
    if args.billed_seconds is not None and not re.fullmatch(r"[0-9]{1,12}", args.billed_seconds):
        parser.error("use nonnegative whole billed seconds")

    try:
        row = _read_usage(args.usage)
    except (OSError, ValueError, RecursionError):
        print("Invalid usage JSON, file or aggregate fields.", file=sys.stderr)
        return 2

    missing = [key for key in (*_COUNTERS, _STATUS, _OBSERVED, _EXPECTED) if key not in row]
    coverage = row.get(_STATUS, "MISSING")
    if coverage == "OBSERVED" and (
        missing or not row[_OBSERVED] or row[_OBSERVED] != row[_EXPECTED]
    ):
        coverage = "PARTIAL"

    with localcontext() as context:
        context.prec = 64
        nova = inbound = combined = None
        if coverage == "OBSERVED":
            nova = sum(
                getattr(args, mode) * row[key] for mode, key in zip(_MODES, _COUNTERS, strict=True)
            ) / Decimal(1_000_000)
        if args.billed_seconds is not None:
            inbound = args.inbound_per_minute * Decimal(args.billed_seconds) / 60
        if nova is not None and inbound is not None:
            combined = nova + inbound
        result = {
            "basis": "Estimate from supplied rates. Verify against provider bills.",
            "coverage": coverage,
            "missing_fields": missing,
            "nova_estimate_usd": _amount(nova),
            "inbound_estimate_usd": _amount(inbound),
            "combined_estimate_usd": _amount(combined),
        }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
