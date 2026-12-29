"""Validate the dependency-free portfolio landing page before deployment."""

from __future__ import annotations

import json
import math
import re
from html import unescape
from html.parser import HTMLParser
from itertools import product
from pathlib import Path
from statistics import median

_ROOT = Path(__file__).resolve().parents[1]
_SITE = _ROOT / "site"
_REQUIRED_IDS = {
    "main-content",
    "top",
    "personas",
    "how-it-works",
    "architecture",
    "engineering",
    "stack",
    "preview",
    "performance",
    "completed",
    "first-audio",
    "clears",
    "sample-note",
    "refresh-note",
    "offline-checks",
}
_REQUIRED_TEXT = (
    "Real-Time AI Voice Agent",
    "Call Live Demo",
    "(267) 573-8471",
    "Care Coordinator",
    "Financial Services Assistant",
    "Travel Concierge",
    "History Guide",
    "portfolio demonstration only",
    "Do not provide real medical, financial, authentication, account",
)
_SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ASIA[0-9A-Z]{16}"),
    re.compile(r"AC[0-9a-fA-F]{32}"),
    re.compile(r"(?i)(?:auth|secret|access)[_-]?token\s*[=:]\s*['\"][^'\"]+"),
)


class _PageAudit(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.duplicate_ids: set[str] = set()
        self.links: list[dict[str, str]] = []
        self.heading_ones = 0
        self.scripts: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        element_id = attributes.get("id")
        if element_id:
            if element_id in self.ids:
                self.duplicate_ids.add(element_id)
            self.ids.add(element_id)
        if tag == "a":
            self.links.append(attributes)
        elif tag == "h1":
            self.heading_ones += 1
        elif tag == "script":
            self.scripts.append(attributes)


def _fail(message: str) -> None:
    raise SystemExit(f"site check failed: {message}")


def _unique_fields(fields: list[tuple[str, object]]) -> dict[str, object]:
    # Pages publishes the source JSON verbatim. A normal parse hides earlier duplicate values.
    result = dict(fields)
    if len(result) != len(fields):
        _fail("duplicate field in offline report")
    return result


def _check_summary(summary: dict, samples: list[dict]) -> None:
    # The standalone Pages workflow runs without any evaluator dependencies.
    # Recompute each public field so extra data cannot hide inside timing distributions.
    expected = {"scenarios": len(samples), "passed": len(samples), "failed": 0, "timeouts": 0}
    for key in ("greeting_ms", "reply_ms", "clear_ms"):
        values = sorted(row[key] for row in samples if row[key] is not None)
        expected[key] = {
            "n": len(values),
            "median": round(median(values), 4) if values else None,
            "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
        }
    if summary != expected:
        _fail("offline summary does not match the samples")


def check_evaluation(report: dict, html: str) -> None:
    """The static page describes one specific offline run. Reject partial or mixed data."""
    catalog = json.loads((_ROOT / "config/personas.example.json").read_text(encoding="utf-8"))
    personas = {p["persona_id"] for p in catalog["personas"]}
    scenarios = {"single", "follow_up", "interrupt", "silence", "menu_retry", "disconnect"}
    expected = set(product(personas, scenarios, range(1, 11)))
    header = {
        "schema_version": 1,
        "version": "2.3.0",
        "mode": "in_process_scripted",
        "repeats": 10,
        "deadline_seconds": 3.0,
    }
    if set(report) != set(header) | {"samples", "overall", "by_persona", "by_scenario"} or any(
        type(report[k]) is not type(v) or report[k] != v for k, v in header.items()
    ):
        _fail("unexpected offline report format")
    for row in report["samples"]:
        if set(row) != {
            "persona",
            "scenario",
            "repetition",
            "failure",
            "greeting_ms",
            "reply_ms",
            "clear_ms",
        }:
            _fail("unexpected offline sample fields")
        key = (row["persona"], row["scenario"], row["repetition"])
        if type(row["repetition"]) is not int or key not in expected or row["failure"] is not None:
            _fail("unexpected, duplicate or failed offline sample")
        expected.remove(key)
        for metric, required in (
            ("greeting_ms", True),
            ("reply_ms", key[1] != "silence"),
            ("clear_ms", key[1] == "interrupt"),
        ):
            value = row[metric]
            if required:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    _fail(f"invalid {metric} timing")
            elif value is not None:
                _fail(f"unexpected {metric} timing")
    if expected or len(personas) != 4:
        _fail("incomplete offline matrix")
    samples = report["samples"]
    _check_summary(report["overall"], samples)
    for key, labels in (("persona", personas), ("scenario", scenarios)):
        summaries = report[f"by_{key}"]
        if set(summaries) != labels:
            _fail(f"unexpected offline summary labels for {key}")
        for label in labels:
            _check_summary(summaries[label], [row for row in samples if row[key] == label])
    panel = html.partition('id="offline-checks"')[2].partition("</section>")[0]
    if (
        report["overall"]["passed"] != 240
        or "240 / 240" not in panel
        or panel.count(">40/40<") != 6
        or "V2.3" not in panel
        or 'href="./evaluation.json" download' not in panel
    ):
        _fail("offline panel does not match the report")


def main() -> None:
    index_path = _SITE / "index.html"
    css_path = _SITE / "styles.css"
    required_files = (
        index_path,
        css_path,
        _SITE / "favicon.svg",
        _SITE / "demo.js",
        _SITE / "evaluation.json",
    )
    for required_file in required_files:
        if not required_file.is_file():
            _fail(f"missing {required_file.relative_to(_ROOT)}")

    html = index_path.read_text(encoding="utf-8")
    report = (_SITE / "evaluation.json").read_text(encoding="utf-8")
    check_evaluation(json.loads(report, object_pairs_hook=_unique_fields), html)
    css = css_path.read_text(encoding="utf-8")
    parser = _PageAudit()
    parser.feed(html)
    parser.close()

    if parser.duplicate_ids:
        _fail(f"duplicate element IDs: {sorted(parser.duplicate_ids)}")
    missing_ids = _REQUIRED_IDS - parser.ids
    if missing_ids:
        _fail(f"missing sections: {sorted(missing_ids)}")
    if parser.heading_ones != 1:
        _fail(f"expected one h1, found {parser.heading_ones}")
    if parser.scripts != [{"src": "./demo.js", "defer": ""}]:
        _fail("expected only the deferred local demo script")
    routes = [link["data-persona"] for link in parser.links if "data-persona" in link]
    if routes != ["care", "finance", "travel", "history"]:
        _fail("expected four persona preview links in keypad order")
    for route in routes:
        if not {f"persona-{route}", f"detail-{route}"}.issubset(parser.ids):
            _fail(f"missing selector or detail for {route}")

    internal_targets = {
        link["href"].removeprefix("#")
        for link in parser.links
        if link.get("href", "").startswith("#")
    }
    missing_targets = internal_targets - parser.ids
    if missing_targets:
        _fail(f"links target missing IDs: {sorted(missing_targets)}")

    telephone_links = [link for link in parser.links if link.get("href") == "tel:+12675738471"]
    if len(telephone_links) < 3:
        _fail("the public demo telephone link is not prominent enough")

    for link in parser.links:
        if link.get("target") == "_blank" and "noreferrer" not in link.get("rel", "").split():
            _fail(f"external link lacks noreferrer: {link.get('href', '')}")

    normalized_text = " ".join(unescape(html).replace("\u2011", "-").split())
    for required_text in _REQUIRED_TEXT:
        if required_text.casefold() not in normalized_text.casefold():
            _fail(f"missing required copy: {required_text}")

    public_files = "\n".join(path.read_text(encoding="utf-8") for path in required_files)
    for pattern in _SECRET_PATTERNS:
        if pattern.search(public_files):
            _fail(f"possible credential matched {pattern.pattern}")

    if css.count("{") != css.count("}"):
        _fail("unbalanced CSS blocks")
    if "@import" in css or re.search(r"url\(\s*['\"]?https?://", css):
        _fail("landing page must not depend on remote CSS assets")
    if re.search(r"\banimation\s*:", css) and (
        "prefers-reduced-motion: reduce" not in css or "animation: none" not in css
    ):
        _fail("CSS motion must provide a reduced-motion override")
    js_size = (_SITE / "demo.js").stat().st_size
    if len(html.encode()) > 40_000 or len(css.encode()) > 42_000 or js_size > 6_000:
        _fail("static page exceeds the size budget")

    print(
        "site check passed: "
        f"{len(parser.ids)} IDs, {len(parser.links)} links, "
        f"{len(html.encode()) + len(css.encode())} HTML/CSS bytes, {js_size} JS bytes"
    )


if __name__ == "__main__":
    main()
