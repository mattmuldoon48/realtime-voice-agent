"""Deployment assets must not reuse cache keys after their contents change."""

import json
import runpy
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

build_site = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "build_site.py"))[
    "build_site"
]


class _AssetLinks(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.links: dict[str, str] = {}
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a" and "download" in dict(attrs):
            self.links["report"] = str(dict(attrs)["href"])
        if tag == "script":
            self.links["script"] = str(dict(attrs)["src"])
        if tag == "link":
            attributes = dict(attrs)
            self.links[str(attributes["rel"])] = str(attributes["href"])


def test_changed_script_and_stylesheet_cannot_reuse_previous_cache_entries(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "public"
    source.mkdir()
    (source / "index.html").write_text(
        '<link rel="stylesheet" href="./styles.css"><link rel="icon" href="./favicon.svg">'
        '<a href="./evaluation.json" download>Report</a><script defer src="./demo.js"></script>',
        encoding="utf-8",
    )
    (source / "styles.css").write_text("body { background: black; }", encoding="utf-8")
    (source / "demo.js").write_text("1", encoding="utf-8")
    (source / "evaluation.json").write_text("{}", encoding="utf-8")
    (source / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
    build_site(source, output)
    first = _AssetLinks((output / "index.html").read_text(encoding="utf-8")).links
    old_cache = {first["stylesheet"]: (output / "styles.css").read_text(encoding="utf-8")}

    (source / "demo.js").write_text("2", encoding="utf-8")
    (source / "evaluation.json").write_text('{"new":true}', encoding="utf-8")
    (source / "styles.css").write_text("body { background: ivory; }", encoding="utf-8")
    build_site(source, output)
    second = _AssetLinks((output / "index.html").read_text(encoding="utf-8")).links

    assert second["stylesheet"] not in old_cache
    assert second["icon"] == first["icon"]
    assert second["script"] != first["script"]
    assert second["report"] != first["report"]
    assert json.loads((output / urlsplit(second["report"]).path).read_text()) == {"new": True}
    assert (output / urlsplit(second["script"]).path).read_text(encoding="utf-8") == "2"
    asset_path = output / urlsplit(second["stylesheet"]).path
    assert asset_path.read_text(encoding="utf-8") == "body { background: ivory; }"

    build_site(source, output)
    repeated = _AssetLinks((output / "index.html").read_text(encoding="utf-8")).links
    assert repeated == second


def test_portfolio_rejects_misleading_evidence() -> None:
    root = Path(__file__).resolve().parents[2]
    check = runpy.run_path(str(root / "scripts/check_site.py"))["check_evaluation"]
    html = (root / "site/index.html").read_text()
    report = json.loads((root / "site/evaluation.json").read_text())
    check(report, html)
    with pytest.raises(SystemExit, match="panel"):
        check(report, html.replace("240 / 240", "250 / 250"))
    samples = report["samples"]
    samples[0]["transcript"] = "should never appear"
    with pytest.raises(SystemExit, match="fields"):
        check(report, html)
    samples[0] = samples[1]
    with pytest.raises(SystemExit, match="duplicate"):
        check(report, html)


@pytest.mark.parametrize(
    ("path", "field", "value"),
    [
        (("overall",), "transcript", "private text"),
        (("by_scenario", "silence", "greeting_ms"), "caller", "private text"),
        (("by_persona", "history-guide", "reply_ms"), "p95", 999),
        (("overall",), "failed", 1),
    ],
)
def test_site_check_rejects_unverified_summary_data(
    path: tuple[str, ...], field: str, value: object
) -> None:
    root = Path(__file__).resolve().parents[2]
    check = runpy.run_path(str(root / "scripts/check_site.py"))["check_evaluation"]
    html = (root / "site/index.html").read_text()
    report = json.loads((root / "site/evaluation.json").read_text())
    section = report
    for key in path:
        section = section[key]
    section[field] = value
    with pytest.raises(SystemExit, match="summary"):
        check(report, html)


def test_site_check_rejects_duplicate_keys_in_public_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[2]
    main = runpy.run_path(str(root / "scripts/check_site.py"))["main"]
    monkeypatch.setitem(main.__globals__, "_SITE", tmp_path)
    for file in (root / "site").iterdir():
        if file.is_file():
            (tmp_path / file.name).write_bytes(file.read_bytes())
    path = tmp_path / "evaluation.json"
    path.write_text(path.read_text().replace('"passed":', '"passed":"private","passed":', 1))
    with pytest.raises(SystemExit, match="duplicate"):
        main()
