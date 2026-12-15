"""The public case study must be reproducible from the historical reports alone."""

import json

from scripts import build_showcase


def test_public_snapshot_matches_archived_reports():
    data = json.loads(build_showcase.OUTPUT.read_bytes())
    assert data == build_showcase.build()
    assert data["summary"]["n"] == 16008
    assert data["summary"]["exposure"]["delta"] == -22695.62
    assert data["thresholds"] == {
        "10": dict(caught=132, total=141, false=609, missed=32),
        "20": dict(caught=121, total=141, false=379, missed=62),
        "30": dict(caught=106, total=141, false=247, missed=112),
        "50": dict(caught=79, total=141, false=94, missed=199),
    }


def test_example_clocks_and_decision_boundary():
    days = json.loads(build_showcase.OUTPUT.read_bytes())["days"]
    assert [(day["date"], day["starts"]) for day in days] == [
        ("2026-06-03", [36]), ("2026-07-01", [14, 34]), ("2026-08-06", [12, 33]),
    ]
    for day in days:
        assert all(len(day[k]) == 48 for k in ("actual", "nhits", "seasonal", "dry", "weather", "risk"))
        for i in day["starts"]:
            assert day["actual"][i - 1] < 1836 <= day["actual"][i]
    assert days[0]["actual"][36] == 1836
    assert .10 < days[0]["risk"][36] < .20


def test_landing_page_metrics_and_links():
    import re

    public = build_showcase.OUTPUT.parent
    html = (public / "index.html").read_text(encoding="utf-8")
    payload = json.loads(build_showcase.OUTPUT.read_bytes())
    summary = payload["summary"]
    mae, values = summary["mae"], summary["exposure"]
    high = payload["thresholds"]["20"]
    numbers = [
        f'{1 - mae["nhits"] / mae["seasonal"]:.1%}',
        f'{high["caught"] / high["total"]:.1%}',
        f'{1 - values["weather"] / values["dry"]:.2%}',
        f'{payload["days"][0]["risk"][36]:.1%}',
        f'NZ${-values["delta"]:,.0f}', f'{summary["n"]:,}',
    ]
    assert all(metric in html for metric in numbers)
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    for url in re.findall(r'(?:href|src)="([^"]+)"', html):
        if url.startswith("#"):
            assert url[1:] in ids
        elif "/blob/main/docs/" in url:
            assert (build_showcase.ROOT / url.split("/blob/main/")[1]).is_file()
        elif not url.startswith("https://"):
            assert (public / url).is_file()
