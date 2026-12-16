"""The public case study must be reproducible from the historical reports alone."""

from datetime import datetime, timedelta
import json

from scripts import build_showcase


def test_public_snapshot_matches_archived_reports():
    data = json.loads(build_showcase.OUTPUT.read_bytes())
    archive = json.loads(build_showcase.ARCHIVE.read_bytes())
    assert (data, archive) == build_showcase.build_files()
    assert data["summary"]["n"] == 16008
    assert data["summary"]["exposure"]["delta"] == -22695.62
    assert data["thresholds"] == {
        "10": dict(caught=132, total=141, false=609, missed=32),
        "20": dict(caught=121, total=141, false=379, missed=62),
        "30": dict(caught=106, total=141, false=247, missed=112),
        "50": dict(caught=79, total=141, false=94, missed=199),
    }


def test_archive_preserves_both_clock_changes_and_partial_windows():
    days = json.loads(build_showcase.ARCHIVE.read_bytes())["days"]
    assert len(days) == 334
    assert list(days) == sorted(days)
    assert {date: len(rows) for date, rows in days.items() if len(rows) != 48} == {
        "2026-01-01": 36, "2026-04-05": 50, "2026-09-27": 46, "2026-11-01": 36,
    }
    assert [r[:2] for r in days["2026-04-05"][4:8]] == [
        [120, 13], [150, 13], [120, 12], [150, 12],
    ]
    assert [r[:2] for r in days["2026-09-27"][3:5]] == [[90, 12], [180, 13]]
    # Reconstruct elapsed instants solely from the exported local clock and offset.
    expected = datetime(2025, 12, 31, 17)  # 06:00 NZDT, 1 January
    for date, rows in days.items():
        midnight = datetime.fromisoformat(date)
        if date in ("2026-01-01", "2026-11-01"):
            assert rows[0][:2] == [360, 13]
        if date == "2026-11-01":
            expected += timedelta(hours=6)
        for minute, offset, *_ in rows:
            assert 0 <= minute < 1440 and offset in (12, 13)
            assert midnight + timedelta(minutes=minute, hours=-offset) == expected
            expected += timedelta(minutes=30)
    assert expected == datetime(2026, 11, 30, 11)  # midnight NZDT, 1 December


def test_archive_examples_and_thresholds_match_the_compact_snapshot():
    data = json.loads(build_showcase.OUTPUT.read_bytes())
    days = json.loads(build_showcase.ARCHIVE.read_bytes())["days"]
    for day in data["days"]:
        rows = days[day["date"]]
        for column, key in enumerate(("actual", "nhits", "seasonal", "risk"), start=2):
            assert [r[column] for r in rows] == day[key]
        assert [i for i, row in enumerate(rows) if row[6]] == day["starts"]
    all_rows = [row for rows in days.values() for row in rows]
    assert len(all_rows) == data["summary"]["n"]
    for level, counts in data["thresholds"].items():
        cutoff = int(level) / 100
        peak = data["summary"]["peakMW"]
        assert counts == {
            "total": sum(row[6] for row in all_rows),
            "caught": sum(row[6] and row[5] >= cutoff for row in all_rows),
            "false": sum(row[2] < peak and row[5] >= cutoff for row in all_rows),
            "missed": sum(row[2] >= peak and row[5] < cutoff for row in all_rows),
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
