"""The public case study must be reproducible from the historical reports alone."""

import csv
from datetime import datetime, timedelta
import json
from math import isfinite

import pytest

from scripts import build_showcase, stage_showcase


def test_pages_cache_keys_follow_referenced_bytes_only(tmp_path):
    from hashlib import sha256
    from shutil import copytree

    src = copytree(stage_showcase.SOURCE, tmp_path / "src")
    (src / "private.sqlite3").write_bytes(b"do not publish")
    first, second = tmp_path / "first", tmp_path / "second"
    stage_showcase.stage(first, src)
    allowed = {"index.html", "replay.js", "style.css", "archive.json", "replay.json",
               "mark.svg", "manrope.woff2", "harbour.png", "Manrope-OFL.txt"}
    assert {p.name for p in first.iterdir()} == allowed
    for name, deps in stage_showcase.ASSETS.items():
        data = (first / name).read_bytes()
        for dep in deps:
            version = sha256((first / dep).read_bytes()).hexdigest()[:16]
            assert f"{dep}?v={version}".encode() in data
    with pytest.raises(FileExistsError):
        stage_showcase.stage(first, src)
    # A new archive must force a new script URL even when the JS did not change.
    with (src / "archive.json").open("ab") as out:
        out.write(b"\n")
    stage_showcase.stage(second, src)
    assert {name for name in allowed if (first / name).read_bytes() != (second / name).read_bytes()} == {
        "archive.json", "replay.js", "index.html"}
    assert b"?v=" not in (src / "replay.js").read_bytes()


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


def test_sensor_sensitivity_is_separate_from_the_warning_sample():
    rows = json.loads(build_showcase.OUTPUT.read_bytes())["nowcast"]
    assert [r["gap_hours"] for r in rows] == [4, 6, 9, 12, 15, 18]
    assert {r["n"] for r in rows} == {16020}
    expected = {"gap_hours", "n", "prior_mae_mw", "seasonal_mae_mw", "p50_mae_mw",
                "oracle_mae_mw", "noise50_mae_mw", "noise100_mae_mw", "bias100_mae_mw",
                "noise50_low_mw", "noise50_high_mw"}
    with (build_showcase.REPORTS / "nowcast_sensitivity.csv").open(newline="", encoding="utf-8") as f:
        for row, source in zip(rows, csv.DictReader(f), strict=True):
            assert set(row) == expected
            assert all(isfinite(v) and v == float(source[k]) for k, v in row.items())
            change = row["noise50_mae_mw"] - row["p50_mae_mw"]
            assert change == pytest.approx(float(source["noise50_delta_mw"]), abs=2e-6)
            assert row["noise50_low_mw"] <= change <= row["noise50_high_mw"]


@pytest.fixture
def sensitivity_file(tmp_path, monkeypatch):
    name = "nowcast_sensitivity.csv"
    with (build_showcase.REPORTS / name).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    monkeypatch.setattr(build_showcase, "REPORTS", tmp_path)

    def save(data):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    return rows, save


def test_unknown_fields_cannot_enter_the_public_export(sensitivity_file):
    rows, save = sensitivity_file
    save([dict(r, arbitrary_note="not for export") for r in rows])
    assert build_showcase.nowcast_scores() == json.loads(build_showcase.OUTPUT.read_bytes())["nowcast"]


@pytest.mark.parametrize("key,value", [
    ("n", "0"), ("n", "100"), ("gap_hours", "4"), ("seasonal_mae_mw", "200"),
    ("prior_mae_mw", "nan"), ("oracle_mae_mw", "-1"), ("noise50_low_mw", "inf"),
    ("bias100_mae_mw", "not numeric"), ("noise50_low_mw", "10"),
])
def test_invalid_sensitivity_rejected(sensitivity_file, key, value):
    rows, save = sensitivity_file
    rows[1][key] = value
    save(rows)
    with pytest.raises(ValueError):
        build_showcase.nowcast_scores()


def test_incomplete_sensitivity_rejected(sensitivity_file):
    rows, save = sensitivity_file
    save(rows[:-1])
    with pytest.raises(ValueError):
        build_showcase.nowcast_scores()
    for row in rows:
        del row["n"]
    save(rows)
    with pytest.raises(ValueError, match="columns"):
        build_showcase.nowcast_scores()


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
