"""The demo can be carried as one file, with the same public data and artwork."""

from base64 import b64encode
import json
import re
import shutil
import sys

import pytest

from scripts import export_showcase


def embedded_data(html):
    start = '<script type="application/json" id="offline-data">'
    assert html.count(start) == 1
    payload, script = html.split(start)[1].split("</script>", 1)
    assert script.strip().startswith("<script>")
    return json.loads(payload)


def test_output_is_self_contained_and_reproducible():
    public = export_showcase.PUBLIC
    html = export_showcase.build()
    assert html == export_showcase.build()
    assert embedded_data(html) == {
        name: json.loads((public / f"{name}.json").read_bytes()) for name in ("archive", "replay")
    }
    for name in ("mark.svg", "manrope.woff2", "harbour.png"):
        encoded = b64encode((public / name).read_bytes()).decode("ascii")
        assert encoded in html
    assert "SIL OPEN FONT LICENSE" in html
    assert (public / "replay.js").read_text(encoding="utf-8") in html
    assert not re.search(r'<script[^>]*\bsrc=|<link[^>]*rel="(?:preload|stylesheet)"', html)
    assert not re.search(r'<img[^>]*\bsrc="(?!data:)|url\((?!data:|#)', html)


def test_json_cannot_end_inline_script(tmp_path):
    public = shutil.copytree(export_showcase.PUBLIC, tmp_path / "demo")
    data = {"note": "</script><script>alert(1)</script>"}
    (public / "archive.json").write_text(json.dumps(data), encoding="utf-8")
    html = export_showcase.build(public)
    assert data["note"] not in html
    assert embedded_data(html)["archive"] == data


def test_cli_requires_force_to_replace_existing_file(tmp_path, monkeypatch):
    output = tmp_path / "demo.html"
    output.write_bytes(b"existing")
    args = [export_showcase.__file__, "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        export_showcase.main()
    assert error.value.code == 2
    assert output.read_bytes() == b"existing"
    monkeypatch.setattr(sys, "argv", args + ["--force"])
    export_showcase.main()
    assert output.read_text(encoding="utf-8") == export_showcase.build()
