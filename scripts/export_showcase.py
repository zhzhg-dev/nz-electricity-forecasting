"""Build a single HTML file for offline demos from the public case study only."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re


PUBLIC = Path(__file__).resolve().parents[1] / "showcase"


def build(public=PUBLIC):
    """Inline the known public resources; never walk the repo or read the trial ledger."""
    def read(name):
        return (public / name).read_text(encoding="utf-8")

    def uri(name, mime):
        return f"data:{mime};base64," + b64encode((public / name).read_bytes()).decode("ascii")

    html = read("index.html")
    css = read("style.css")
    js = read("replay.js")
    if "</script" in js.lower() or "</style" in css.lower():
        raise ValueError("Unsafe end tag in inline script or stylesheet")

    # The harbour is used in several responsive rules. Store the image only once.
    image = uri("harbour.png", "image/png")
    font = uri("manrope.woff2", "font/woff2")
    css = css.replace("url(harbour.png)", "var(--offline-harbour)")
    css = css.replace("url(manrope.woff2)", f"url({font})")
    css = f":root{{--offline-harbour:url({image})}}\n{css}"

    html = re.sub(r'<link\b[^>]*\brel="preload"[^>]*>', "", html)
    html, styles = re.subn(r'<link\b[^>]*\bhref="style\.css"[^>]*>',
                           lambda _: f"<style>{css}</style>", html)
    html, scripts = re.subn(r'<script\b[^>]*\bsrc="replay\.js"[^>]*></script>', "", html)
    if styles != 1 or scripts != 1 or html.count("</body>") != 1:
        raise ValueError("Expected one stylesheet, replay script and body in showcase/index.html")

    icon = uri("mark.svg", "image/svg+xml")
    html = html.replace('"mark.svg"', f'"{icon}"')
    data = {}
    for key in ("replay", "archive"):
        name = key + ".json"
        data[key] = json.loads(read(name))
        if f'href="{name}"' in html:
            download = uri(name, "application/json")
            html = html.replace(f'href="{name}"', f'download="{name}" href="{download}"')

    # JSON script elements use HTML raw text parsing: a literal </script> ends one.
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    license_text = escape(read("Manrope-OFL.txt"), quote=False)
    tail = (
        f'<template id="manrope-license">{license_text}</template>\n'
        f'<script type="application/json" id="offline-data">{payload}</script>\n'
        f"<script>\n{js}\n</script>\n</body>"
    )
    return html.replace("</body>", tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination .html file")
    parser.add_argument("--force", action="store_true", help="Replace an existing export")
    args = parser.parse_args()
    output = args.output
    if output.suffix.lower() != ".html" or output.resolve().is_relative_to(PUBLIC):
        parser.error("Choose an .html file outside the public showcase directory")
    try:
        html = build()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w" if args.force else "x", encoding="utf-8", newline="\n") as handle:
            handle.write(html)
    except FileExistsError:
        parser.error(f"{output} exists; pass --force to replace it")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Exported {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
