"""Stage only the public Pages files, with cache keys tied to their contents."""
from hashlib import sha256
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "showcase"
# Leaves first: a data change also invalidates the script that requests it.
ASSETS = {
    "archive.json": (), "replay.json": (), "mark.svg": (), "harbour.png": (),
    "manrope.woff2": (), "Manrope-OFL.txt": (),
    "style.css": ("harbour.png", "manrope.woff2"),
    "replay.js": ("replay.json", "archive.json"),
    "index.html": ("style.css", "replay.js", "replay.json", "mark.svg", "harbour.png", "manrope.woff2"),
}


def stage(destination, source=SOURCE):
    """Never merge with a prior build: unrelated files must not be uploaded."""
    destination.mkdir()
    urls = {}
    for name, dependencies in ASSETS.items():
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {name}")
        data = path.read_bytes()
        for dep in dependencies:
            # Include the terminator: "replay.js" is a prefix of "replay.json".
            end = {"index.html": b'"', "style.css": b")", "replay.js": b"'"}[name]
            ref = dep.encode("ascii") + end
            if ref not in data:
                raise ValueError(f"Check reference to {dep} in {name}")
            data = data.replace(ref, urls[dep] + end)
        (destination / name).write_bytes(data)
        urls[name] = f"{name}?v={sha256(data).hexdigest()[:16]}".encode("ascii")


if __name__ == "__main__":
    stage(Path("public"))
