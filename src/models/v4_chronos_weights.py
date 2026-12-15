"""Fetch only the pinned Chronos-2 config and safetensors, never repository code."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from src.config import PATHS

MODEL = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
FILES = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
DIRECTORY = PATHS.root / "data/interim/chronos-2" / REVISION


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(directory: Path = DIRECTORY, *, download: bool = False) -> Path:
    for filename, digest in FILES.items():
        path = directory / filename
        if not path.exists() and download:
            directory.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{filename}?download=true"
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                pending = Path(temp.name)
            try:
                with requests.get(url, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    with pending.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                if sha256(pending) != digest:
                    raise ValueError(f"Unexpected download checksum: {filename}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Missing or invalid {filename}: run python -m src.models.v4_chronos_weights")
    if {p.name for p in directory.iterdir()} != set(FILES):
        raise ValueError("Unexpected files in the dedicated Chronos-2 model directory")
    return directory


if __name__ == "__main__":
    print(weights(download=True))
