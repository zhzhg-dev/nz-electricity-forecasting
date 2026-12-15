"""A wholly separate, local-only candidate store. No writes to the V1 pointer."""
import argparse
import io
import json
import re
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from src.config import PATHS
from src.models.registry import SOURCE, digest, runtime

STORE = PATHS.interim / "shadow_registry"


def environment():
    paths = ["v4/" + s + ".py" for s in ("features", "model", "train", "release")]
    paths += ["models/registry.py", "models/demand_v2.py"]
    return dict(runtime={**runtime(), "catboost": version("catboost"), "scipy": version("scipy")},
                code={p: digest((PATHS.root / "src" / p).read_bytes().replace(b"\r\n", b"\n"))
                      for p in paths}, source_sha256=digest(SOURCE.read_bytes()))


def stage(bundle, training, directory=STORE):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "payload"
        path.mkdir()
        blob = path / "model.joblib"
        joblib.dump(bundle, blob, compress=3)
        info = dict(scope="shadow", model_sha256=digest(blob.read_bytes()),
                    training=training, **environment())
        raw = json.dumps(info, sort_keys=True, allow_nan=False).encode()
        key = digest(raw)
        (path / "manifest.json").write_bytes(raw)
        if not (directory / key).exists():
            path.rename(directory / key)
    return key


def verify(key, directory=STORE):
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid shadow version")
    raw = (directory / key / "manifest.json").read_bytes()
    blob = (directory / key / "model.joblib").read_bytes()
    manifest = json.loads(raw)
    if (digest(raw) != key or manifest.get("scope") != "shadow"
            or digest(blob) != manifest["model_sha256"]
            or any(manifest.get(k) != v for k, v in environment().items())):
        raise ValueError("Shadow checksum or environment mismatch")
    # Only operator-owned, trusted local storage. Hashes do not authenticate the writer.
    return key, joblib.load(io.BytesIO(blob))


def activate(key, directory=STORE):
    verify(key, directory)
    with TemporaryDirectory(dir=directory) as tmp:
        pointer = Path(tmp) / "active"
        pointer.write_text(key)
        pointer.replace(directory / "active")


_cached = lru_cache(maxsize=2)(verify)


def load_candidate(directory=STORE):
    return _cached((directory / "active").read_text().strip(), directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--activate", required=True, help="Verified local shadow ID")
    activate(parser.parse_args().activate)
