"""Download and verify the exported serving model into ``models/serve`` (no training needed).

Usage::

    python3 scripts/fetch_models.py          # or: make fetch-models

Reads ``configs/serve_models.json`` (release URL and SHA-256 of the tarball), downloads the
asset, checks its SHA-256, extracts it safely, then checks every file against the model's
own ``manifest.json``. Standard library only, so it runs before ``uv sync``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "serve_models.json"
DEST = ROOT / "models" / "serve"


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_tree(root: Path) -> str:
    """Check every file listed in ``root/manifest.json``; returns the model id."""
    manifest = json.loads((root / "manifest.json").read_text())
    for rel, digest in manifest["files"].items():
        if sha256_file(root / rel) != digest:
            raise SystemExit(f"checksum mismatch: {rel}")
    return str(manifest["model_id"])


def main() -> int:
    """Fetch, verify, install."""
    cfg = json.loads(CONFIG.read_text())
    if (DEST / "manifest.json").is_file():
        try:
            if verify_tree(DEST) == cfg["model_id"]:
                print(f"models/serve already holds model {cfg['model_id']} (verified)")
                return 0
        except (SystemExit, KeyError, FileNotFoundError):
            pass
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / cfg["asset"]
        print(f"downloading {cfg['url']} ({cfg['size_bytes'] / 1e6:.0f} MB) ...", flush=True)
        with urllib.request.urlopen(cfg["url"]) as r, archive.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f, 1 << 20)
        got = sha256_file(archive)
        if got != cfg["sha256"]:
            print(f"SHA-256 mismatch: expected {cfg['sha256']}, got {got}", file=sys.stderr)
            return 1
        out = Path(tmp) / "x"
        with tarfile.open(archive) as tar:
            tar.extractall(out, filter="data")
        model_id = verify_tree(out / "serve")
        if model_id != cfg["model_id"]:
            print(f"model id {model_id} != {cfg['model_id']}", file=sys.stderr)
            return 1
        shutil.rmtree(DEST, ignore_errors=True)
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out / "serve"), DEST)
    print(f"installed model {cfg['model_id']} in {DEST.relative_to(ROOT)} (SHA-256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
