"""Pack ``models/serve`` into a reproducible release tarball and record its SHA-256.

Usage::

    uv run python -m aerosentinel.serve.export_onnx     # writes models/serve
    python3 scripts/package_models.py --version models-2026.12  # dist/ + configs/serve_models.json

Then upload ``dist/<asset>`` to the GitHub release ``<version>`` (README, "Serving and demo").
The tarball is deterministic (sorted members, zero mtimes and owners), so re-packing the
same files gives the same hash. Standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "voidutk/aerosentinel"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack(src: Path, dest: Path) -> None:
    """Deterministic ``.tar.gz`` of ``src`` with members under ``serve/``."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in sorted(src.rglob("*")):
            if not p.is_file():
                continue
            info = tarfile.TarInfo(f"serve/{p.relative_to(src).as_posix()}")
            info.size = p.stat().st_size
            info.mode = 0o644
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with p.open("rb") as f:
                tar.addfile(info, f)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue())


def main() -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--version", required=True, help="model release tag, e.g. models-2026.12 (not a vX.Y tag)"
    )
    ap.add_argument("--src", type=Path, default=ROOT / "models" / "serve")
    args = ap.parse_args()
    manifest = json.loads((args.src / "manifest.json").read_text())
    asset = f"aerosentinel-serve-{args.version}.tar.gz"
    dest = ROOT / "dist" / asset
    pack(args.src, dest)
    digest = _sha256(dest)
    record = {
        "version": args.version,
        "asset": asset,
        "url": f"https://github.com/{REPO}/releases/download/{args.version}/{asset}",
        "sha256": digest,
        "size_bytes": dest.stat().st_size,
        "model_id": manifest["model_id"],
        "experiment": manifest["experiment"],
    }
    (ROOT / "configs" / "serve_models.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{digest}  {asset}  ({dest.stat().st_size / 1e6:.1f} MB) -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
