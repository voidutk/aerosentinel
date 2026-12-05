"""Stage the Hugging Face Space (Docker SDK) into ``build/hf-space/`` for upload.

Usage::

    python3 scripts/stage_space.py      # or: make space
    hf upload <user>/aerosentinel build/hf-space . --repo-type space

The Space holds only the dashboard, its theme, the demo bundle and pinned requirements
(``requirements/space.txt``). Standard library only.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "hf-space"
APP_FILES = ("dashboard.py", "fleet_data.py", "fleet_ui.py", "fleet.css")
MAX_BUNDLE = 10 * 1024 * 1024


def main() -> int:
    """Copy the Space files; refuse a bundle over 10 MB."""
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "app").mkdir(parents=True)
    for name in ("README.md", "Dockerfile"):
        shutil.copy2(ROOT / "deploy" / "hf-space" / name, OUT / name)
    shutil.copy2(ROOT / "requirements" / "space.txt", OUT / "requirements.txt")
    shutil.copytree(ROOT / ".streamlit", OUT / ".streamlit")
    for name in APP_FILES:
        shutil.copy2(ROOT / "app" / name, OUT / "app" / name)
    shutil.copytree(ROOT / "app" / "demo_data", OUT / "app" / "demo_data")
    size = sum(p.stat().st_size for p in (OUT / "app" / "demo_data").rglob("*") if p.is_file())
    if size > MAX_BUNDLE:
        raise SystemExit(f"demo bundle is {size / 1e6:.1f} MB > 10 MB: host it as an HF dataset")
    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    print(f"staged {len(files)} files ({size / 1e6:.2f} MB bundle) in {OUT.relative_to(ROOT)}:")
    for f in files:
        print("  " + f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
