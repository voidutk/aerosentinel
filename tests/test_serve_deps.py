"""The serving image and the Space install only what they need, pinned to uv.lock."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BANNED = {"torch", "lightgbm", "captum", "scikit-learn", "h5py", "mlflow", "hydra-core"}


def _pins(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, version = line.split("==")
            out[name.strip().lower()] = version.strip()
    return out


@pytest.mark.parametrize("req", ["serve.txt", "space.txt"])
def test_requirements_match_lock_and_exclude_training_stack(req: str) -> None:
    """Pins equal the lock's resolution for this interpreter (the images use Python 3.11).

    uv.lock can hold several versions of a package split by Python version (numpy has one
    for >= 3.12), so the pin must be a locked version *and* the one installed here.
    """
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked: dict[str, set[str]] = {}
    for p in lock["package"]:
        locked.setdefault(p["name"].lower(), set()).add(p["version"])
    pins = _pins(ROOT / "requirements" / req)
    assert pins, req
    assert sys.version_info[:2] == (3, 11), "pins are checked on the image's Python (3.11)"
    for name, version in pins.items():
        assert version in locked.get(name, set()), f"{req}: {name}=={version} not in uv.lock"
        assert importlib.metadata.version(name) == version, (
            f"{req}: {name}=={version}, but {importlib.metadata.version(name)} is locked for 3.11"
        )
    assert not BANNED & set(pins), f"{req} pulls the training stack: {BANNED & set(pins)}"


def test_serve_modules_import_without_torch_or_lightgbm() -> None:
    code = (
        "import sys\n"
        "for m in ('torch', 'lightgbm', 'sklearn', 'pandas', 'hydra', 'omegaconf', 'h5py'):\n"
        "    sys.modules[m] = None\n"
        "import aerosentinel.serve.api, aerosentinel.serve.engine\n"
        "import aerosentinel.serve.baseline_fit, aerosentinel.serve.schemas\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


def test_dashboard_does_not_import_the_package() -> None:
    for path in (ROOT / "app").glob("*.py"):
        src = path.read_text()
        assert "import aerosentinel" not in src and "from aerosentinel" not in src, path
