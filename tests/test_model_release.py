"""Release packaging and `make fetch-models`: deterministic tarball, verified install."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _model_dir(d: Path, payload: bytes = b"onnx-bytes") -> None:
    (d / "baselines").mkdir(parents=True)
    (d / "quantile_lgbm.onnx").write_bytes(payload)
    (d / "baselines" / "DS01-07.onnx").write_bytes(b"b")
    files = {
        p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*")) if p.is_file()
    }  # fmt: skip
    (d / "manifest.json").write_text(json.dumps({"model_id": "abc", "files": files}))


def test_pack_is_deterministic(tmp_path: Path) -> None:
    pkg = _script("package_models")
    _model_dir(tmp_path / "m")
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    pkg.pack(tmp_path / "m", a)
    pkg.pack(tmp_path / "m", b)
    assert a.read_bytes() == b.read_bytes()


def test_fetch_verifies_and_installs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg, fetch = _script("package_models"), _script("fetch_models")
    _model_dir(tmp_path / "m")
    tar = tmp_path / "rel.tar.gz"
    pkg.pack(tmp_path / "m", tar)
    cfg = {
        "asset": tar.name,
        "url": tar.as_uri(),
        "sha256": hashlib.sha256(tar.read_bytes()).hexdigest(),
        "size_bytes": tar.stat().st_size,
        "model_id": "abc",
    }
    conf = tmp_path / "serve_models.json"
    conf.write_text(json.dumps(cfg))
    dest = tmp_path / "models" / "serve"
    monkeypatch.setattr(fetch, "CONFIG", conf)
    monkeypatch.setattr(fetch, "DEST", dest)
    monkeypatch.setattr(fetch, "ROOT", tmp_path)
    assert fetch.main() == 0
    assert (dest / "quantile_lgbm.onnx").read_bytes() == b"onnx-bytes"
    assert fetch.main() == 0  # already installed and verified: no download
    conf.write_text(json.dumps(cfg | {"sha256": "0" * 64, "model_id": "zzz"}))
    assert fetch.main() == 1  # wrong digest: refused


def test_release_config_points_at_the_exported_model() -> None:
    conf = ROOT / "configs" / "serve_models.json"
    if not conf.is_file():
        pytest.skip("no release recorded yet")
    cfg = json.loads(conf.read_text())
    assert cfg["url"].endswith(cfg["asset"]) and len(cfg["sha256"]) == 64
    manifest = ROOT / "models" / "serve" / "manifest.json"
    if manifest.is_file():
        assert json.loads(manifest.read_text())["model_id"] == cfg["model_id"]
