"""ONNX parity (SPEC §9, §11): quantile boosters and engine baselines, max abs diff < 1e-4."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pytest

from aerosentinel.data.baseline_residuals import residuals
from aerosentinel.serve.export_onnx import weights_of
from aerosentinel.serve.lgbm_onnx import UnsupportedTreeError, boosters_to_onnx
from aerosentinel.serve.onnx_graphs import baseline_to_onnx
from serve_synth import K_FOLDS, fit_synthetic_baseline, train_boosters, training_features

TOL = 1e-4
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "serve"


def _run(model: bytes, feeds: dict[str, np.ndarray]) -> np.ndarray:
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    return np.asarray(sess.run(None, feeds)[0], np.float64)


def _thresholds(dump: dict) -> list[tuple[int, float]]:
    out = []

    def walk(n: dict) -> None:
        if "split_feature" in n:
            out.append((int(n["split_feature"]), float(n["threshold"])))
            walk(n["left_child"])
            walk(n["right_child"])

    for t in dump["tree_info"]:
        walk(t["tree_structure"])
    return out


def test_quantile_boosters_parity_including_threshold_ties() -> None:
    x, y = training_features(seed=3, n=400)
    boosters = train_boosters(x, y)
    model = boosters_to_onnx(
        [b.dump_model() for b in boosters], x.shape[1], output_shape=(K_FOLDS, 3)
    )
    # rows that sit exactly on (float32-rounded) split thresholds: the LEQ edge cases
    ties = np.repeat(x[:1], 64, axis=0)
    for i, (f, thr) in enumerate(_thresholds(boosters[0].dump_model())[:64]):
        ties[i, f] = np.float32(thr)
    xx = np.concatenate([x, ties]).astype(np.float32)
    got = _run(model.SerializeToString(), {"features": xx.astype(np.float64)})
    assert got.shape == (len(xx), K_FOLDS, 3)
    ref = np.stack([b.predict(xx) for b in boosters], axis=1).reshape(len(xx), K_FOLDS, 3)
    assert np.abs(got - ref).max() < TOL


def test_constant_tree_and_unsupported_objective() -> None:
    x = np.random.default_rng(0).normal(size=(50, 3))
    b = lgb.train(
        {"objective": "regression", "verbose": -1, "min_data_in_leaf": 1000},
        lgb.Dataset(x, np.ones(50)),
        num_boost_round=2,
    )
    got = _run(boosters_to_onnx([b.dump_model()], 3).SerializeToString(), {"features": x})
    assert np.abs(got[:, 0] - b.predict(x)).max() < TOL
    clf = lgb.train(
        {"objective": "binary", "verbose": -1},
        lgb.Dataset(x, (x[:, 0] > 0).astype(float)),
        num_boost_round=2,
    )
    with pytest.raises(UnsupportedTreeError):
        boosters_to_onnx([clf.dump_model()], 3)


def test_baseline_parity_with_torch() -> None:
    base, rows = fit_synthetic_baseline(4)
    bw = weights_of(base)
    ref = residuals(base, rows["w"], rows["x_s"])
    got = _run(
        baseline_to_onnx(bw).SerializeToString(),
        {"w": rows["w"].astype(np.float64), "x_s": rows["x_s"].astype(np.float64)},
    )
    assert np.abs(got - ref).max() < TOL
    assert np.abs(bw.forward(rows["w"], rows["x_s"]) - ref).max() < TOL


@pytest.mark.slow
@pytest.mark.skipif(not (MODEL_DIR / "manifest.json").is_file(), reason="no exported model")
def test_exported_model_parity_on_real_data() -> None:
    """All 15 real boosters and the 29 real baselines, on dev windows and test rows."""
    pytest.importorskip("hydra")
    from aerosentinel.data.ncmapss import UnitStore
    from aerosentinel.pipelines.conformal import _load_boosters, subset_cfg
    from aerosentinel.pipelines.ncmapss import build_index, features_from_index, store_root
    from aerosentinel.runs import run_dir
    from aerosentinel.serve.export_onnx import baseline_parity, compose_cfg, load_baseline
    from aerosentinel.utils import get_paths

    manifest = json.loads((MODEL_DIR / "manifest.json").read_text())
    cfg = compose_cfg(manifest["experiment"])
    rd = run_dir(get_paths(), manifest["experiment"], int(manifest["seed"]))
    boosters = [b for k in range(manifest["n_folds"]) for b in _load_boosters(rd, k)]
    sess = ort.InferenceSession(
        str(MODEL_DIR / "quantile_lgbm.onnx"), providers=["CPUExecutionProvider"]
    )
    for ds in cfg.data.subsets:
        st = UnitStore(store_root(), str(ds), "dev")
        sc = subset_cfg(cfg, str(ds))
        x = features_from_index(sc, st, build_index(sc, st, st.units[-1:])).x[::5][:300]
        got = np.asarray(sess.run(None, {"features": x.astype(np.float64)})[0], np.float64)
        ref = np.stack([b.predict(x) for b in boosters], axis=1).reshape(got.shape)
        assert np.abs(got - ref).max() < TOL, ds
        test = UnitStore(store_root(), str(ds), "test", allow_test=True)
        for u in test.units:
            assert baseline_parity(load_baseline(test, u), test, u) < TOL, (ds, u)
