"""Phase 2 review follow-ups: window-index cache, batch ordering, cruise-scorable subset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aerosentinel.data import ncmapss as nc
from aerosentinel.data import ncmapss_windows as nw
from aerosentinel.data.masks import CruiseMaskParams
from aerosentinel.data.windows import FlightWindowIndex
from aerosentinel.metrics import point_metrics
from aerosentinel.pipelines import ncmapss as pipe
from ncmapss_store import SMALL_MASK, TEST, build_store, small_cfg

MASK = CruiseMaskParams(**SMALL_MASK)


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # cycle 8 (>= 6, so scored by residual runs too) is short: full-flight windows, no cruise run
    return build_store(tmp_path_factory.mktemp("proj"), short_cycles=(2, 8))


def _dev(root: Path) -> nc.UnitStore:
    return nc.UnitStore(root / "data" / "processed" / "ncmapss", "DS02", "dev")


def _index(store: nc.UnitStore, cache: Path | None = None) -> FlightWindowIndex:
    return nw.window_index(
        store, store.units, "full_flight", MASK, window=16, stride=4, downsample=2, cache_dir=cache
    )


def test_index_key_includes_version(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _dev(root)
    args = (store, store.units, "full_flight", MASK, 16, 4, 2, 1)
    key = nw.index_key(*args)
    monkeypatch.setattr(nw, "INDEX_VERSION", nw.INDEX_VERSION + 1)
    assert nw.index_key(*args) != key


def test_cached_index_round_trips(root: Path, tmp_path: Path) -> None:
    store = _dev(root)
    built = _index(store, tmp_path)
    (cached,) = tmp_path.glob("*.npz")
    loaded = _index(store, tmp_path)
    for a in ("unit", "cycle", "start"):
        np.testing.assert_array_equal(getattr(built, a), getattr(loaded, a))
    assert not list(tmp_path.glob("*.tmp"))
    assert cached.stat().st_size > 0


def test_failed_cache_write_leaves_no_file(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(nw.np, "savez", boom)
    with pytest.raises(OSError, match="disk full"):
        _index(_dev(root), tmp_path)
    assert list(tmp_path.iterdir()) == []  # neither a partial .npz nor a temp file


def test_iter_batches_keeps_index_order_for_unsorted_units(root: Path) -> None:
    store = _dev(root)
    idx = _index(store)
    a, b = np.flatnonzero(idx.unit == 5)[:3], np.flatnonzero(idx.unit == 2)[:2]
    order = np.r_[a, b]  # unit 5 before unit 2: np.unique order would swap them
    sub = FlightWindowIndex(
        idx.unit[order], idx.cycle[order], idx.start[order], idx.window, idx.stride, 2
    )
    (batch,) = list(nw.iter_batches(store, sub, ["W", "X_s"], batch_size=64))
    for i in range(len(sub)):
        ua = store.load(int(sub.unit[i]))
        rows = sub.rows(np.array([i]))[0]
        np.testing.assert_array_equal(batch.x[i], np.concatenate([ua.W[rows], ua.X_s[rows]], 1))
        assert batch.y[i] == ua.Y[sub.end[i]]


def test_iter_batches_rejects_non_contiguous_units(root: Path) -> None:
    store = _dev(root)
    idx = _index(store)
    order = np.r_[
        np.flatnonzero(idx.unit == 2)[:1],
        np.flatnonzero(idx.unit == 5)[:1],
        np.flatnonzero(idx.unit == 2)[1:2],
    ]
    sub = FlightWindowIndex(
        idx.unit[order], idx.cycle[order], idx.start[order], idx.window, idx.stride, 2
    )
    with pytest.raises(ValueError, match="not contiguous"):
        list(nw.iter_batches(store, sub, ["W"], batch_size=64))


@pytest.mark.parametrize("residuals", [True, False])
def test_cruise_block_covers_fewer_cycles_than_scored(
    root: Path, monkeypatch: pytest.MonkeyPatch, residuals: bool
) -> None:
    """Scored full-flight cycles without a cruise run (n < n_scored) are left out of the
    like-for-like block, and that block equals the metrics recomputed on the cruise cycles."""
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))
    stem = "ncmapss-ds02_lgbm_single-full-" + ("res" if residuals else "nores") + "-cap48-ds10"
    cfg = small_cfg(stem)
    for s in cfg.seeds:
        cfg.seed = int(s)
        pipe.train_ncmapss(cfg)
    doc = pipe.evaluate_ncmapss(cfg)
    n = doc["cruise_scorable_test_cycles"]["n"]
    n_scored = doc["excluded_test_cycles"]["total"]["n_scored"]
    assert 0 < n < n_scored
    test = nc.UnitStore(root / "data" / "processed" / "ncmapss", "DS02", "test", allow_test=True)
    cruise = pipe.cruise_scorable_cycles(cfg, test)
    assert not ((cruise["cycle"] == 8) & cruise["unit"].isin(TEST)).any()
    rd = root / "outputs" / "runs" / stem / "seed_0"
    cyc = pd.read_csv(rd / "test_per_cycle.csv")
    assert ((cyc["cycle"] == 8).sum()) == len(TEST)  # cycle 8 is scored in full flight
    sub = cyc.merge(cruise, on=["unit", "cycle"])
    block = doc["per_seed"][0]["test_per_cycle_cruise_cycles"]
    assert block["n_cycles"] == len(sub) == n
    assert block["capped"] == pytest.approx(point_metrics(sub["rul_true_capped"], sub["pred"]))
    assert json.loads(json.dumps(doc))["train_commit"]["dirty"] is not None
