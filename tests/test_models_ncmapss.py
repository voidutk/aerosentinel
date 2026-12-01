"""Phase 3 nets on N-CMAPSS: sizes, allowed inputs only, multi-task targets, trainer, OOF."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from aerosentinel.data import ncmapss as nc
from aerosentinel.data import ncmapss_windows as nw
from aerosentinel.data.masks import CruiseMaskParams
from aerosentinel.models import net_trainer as nt
from aerosentinel.models.heads import NET_NAMES, RULNet, build_net, n_params
from aerosentinel.models.tcn import TCNEncoder
from aerosentinel.pipelines import ncmapss as pipe
from aerosentinel.runs import DirtyTreeError
from ncmapss_store import CONFIGS, DEV, SMALL_MASK, TEST, build_store, small_cfg
from synth_ncmapss import W_VAR, XS_VAR

ALLOWED = [*W_VAR, *XS_VAR, *(f"r_{s}" for s in XS_VAR)]
MASK = CruiseMaskParams(**SMALL_MASK)


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_store(tmp_path_factory.mktemp("proj"))


def _proc(root: Path) -> Path:
    return root / "data" / "processed" / "ncmapss"


def _src(store: nc.UnitStore, targets: tuple[str, ...] = ()) -> nw.WindowSource:
    idx = nw.window_index(
        store, store.units, "full_flight", MASK, window=16, stride=4, downsample=2, min_cycle=6
    )
    return nw.WindowSource(store, idx, ["W", "X_s", "residuals"], targets=targets)


@pytest.mark.parametrize("name", NET_NAMES)
def test_default_nets_are_small(name: str) -> None:
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose(
            "config", overrides=[f"experiment=ncmapss-ds02_{name}_multi-full-res-cap48-ds10"]
        )
    net = build_net(
        name, pipe.net_arch(cfg), np.zeros(32, np.float32), np.ones(32, np.float32), 64, True, 3
    )
    assert n_params(net) < 1_000_000
    out = net.outputs(torch.randn(4, 64, 32))
    assert out["rul"].shape == (4,) and out["hs_logit"].shape == (4,)
    assert out["theta"].shape == (4, 3)


def test_tcn_is_causal_with_its_receptive_field() -> None:
    enc = TCNEncoder(5, 64).eval()
    assert enc.receptive_field == 61
    x = torch.randn(2, 64, 5)
    y = x.clone()
    y[:, :3] += 10.0  # outside the last step's 61-sample receptive field
    with torch.no_grad():
        torch.testing.assert_close(enc(x), enc(y))
        y[:, -1] += 1.0
        assert not torch.allclose(enc(x), enc(y))


def test_theta_and_metadata_are_never_input_groups(root: Path) -> None:
    store = nc.UnitStore(_proc(root), "DS02", "dev")
    for bad in ("T", "A", "Y", "X_v", "theta", "hs"):
        with pytest.raises(ValueError, match="not an allowed input"):
            nw.channel_names(store, ["W", bad])
        with pytest.raises(ValueError, match="not an allowed input"):
            nw.WindowSource(store, _src(store).index, ["W", bad])


def test_gather_is_exactly_the_allowed_channels(root: Path) -> None:
    store = nc.UnitStore(_proc(root), "DS02", "dev")
    src = _src(store)
    assert src.channels == ALLOWED
    sel = np.array([5, 0, len(src) - 1, 17])  # any order, several units
    x = src.gather(sel)
    for i, j in enumerate(sel):
        ua = store.load(int(src.unit[j]), residuals=True)
        rows = src.index.rows(np.array([j]))[0]
        assert ua.residuals is not None
        want = np.concatenate([ua.W[rows], ua.X_s[rows], ua.residuals[rows]], axis=1)
        np.testing.assert_array_equal(x[i], want)


def test_multitask_targets_are_read_at_the_window_end(root: Path) -> None:
    store = nc.UnitStore(_proc(root), "DS02", "dev")
    src = _src(store, targets=("hs", "theta"))
    assert src.hs is not None and src.theta is not None
    end = src.index.end
    for j in (0, 33, len(src) - 1):
        u = int(src.unit[j])
        assert src.hs[j] == store.load(u).A[end[j], store.a_col("hs")]
        np.testing.assert_array_equal(src.theta[j], store.load_theta(u)[end[j]])
        assert src.y[j] == store.load(u).Y[end[j]]


def _poison(src_dir: Path, dst: Path) -> None:
    """Copy a store and overwrite every non-input array: Y, theta, and A except unit/cycle."""
    shutil.copytree(src_dir, dst)
    rng = np.random.default_rng(1)
    man = json.loads((dst / "manifest.json").read_text())
    keep = [man["var_names"]["A"].index(c) for c in ("unit", "cycle")]
    for ud in dst.glob("unit_*"):
        for name in ("Y", "T"):
            if (ud / f"{name}.npy").is_file():
                a = np.load(ud / f"{name}.npy")
                np.save(ud / f"{name}.npy", rng.normal(size=a.shape).astype(np.float32))
        a = np.load(ud / "A.npy")
        p = rng.integers(0, 5, size=a.shape).astype(np.float32)
        p[:, keep] = a[:, keep]
        np.save(ud / "A.npy", p)


def test_labels_and_metadata_cannot_reach_the_forward_pass(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Poisoning Y, hs, Fc and theta changes targets but not one input value or prediction."""
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))
    cfg = small_cfg("ncmapss-ds02_tcn_multi-full-res-cap48-ds10", "model.arch.hidden=8")
    clean = nc.UnitStore(_proc(root), "DS02", "dev")
    _poison(clean.dir, tmp_path / "DS02" / "dev")
    poisoned = nc.UnitStore(tmp_path, "DS02", "dev")
    seen: list[torch.Tensor] = []
    orig = RULNet.outputs

    def spy(self: RULNet, x: torch.Tensor) -> dict[str, torch.Tensor]:
        seen.append(x.detach().clone())
        return orig(self, x)

    monkeypatch.setattr(RULNet, "outputs", spy)
    data = pipe.run_data(cfg, clean, clean.units, targets=True)
    rd = tmp_path / "run"
    rd.mkdir()
    pipe.fit_fold(cfg, data, DEV[:4], DEV[4:5], 0, rd, "fold_0", {"sha": None}, 0)
    assert seen and all(x.shape[-1] == len(ALLOWED) for x in seen)
    seen.clear()
    a = pipe.predict_fold(cfg, data, rd, "fold_0")
    xa = torch.cat(seen)
    seen.clear()
    pdata = pipe.run_data(cfg, poisoned, poisoned.units, targets=True)
    assert not np.array_equal(pdata.y, data.y)  # the labels did change
    b = pipe.predict_fold(cfg, pdata, rd, "fold_0")
    torch.testing.assert_close(torch.cat(seen), xa, rtol=0, atol=0)
    np.testing.assert_array_equal(a["rul"], b["rul"])


def test_trainer_stops_early_and_uses_no_amp_on_cpu(root: Path) -> None:
    store = nc.UnitStore(_proc(root), "DS02", "dev")
    src = _src(store)
    tr, va = src.subset(np.isin(src.unit, DEV[:4])), src.subset(src.unit == DEV[4])
    mean, std = tr.channel_stats()
    net = build_net("tcn", {"hidden": 8}, mean, std, 16, False, 0)
    cfg = nt.NetTrainConfig(lr=0.0, batch_size=32, steps_per_epoch=2, max_epochs=20, patience=2)
    info = nt.fit_net(net, tr, va, 48.0, cfg, nt.MultiTask(), seed=0)
    assert info["device"] == "cpu" and info["amp"] is False
    assert info["epochs_run"] == 3 and info["best_epoch"] == 0  # lr 0: no improvement
    assert info["hit_max_epochs"] is False and len(info["history"]) == 3


def test_per_cycle_prediction_uses_only_that_cycle(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Truncating the trajectory after cycle c leaves the per-cycle predictions up to c
    unchanged: scoring every cycle equals scoring the last window(s) of truncated runs."""
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))
    cfg = small_cfg("ncmapss-ds02_tsmixer_single-full-res-cap48-ds10", "model.arch.ff=8")
    store = nc.UnitStore(_proc(root), "DS02", "dev")
    data = pipe.run_data(cfg, store, store.units, targets=False)
    rd = tmp_path / "run"
    rd.mkdir()
    pipe.fit_fold(cfg, data, DEV[:4], DEV[4:5], 0, rd, "fold_0", {"sha": None}, 0)
    full = pipe.predict_fold(cfg, data, rd, "fold_0")["rul"]
    c = 9
    keep = data.cycle <= c
    trunc = pipe.predict_fold(cfg, data, rd, "fold_0", keep)["rul"]
    np.testing.assert_allclose(trunc, full[keep], rtol=1e-6, atol=1e-6)


def test_net_rotation_end_to_end_oof_resume_and_eval(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))
    cfg = small_cfg("ncmapss-ds02_transformer_multi-full-res-cap48-ds10", "seeds=[0]")
    opened: list[str] = []
    orig_init = nc.UnitStore.__init__

    def spy(self: nc.UnitStore, r: Path, ds: str, split: str, **kw: Any) -> None:
        opened.append(split)
        orig_init(self, r, ds, split, **kw)

    monkeypatch.setattr(nc.UnitStore, "__init__", spy)
    cfg.seed = 0
    rd = pipe.train_ncmapss(cfg)
    assert "test" not in opened
    meta = json.loads((rd / "train_meta.json").read_text())
    assert sorted(u for f in meta["folds"] for u in f["calib_units"]) == DEV
    for f in meta["folds"]:
        assert not set(f["calib_units"]) & (set(f["train_units"]) | set(f["val_units"]))
        assert f["theta_targets"]  # multi-task: theta columns that vary on train units
    oof = np.load(rd / "oof_per_window.npz")
    assert not np.isnan(oof["pred"]).any() and not np.isnan(oof["hs_prob"]).any()
    for f in meta["folds"]:  # each window predicted by the fold where its unit is calib
        m = np.isin(oof["unit"], f["calib_units"])
        assert np.all(oof["fold"][m] == f["fold"])
    assert meta["input_names"] == ALLOWED

    def no_refit(*a: object, **k: object) -> None:
        raise AssertionError("a finished fold was retrained")

    monkeypatch.setattr(pipe, "fit_net", no_refit)
    rd2 = pipe.train_ncmapss(cfg)  # resume: every fold has a done record
    assert (
        json.loads((rd2 / "train_meta.json").read_text())["oof_per_cycle_capped"]
        == meta["oof_per_cycle_capped"]
    )
    doc = pipe.evaluate_ncmapss(cfg)
    assert opened[-1] == "test"
    assert set(doc["summary"]["test_per_unit_per_cycle_capped"]) == {str(u) for u in TEST}
    assert 0.0 <= doc["summary"]["share_fits_hit_max_epochs"] <= 1.0
    assert doc["train_budget"]["max_epochs"] == 3
    assert len(doc["per_seed"][0]["fit"]["hit_max_epochs"]) == 6


def test_stale_fold_record_is_not_reused(root: Path, tmp_path: Path) -> None:
    rd = tmp_path
    (rd / "fold_0.done.json").write_text(
        json.dumps({"config_hash": "x", "fold_format": pipe.FOLD_FORMAT})
    )
    assert pipe.fold_done(rd, "fold_0", "y") is None
    assert pipe.fold_done(rd, "fold_0", "x") is not None


def test_training_refuses_uncommitted_code(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))  # not a git checkout: no sha
    cfg = small_cfg("ncmapss-ds02_lgbm_single-full-res-cap48-ds10", "allow_dirty=false")
    cfg.seed = 0
    with pytest.raises(DirtyTreeError):
        pipe.train_ncmapss(cfg)


def test_train_commit_rejects_dirty_or_mixed_code() -> None:
    clean = {"sha": "a" * 40, "dirty": False}
    with pytest.raises(pipe.ProvenanceError):
        pipe.train_commit([{"git": {**clean, "dirty": True}, "folds": []}], allow_dirty=False)
    rec = pipe.train_commit([{"git": {**clean, "dirty": True}, "folds": []}], allow_dirty=True)
    assert rec["dirty"] is True
