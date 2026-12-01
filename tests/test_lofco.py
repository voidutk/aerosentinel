"""Leave-one-flight-class-out (SPEC §5.5): held-out classes never train, no test units read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aerosentinel.data import ncmapss as nc
from aerosentinel.pipelines import lofco
from ncmapss_store import DEV, build_store, small_cfg


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_store(tmp_path_factory.mktemp("proj"), subset="DS03")


def test_splits_hold_out_each_class_entirely() -> None:
    classes = {2: 1, 5: 2, 10: 3, 16: 1, 18: 2, 20: 3}
    splits = lofco.lofco_splits(classes, n_val_rotations=3, seed=0)
    assert [s["class"] for s in splits] == [1, 2, 3]
    for s in splits:
        held = set(s["held_out_units"])
        assert held == {u for u, c in classes.items() if c == s["class"]}
        vals = [r["val_units"][0] for r in s["rotations"]]
        assert len(set(vals)) == len(vals) == 3  # a different early-stopping unit each time
        for r in s["rotations"]:
            seen = set(r["train_units"]) | set(r["val_units"])
            assert not seen & held
            assert seen == set(classes) - held


def test_lofco_end_to_end(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(root))
    cfg = small_cfg("ncmapss-ds02_lgbm_single-full-res-cap48-ds10")
    cfg.name = "ncmapss-ds03_lgbm_lofco-single-full-res-cap36-ds10"
    cfg.data.subset, cfg.data.dataset, cfg.data.cap = "DS03", "ncmapss-ds03", 36
    cfg.protocol = "lofco"
    cfg.lofco = {"n_val_rotations": 2}
    opened: list[str] = []
    orig_init = nc.UnitStore.__init__

    def spy(self: nc.UnitStore, r: Path, ds: str, split: str, **kw: Any) -> None:
        opened.append(split)
        orig_init(self, r, ds, split, **kw)

    monkeypatch.setattr(nc.UnitStore, "__init__", spy)
    for s in cfg.seeds:
        cfg.seed = int(s)
        rd = lofco.train_lofco(cfg)
    meta = json.loads((rd / "train_meta.json").read_text())
    for f in meta["folds"]:
        if f["protocol"] == "lofco":
            held = {u for u, c in meta["flight_classes"].items() if c == f["class"]}
            assert not {str(u) for u in f["train_units"] + f["val_units"]} & held
    assert len([f for f in meta["folds"] if f["protocol"] == "indist"]) == len(DEV)
    doc = lofco.evaluate_lofco(cfg)
    assert "test" not in opened
    pc = doc["summary"]["per_class"]
    assert set(pc) == {"1", "2", "3"}
    for k, v in pc.items():
        gap = v["lofco_rmse"]["mean"] - v["indist_rmse"]["mean"]
        assert v["gap_rmse"]["mean"] == pytest.approx(gap)
        assert v["n_lofco_train_units"] == len(DEV) - 2 - 1  # other classes minus 1 val unit
        assert v["n_indist_train_units"] == len(DEV) - 2
        assert k in {str(c) for c in meta["flight_classes"].values()}
