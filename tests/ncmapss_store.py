"""Build a small converted N-CMAPSS store (dev + test, cruise runs, residuals, dev theta)."""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from aerosentinel.data import ncmapss as nc
from aerosentinel.data.baseline_residuals import BaselineConfig
from aerosentinel.data.masks import CruiseMaskParams
from aerosentinel.data.ncmapss_derive import compute_cruise_runs, compute_residuals
from synth_ncmapss import write_synthetic_ncmapss

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEV, TEST = [2, 5, 10, 16, 18, 20], [11, 14]
SMALL_MASK = {"min_len": 128, "std_max": 50.0, "med_win": 31, "stab_win": 61}
#: Tiny but real windows: T = 16 (the Transformer's patch length), downsample 2.
SMALL_DATA = ["data.window=16", "data.stride=4", "data.downsample_factor=2"]
TINY_TRAIN = [
    "model.train.batch_size=64",
    "model.train.steps_per_epoch=3",
    "model.train.max_epochs=3",
    "model.train.patience=2",
    "model.train.eval_batch_size=512",
]


def build_store(root: Path, subset: str = "DS02", short_cycles: tuple[int, ...] = (2,)) -> Path:
    """Write, convert and derive a synthetic subset under ``root/data/processed/ncmapss``."""
    h5 = write_synthetic_ncmapss(
        root / "raw" / f"N-CMAPSS_{subset}-0.h5", DEV, TEST, rows=600, short_cycles=short_cycles
    )
    proc = root / "data" / "processed" / "ncmapss"
    for split in ("dev", "test"):
        nc.convert_split(h5, split, proc / subset / split)
        if split == "dev":
            nc.convert_theta(h5, proc / subset / "dev")
        store = nc.UnitStore(proc, subset, split, allow_test=True)
        compute_cruise_runs(store, CruiseMaskParams(**SMALL_MASK))
        compute_residuals(store, BaselineConfig(steps=100, hidden=8))
    return root


def small_cfg(stem: str, *extra: str) -> DictConfig:
    """An experiment config shrunk to the synthetic store (seeds 0, 1; dirty tree allowed)."""
    overrides = [
        f"experiment={stem}",
        *SMALL_DATA,
        *(f"data.mask.{k}={v}" for k, v in SMALL_MASK.items()),
        "seeds=[0,1]",
        "+allow_dirty=true",
        *extra,
    ]
    if "_lgbm_" in stem:
        overrides += ["model.early_stopping_rounds=5", "model.params.n_estimators=30"]
    else:
        overrides += TINY_TRAIN
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose("config", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    return cfg
