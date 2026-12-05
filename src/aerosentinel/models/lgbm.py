"""LightGBM on engineered window features (SPEC §5.1 item 1)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray

from aerosentinel.data.prepare import WindowData
from aerosentinel.features import STATS, feature_names, window_features

F32 = NDArray[np.float32]

__all__ = ["STATS", "LGBMModel", "feature_names", "train_booster", "window_features"]


def _features(data: WindowData) -> tuple[NDArray[np.float32], F32]:
    fx, fy = [], []
    for x, y, r in data.batches():
        fx.append(window_features(x, r))
        fy.append(y)
    return np.concatenate(fx), np.concatenate(fy)


def train_booster(
    xtr: NDArray[np.float32],
    ytr: NDArray[np.float32],
    xva: NDArray[np.float32],
    yva: NDArray[np.float32],
    names: list[str],
    params: dict[str, Any],
    seed: int,
    early_stopping_rounds: int,
    categorical: list[str] | None = None,
) -> lgb.Booster:
    """Train a LightGBM regressor with early stopping on the validation features.

    Parameters
    ----------
    xtr, ytr, xva, yva : numpy.ndarray
        Train / validation features and targets.
    names : list of str
        Feature names (checked by the leak tests).
    params : dict
        LightGBM params; ``n_estimators`` is the round cap.
    seed : int
        Model seed.
    early_stopping_rounds : int
        Patience on the validation L2.
    categorical : list of str or None
        Categorical feature names.

    Returns
    -------
    lightgbm.Booster
        Fitted booster (``best_iteration`` set).
    """
    p = {
        "objective": "regression",
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
        **params,
    }
    n_rounds = int(p.pop("n_estimators", 5000))
    dtr = lgb.Dataset(xtr, ytr, feature_name=names, categorical_feature=categorical or "auto")
    dva = lgb.Dataset(xva, yva, reference=dtr)
    return lgb.train(
        p,
        dtr,
        num_boost_round=n_rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )


class LGBMModel:
    """LightGBM regressor with early stopping on validation units."""

    name = "lgbm"

    def __init__(self, params: dict[str, Any], early_stopping_rounds: int = 200) -> None:
        self.params = dict(params)
        self.early_stopping_rounds = early_stopping_rounds
        self.booster: lgb.Booster | None = None
        self.channels: list[str] = []

    def fit(self, train: WindowData, val: WindowData, seed: int) -> dict[str, Any]:
        """Fit on train-split windows; early-stop on val-unit windows."""
        self.channels = list(train.channels)
        xtr, ytr = _features(train)
        xva, yva = _features(val)
        self.booster = train_booster(
            xtr,
            ytr,
            xva,
            yva,
            feature_names(self.channels),
            self.params,
            seed,
            self.early_stopping_rounds,
            categorical=["regime_id"],
        )
        return {"best_iteration": int(self.booster.best_iteration)}

    def _booster(self) -> lgb.Booster:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        return self.booster

    def predict(self, x: F32, regime_last: NDArray[np.int64]) -> F32:
        """Predict RUL for windows [B, T, C]."""
        b = self._booster()
        pred = b.predict(window_features(x, regime_last), num_iteration=b.best_iteration)
        return np.asarray(pred, dtype=np.float32)

    def input_names(self) -> list[str]:
        """Engineered feature names."""
        return feature_names(self.channels)

    def n_params(self) -> int:
        """Total number of leaves over the trees used at prediction."""
        dump = self._booster().dump_model(num_iteration=self._booster().best_iteration)
        return int(sum(t["num_leaves"] for t in dump["tree_info"]))

    def save(self, run_dir: Path) -> None:
        """Save the booster (text) and the channel list."""
        b = self._booster()
        b.save_model(str(run_dir / "lgbm.txt"), num_iteration=b.best_iteration)
        (run_dir / "channels.json").write_text(json.dumps(self.channels))

    def load(self, run_dir: Path) -> None:
        """Load a booster saved by :meth:`save`."""
        self.booster = lgb.Booster(model_file=str(run_dir / "lgbm.txt"))
        self.channels = json.loads((run_dir / "channels.json").read_text())
