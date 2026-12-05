"""Offline helpers that replay stored N-CMAPSS engines through the serving engine.

Used by ``scripts/benchmark_serving.py``, ``scripts/build_demo_bundle.py`` and the slow
reproduction test. Not imported by the API (they need the processed data and the Hydra
configs).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig

from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.pipelines.conformal import subset_cfg
from aerosentinel.pipelines.ncmapss import build_index, store_root
from aerosentinel.serve.export_onnx import EXPERIMENT, compose_cfg, engine_id

F32 = NDArray[np.float32]


@dataclass(frozen=True)
class EngineRef:
    """One stored engine: subset, split and unit."""

    dataset: str
    unit: int
    split: str = "test"

    @property
    def engine_id(self) -> str:
        """Demo engine id (``DS02-11``)."""
        return engine_id(self.dataset, self.unit)

    @property
    def unit_key(self) -> int:
        """Global key of the Phase 4 results (``100 * dataset + unit``)."""
        return 100 * int(self.dataset[2:]) + int(self.unit)


def experiment_cfg(experiment: str = EXPERIMENT) -> DictConfig:
    """Composed config of the served experiment."""
    return compose_cfg(experiment)


def open_store(ref: EngineRef) -> UnitStore:
    """The engine's store (test stores are opened for the demo engines only)."""
    return UnitStore(store_root(), ref.dataset, ref.split, allow_test=ref.split == "test")


def pooled_test_engines(cfg: DictConfig) -> list[EngineRef]:
    """Every official test engine of the pooled experiment's subsets."""
    out = []
    for ds in cfg.data.subsets:
        st = UnitStore(store_root(), str(ds), "test", allow_test=True)
        out += [EngineRef(str(ds), u) for u in st.units]
    return out


def cycle_windows(cfg: DictConfig, ref: EngineRef) -> Iterator[tuple[int, F32]]:
    """Raw ``[B, 64, 18]`` W+X_s windows of each scored cycle of one engine, in cycle order.

    The same window index (setting, T, stride, downsample, first cycle 6) as training and
    Phase 4 evaluation, so the windows are exactly the ones the reported intervals used.
    """
    st = open_store(ref)
    sc = subset_cfg(cfg, ref.dataset)
    idx = build_index(sc, st, [ref.unit])
    ua = st.load(ref.unit)
    w, xs = np.asarray(ua.W), np.asarray(ua.X_s)
    for c in np.unique(idx.cycle):
        sel = np.flatnonzero(idx.cycle == c)
        rows = idx.rows(sel)
        yield int(c), np.concatenate([w[rows], xs[rows]], axis=2).astype(np.float32)


def flight_profile(ref: EngineRef, cycle: int, n_points: int = 120) -> F32:
    """Altitude (ft) and Mach of one flight, resampled to ``n_points`` ``[n, 2]``."""
    st = open_store(ref)
    ua = st.load(ref.unit)
    cyc = np.asarray(ua.A[:, st.a_col("cycle")])
    rows = np.flatnonzero(cyc == cycle)
    pick = rows[np.linspace(0, len(rows) - 1, n_points).round().astype(np.int64)]
    w = np.asarray(ua.W)[pick]
    return np.stack([w[:, 0], w[:, 1]], axis=1).astype(np.float32)
