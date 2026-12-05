"""Inference core of the served model: windows -> per-cycle conformal RUL interval.

Pipeline for one cycle (flight) of one engine, mirroring Phase 4 exactly:

1. residual channels ``(X_s - f_u(W)) / sigma_u`` from the engine's baseline (ONNX);
2. LightGBM window features of ``[W, X_s, residuals]`` (:mod:`aerosentinel.features`);
3. every fold model's three quantiles (one ONNX graph, ``[N, folds, 3]``), sorted per window
   as in :func:`aerosentinel.pipelines.conformal.predict_quantiles`;
4. per-cycle quantiles = median over the cycle's windows, per fold model;
5. CV+ bounds (:func:`aerosentinel.uncertainty.conformal.cv_plus_bounds`) with the saved
   unit-level calibration scores; the median is the mean of the fold models' medians;
6. decision: ``remove`` iff the lower bound <= lead time L (the Phase 5 conformal policy).

Imports numpy, onnxruntime and the pure-numpy helpers only: no torch, no lightgbm.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from aerosentinel.features import window_features
from aerosentinel.serve.onnx_graphs import BaselineWeights, baseline_to_onnx
from aerosentinel.serve.schemas import CHANNELS, W_NAMES, WINDOW, XS_NAMES
from aerosentinel.uncertainty.conformal import alpha_split, cv_plus_bounds

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
Decision = Literal["continue", "remove"]
Status = Literal["ok", "plan", "pull_now"]

MANIFEST = "manifest.json"
QUANTILE_MODEL = "quantile_lgbm.onnx"
CALIBRATION = "calibration.json"
BASELINE_DIR = "baselines"
#: Status chip: "plan" when the lower bound is within this many cycles above the trigger.
#: Display only; the policy itself is the binary remove/continue rule.
PLAN_HORIZON = 10


class UnknownEngineError(KeyError):
    """``engine_id`` is not one of the bundled demo engines."""


class InputRangeError(ValueError):
    """An input channel is outside the range the model was trained on (with margin)."""


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file (streamed)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _session(model: bytes | str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])


@dataclass(frozen=True)
class Calibration:
    """Unit-level CQR calibration scores of the served draw (cycle level, out of fold)."""

    s_lo: F64
    s_hi: F64
    fold: NDArray[np.int64]
    unit: NDArray[np.int64]
    min_units_asymmetric: int

    @property
    def n_cal(self) -> int:
        """Number of calibration units (one score per unit)."""
        return int(len(np.unique(self.unit)))


@dataclass(frozen=True)
class CycleResult:
    """Per-cycle outcome of :meth:`ServingModel.predict_cycle`."""

    median: float
    lower: float
    upper: float
    alpha: float
    alpha_lo: float
    alpha_hi: float
    decision: Decision
    status: Status
    attributions: list[tuple[str, float, float]]  # (sensor, delta_cycles, share), sorted
    n_windows: int


def status_of(lower: float, lead: int, horizon: int = PLAN_HORIZON) -> tuple[Decision, Status]:
    """``(decision, status)`` from the lower bound: pull now / plan / ok."""
    if lower <= lead:
        return "remove", "pull_now"
    if lower <= lead + horizon:
        return "continue", "plan"
    return "continue", "ok"


class ServingModel:
    """The exported model directory, loaded into ONNX Runtime sessions.

    Parameters
    ----------
    model_dir : pathlib.Path
        Output of :mod:`aerosentinel.serve.export_onnx` (``manifest.json``, the quantile
        model, calibration scores, demo-engine baselines).
    verify : bool, default True
        Check every file's SHA-256 against the manifest.
    """

    def __init__(self, model_dir: Path, *, verify: bool = True) -> None:
        self.dir = Path(model_dir)
        self.manifest: dict[str, Any] = json.loads((self.dir / MANIFEST).read_text())
        if verify:
            for rel, digest in self.manifest["files"].items():
                if sha256_file(self.dir / rel) != digest:
                    raise ValueError(f"{rel}: checksum does not match the manifest")
        m = self.manifest
        if tuple(m["channels"]) != CHANNELS or int(m["window"]) != WINDOW:
            raise ValueError("manifest channels/window differ from the API schema")
        self.model_id: str = str(m["model_id"])
        self.lead: int = int(m["lead_time"])
        self.n_folds: int = int(m["n_folds"])
        self.feature_names: list[str] = list(m["feature_names"])
        self.lo_bound = np.asarray(m["input_ranges"]["lo"], np.float64)
        self.hi_bound = np.asarray(m["input_ranges"]["hi"], np.float64)
        cal = json.loads((self.dir / CALIBRATION).read_text())
        self.cal = Calibration(
            np.asarray(cal["s_lo"], np.float64),
            np.asarray(cal["s_hi"], np.float64),
            np.asarray(cal["fold"], np.int64),
            np.asarray(cal["unit"], np.int64),
            int(cal["min_units_asymmetric"]),
        )
        self.quantiles = _session(str(self.dir / QUANTILE_MODEL))
        self.demo_engines: dict[str, str] = dict(m["demo_engines"])
        self._baselines: OrderedDict[str, ort.InferenceSession] = OrderedDict()

    # --- baselines -----------------------------------------------------------------------

    def _cached(self, key: str, make: Any) -> ort.InferenceSession:
        sess = self._baselines.get(key)
        if sess is None:
            sess = make()
            self._baselines[key] = sess
            while len(self._baselines) > 256:
                self._baselines.popitem(last=False)
        else:
            self._baselines.move_to_end(key)
        return sess

    def engine_baseline(self, engine_id: str) -> ort.InferenceSession:
        """Session of a bundled demo engine's exported baseline (404 if unknown)."""
        rel = self.demo_engines.get(engine_id)
        if rel is None:
            raise UnknownEngineError(engine_id)
        return self._cached(f"engine:{engine_id}", lambda: _session(str(self.dir / rel)))

    def artifact_baseline(self, bw: BaselineWeights) -> ort.InferenceSession:
        """Session of a client-supplied baseline (graph built from its weights, cached)."""
        model = baseline_to_onnx(bw).SerializeToString()
        key = "artifact:" + hashlib.sha256(model).hexdigest()
        return self._cached(key, lambda: _session(model))

    # --- inference -----------------------------------------------------------------------

    def check_ranges(self, windows: F32) -> None:
        """Raise :class:`InputRangeError` if a channel leaves the manifest's input range."""
        lo = windows.min(axis=(0, 1)).astype(np.float64)
        hi = windows.max(axis=(0, 1)).astype(np.float64)
        bad = np.flatnonzero((lo < self.lo_bound) | (hi > self.hi_bound))
        if bad.size:
            parts = [
                f"{CHANNELS[i]} in [{lo[i]:.4g}, {hi[i]:.4g}] outside "
                f"[{self.lo_bound[i]:.4g}, {self.hi_bound[i]:.4g}]"
                for i in bad
            ]
            raise InputRangeError("; ".join(parts))

    @staticmethod
    def residuals(baseline: ort.InferenceSession, windows: F32) -> F32:
        """Residual channels ``[B, T, 14]`` of raw windows ``[B, T, 18]``."""
        b, t, _ = windows.shape
        flat = windows.reshape(b * t, -1).astype(np.float64)
        nw = len(W_NAMES)
        out = baseline.run(None, {"w": flat[:, :nw], "x_s": flat[:, nw:]})[0]
        return np.asarray(out, np.float32).reshape(b, t, len(XS_NAMES))

    def fold_quantiles(self, full: F32) -> F64:
        """Sorted quantiles ``[N, folds, 3]`` of full windows ``[N, T, 32]``."""
        feats = window_features(full).astype(np.float64)
        q = np.asarray(self.quantiles.run(None, {"features": feats})[0], np.float64)
        return np.sort(q, axis=2)

    def interval(self, fq: F64, alpha: float) -> tuple[float, float, float, float, float]:
        """Per-cycle ``(median, lower, upper, alpha_lo, alpha_hi)`` of window quantiles."""
        per_cycle = np.median(fq, axis=0)  # [folds, 3]: median over the cycle's windows
        a_lo, a_hi = alpha_split(self.cal.n_cal, alpha, self.cal.min_units_asymmetric)
        lo, hi = cv_plus_bounds(
            per_cycle[:, 0:1],
            per_cycle[:, 2:3],
            self.cal.s_lo,
            self.cal.s_hi,
            self.cal.fold,
            a_lo,
            a_hi,
        )
        med = float(per_cycle[:, 1].mean())
        return med, float(lo[0]), float(hi[0]), a_lo, a_hi

    def predict_cycle(
        self,
        windows: NDArray[np.floating],
        baseline: ort.InferenceSession,
        alpha: float = 0.10,
        *,
        attribute: bool = True,
        check_ranges: bool = True,
    ) -> CycleResult:
        """RUL interval, decision and residual-sensor attributions of one cycle.

        Parameters
        ----------
        windows : numpy.ndarray
            Raw windows ``[B, 64, 18]`` (W then X_s) of one flight of one engine.
        baseline : onnxruntime.InferenceSession
            The engine's baseline (:meth:`engine_baseline` / :meth:`artifact_baseline`).
        alpha : float
            Total miscoverage; split per the SPEC §6 rule.
        attribute : bool
            Compute occlusion attributions (14 extra feature rows per window).
        check_ranges : bool
            Validate inputs against the manifest's ranges.
        """
        x = np.asarray(windows, np.float32)
        if x.ndim != 3 or x.shape[1:] != (WINDOW, len(CHANNELS)):
            raise ValueError(f"windows must be [B, {WINDOW}, {len(CHANNELS)}], got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("windows must be finite")
        if check_ranges:
            self.check_ranges(x)
        res = self.residuals(baseline, x)
        full = np.concatenate([x, res], axis=2)
        b = len(full)
        n_s = len(XS_NAMES)
        if attribute:
            occl = np.repeat(full[None], n_s + 1, axis=0)  # [1 + 14, B, T, 32]
            for s in range(n_s):
                occl[s + 1, :, :, len(CHANNELS) + s] = 0.0  # residual s at its healthy value
            fq_all = self.fold_quantiles(occl.reshape((n_s + 1) * b, WINDOW, -1))
            fq_all = fq_all.reshape(n_s + 1, b, self.n_folds, 3)
            fq = fq_all[0]
        else:
            fq = self.fold_quantiles(full)
        med, lo, hi, a_lo, a_hi = self.interval(fq, alpha)
        attrs: list[tuple[str, float, float]] = []
        if attribute:
            meds = np.median(fq_all[:, :, :, 1], axis=1).mean(axis=1)  # [1 + 14]
            delta = meds[1:] - meds[0]
            total = float(np.abs(delta).sum())
            order = np.argsort(-np.abs(delta), kind="stable")
            attrs = [
                (XS_NAMES[i], float(delta[i]), float(abs(delta[i]) / total) if total else 0.0)
                for i in order
            ]
        decision, status = status_of(lo, self.lead)
        return CycleResult(med, lo, hi, alpha, a_lo, a_hi, decision, status, attrs, b)
