"""Pydantic request/response schemas of the serving API (SPEC §9).

Shapes are checked here: a window is ``[64, 18]`` raw samples at the training resolution
(one sample per 10 s of flight: the N-CMAPSS 1 Hz data downsampled by 10), with the channels
in :data:`CHANNELS` order. Values must be finite; physical ranges are checked against the
model manifest in :mod:`aerosentinel.serve.engine` because they come from the training data.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aerosentinel.serve.onnx_graphs import BaselineWeights

#: Flight descriptors W, then the 14 measured sensors X_s (N-CMAPSS names and order).
W_NAMES: tuple[str, ...] = ("alt", "Mach", "TRA", "T2")
XS_NAMES: tuple[str, ...] = (
    "T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf",
)  # fmt: skip
CHANNELS: tuple[str, ...] = W_NAMES + XS_NAMES
#: Window length (samples) and downsample factor of the served model.
WINDOW = 64
MAX_WINDOWS = 512
MAX_BASELINE_ROWS = 20_000
BASELINE_FORMAT = "aerosentinel-baseline/1"
ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)

Finite = Annotated[float, Field(allow_inf_nan=False)]
Row18 = Annotated[list[Finite], Field(min_length=len(CHANNELS), max_length=len(CHANNELS))]
Window = Annotated[list[Row18], Field(min_length=WINDOW, max_length=WINDOW)]


class LinearLayer(BaseModel):
    """One ``nn.Linear`` layer: ``weight [out, in]`` and ``bias [out]``."""

    model_config = ConfigDict(extra="forbid")

    weight: list[list[Finite]] = Field(min_length=1, max_length=256)
    bias: list[Finite] = Field(min_length=1, max_length=256)


class BaselineArtifact(BaseModel):
    """A fitted per-engine healthy baseline, returned by ``POST /baseline``.

    The client keeps it and sends it back with every ``POST /predict`` for that engine, so
    the service stays stateless.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal["aerosentinel-baseline/1"] = "aerosentinel-baseline/1"
    source: Literal["training-fit", "numpy-fit"]
    cycles: list[int] = Field(min_length=1, max_length=5)
    n_fit_rows: int = Field(ge=1)
    fit_mse: Finite = Field(ge=0)
    w_mean: list[Finite] = Field(min_length=len(W_NAMES), max_length=len(W_NAMES))
    w_std: list[Finite] = Field(min_length=len(W_NAMES), max_length=len(W_NAMES))
    x_mean: list[Finite] = Field(min_length=len(XS_NAMES), max_length=len(XS_NAMES))
    x_std: list[Finite] = Field(min_length=len(XS_NAMES), max_length=len(XS_NAMES))
    layers: list[LinearLayer] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def _chain(self) -> BaselineArtifact:
        self.to_weights()  # raises ValueError (-> 422) if shapes or values are inconsistent
        return self

    def to_weights(self) -> BaselineWeights:
        """Numpy weights (validated)."""
        layers = []
        for i, layer in enumerate(self.layers):
            rows = {len(r) for r in layer.weight}
            if len(rows) != 1:
                raise ValueError(f"layer {i}: ragged weight matrix")
            layers.append(
                (np.asarray(layer.weight, np.float32), np.asarray(layer.bias, np.float32))
            )
        return BaselineWeights(
            np.asarray(self.w_mean, np.float64),
            np.asarray(self.w_std, np.float64),
            np.asarray(self.x_mean, np.float64),
            np.asarray(self.x_std, np.float64),
            tuple(layers),
        )

    @classmethod
    def from_weights(
        cls,
        bw: BaselineWeights,
        *,
        source: Literal["training-fit", "numpy-fit"],
        cycles: list[int],
        n_fit_rows: int,
        fit_mse: float,
    ) -> BaselineArtifact:
        """Artifact of numpy weights."""
        return cls(
            source=source,
            cycles=[int(c) for c in cycles],
            n_fit_rows=int(n_fit_rows),
            fit_mse=float(fit_mse),
            w_mean=bw.w_mean.tolist(),
            w_std=bw.w_std.tolist(),
            x_mean=bw.x_mean.tolist(),
            x_std=bw.x_std.tolist(),
            layers=[
                LinearLayer(
                    weight=w.astype(np.float64).tolist(), bias=b.astype(np.float64).tolist()
                )
                for w, b in bw.layers
            ],
        )


class BaselineRequest(BaseModel):
    """Rows of an engine's first flights: the baseline is fit on its first 5 distinct cycles.

    Send rows of at least the first 5 cycles (any resolution; at most 20 000 rows, so
    subsample 1 Hz data). Rows of later cycles are ignored.
    """

    model_config = ConfigDict(extra="forbid")

    cycle: list[int] = Field(min_length=1, max_length=MAX_BASELINE_ROWS)
    w: list[Annotated[list[Finite], Field(min_length=4, max_length=4)]] = Field(
        min_length=1, max_length=MAX_BASELINE_ROWS
    )
    x_s: list[Annotated[list[Finite], Field(min_length=14, max_length=14)]] = Field(
        min_length=1, max_length=MAX_BASELINE_ROWS
    )

    @model_validator(mode="after")
    def _aligned(self) -> BaselineRequest:
        if not (len(self.cycle) == len(self.w) == len(self.x_s)):
            raise ValueError("cycle, w and x_s must have the same number of rows")
        n_cycles = len(set(self.cycle))
        if n_cycles < 5:
            raise ValueError(f"need rows of 5 distinct cycles to fit the baseline, got {n_cycles}")
        return self


class PredictRequest(BaseModel):
    """Windows of one flight (cycle) of one engine, plus that engine's healthy baseline.

    The interval is calibrated per cycle: the service takes the median of the windows'
    quantiles, as in training. Send every window of the cycle (stride 10 samples) for the
    calibrated setting; a single window is accepted but its median is noisier.
    """

    model_config = ConfigDict(extra="forbid")

    windows: list[Window] = Field(min_length=1, max_length=MAX_WINDOWS)
    engine_id: str | None = Field(default=None, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    baseline: BaselineArtifact | None = None
    alpha: float = Field(default=0.1, description="Total miscoverage: 0.05, 0.10 or 0.20.")
    cycle: int | None = Field(
        default=None,
        ge=6,
        description="Optional flight number, validated only: cycles 1-5 fit the baseline, so "
        "the model predicts from cycle 6. Never a model input.",
    )

    @model_validator(mode="after")
    def _one_baseline(self) -> PredictRequest:
        if not any(abs(self.alpha - a) < 1e-9 for a in ALPHAS):
            raise ValueError(f"alpha must be one of {ALPHAS}")
        if (self.engine_id is None) == (self.baseline is None):
            raise ValueError("give exactly one of engine_id (bundled demo engine) or baseline")
        return self


class SensorAttribution(BaseModel):
    """Effect of one sensor's residual on the median prediction (occlusion)."""

    sensor: str
    delta_cycles: float = Field(
        description="RUL median with this residual reset to its healthy value (0) minus the "
        "actual median. Positive: the sensor's deviation lowers the predicted RUL."
    )
    share: float = Field(description="|delta| over the sum of |delta| across the 14 sensors")


class PredictResponse(BaseModel):
    """Per-cycle RUL interval and the conformal lower-bound maintenance decision."""

    rul_median: float
    rul_lower: float
    rul_upper: float
    alpha: float
    alpha_lo: float
    alpha_hi: float
    decision: Literal["continue", "remove"]
    status: Literal["ok", "plan", "pull_now"]
    lead_time: int
    top_sensors: list[SensorAttribution]
    n_windows: int
    baseline_source: str
    model_id: str


class HealthResponse(BaseModel):
    """Liveness and the loaded model."""

    status: Literal["ok"]
    model_id: str
    experiment: str
    n_demo_engines: int
    onnxruntime: str
