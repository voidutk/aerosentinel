"""FastAPI service: ``/health``, ``/engines``, ``/baseline`` and ``/predict`` (SPEC §9).

Stateless. A client brings an engine's healthy baseline with every request:

1. ``POST /baseline`` with rows of the engine's first 5 flights -> a baseline artifact (JSON);
2. ``POST /predict`` with the windows of one flight and that artifact -> RUL interval,
   decision and top sensors.

The bundled demo engines (pooled N-CMAPSS test engines) can instead be named by
``engine_id``; their training-time baselines ship with the model. Unknown ids return 404.

Run: ``uv run uvicorn aerosentinel.serve.api:app`` (model directory from
``AEROSENTINEL_MODEL_DIR``, default ``models/serve``).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from aerosentinel import __version__
from aerosentinel.serve.baseline_fit import fit_baseline
from aerosentinel.serve.engine import InputRangeError, ServingModel, UnknownEngineError
from aerosentinel.serve.schemas import (
    BaselineArtifact,
    BaselineRequest,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    SensorAttribution,
)

TOP_K = 3


def default_model_dir() -> Path:
    """``$AEROSENTINEL_MODEL_DIR`` or ``models/serve`` under the working directory."""
    return Path(os.environ.get("AEROSENTINEL_MODEL_DIR", "models/serve"))


def create_app(model_dir: Path | None = None) -> FastAPI:
    """Build the app; the model is loaded once at startup.

    Parameters
    ----------
    model_dir : pathlib.Path or None
        Exported model directory (:func:`default_model_dir` if None).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = ServingModel(model_dir or default_model_dir())
        yield

    app = FastAPI(
        title="AeroSentinel RUL service",
        version=__version__,
        description=(
            "Remaining-useful-life intervals for turbofan engines (NASA N-CMAPSS): pooled "
            "quantile LightGBM with unit-level conformal (CV+) calibration, served with ONNX "
            "Runtime. Research demo on simulated data; not for operational use."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        """422 without echoing the input: windows are large and may hold NaN (not JSON)."""
        errors = [
            {
                "loc": list(e.get("loc", ())),
                "msg": str(e.get("msg", "")),
                "type": str(e.get("type", "")),
            }
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors[:20]})

    def model_of(request: Request) -> ServingModel:
        model: ServingModel = request.app.state.model
        return model

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        m = model_of(request)
        return HealthResponse(
            status="ok",
            model_id=m.model_id,
            experiment=str(m.manifest["experiment"]),
            n_demo_engines=len(m.demo_engines),
            onnxruntime=ort.__version__,
        )

    @app.get("/engines", response_model=list[str])
    def engines(request: Request) -> list[str]:
        """Ids of the bundled demo engines accepted as ``engine_id``."""
        return sorted(model_of(request).demo_engines)

    @app.post("/baseline", response_model=BaselineArtifact)
    async def baseline(req: BaselineRequest) -> BaselineArtifact:
        """Fit an engine's healthy baseline on its first 5 cycles (CPU, about a minute)."""
        fit = await run_in_threadpool(
            fit_baseline,
            np.asarray(req.w, np.float32),
            np.asarray(req.x_s, np.float32),
            np.asarray(req.cycle, np.int64),
        )
        return BaselineArtifact.from_weights(
            fit.weights,
            source="numpy-fit",
            cycles=fit.cycles,
            n_fit_rows=fit.n_fit_rows,
            fit_mse=fit.fit_mse,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request) -> PredictResponse:
        """RUL interval of one cycle, the conformal removal decision and top sensors."""
        m = model_of(request)
        if req.engine_id is not None:
            try:
                sess = m.engine_baseline(req.engine_id)
            except UnknownEngineError:
                raise HTTPException(
                    status_code=404,
                    detail=f"unknown engine_id {req.engine_id!r}; see GET /engines, or send a "
                    "baseline artifact from POST /baseline",
                ) from None
            source = f"engine:{req.engine_id}"
        else:
            assert req.baseline is not None
            sess = m.artifact_baseline(req.baseline.to_weights())
            source = f"artifact:{req.baseline.source}"
        try:
            r = m.predict_cycle(np.asarray(req.windows, np.float32), sess, req.alpha)
        except InputRangeError as e:
            raise HTTPException(status_code=422, detail=f"input out of range: {e}") from None
        return PredictResponse(
            rul_median=r.median,
            rul_lower=r.lower,
            rul_upper=r.upper,
            alpha=r.alpha,
            alpha_lo=r.alpha_lo,
            alpha_hi=r.alpha_hi,
            decision=r.decision,
            status=r.status,
            lead_time=m.lead,
            top_sensors=[
                SensorAttribution(sensor=s, delta_cycles=d, share=sh)
                for s, d, sh in r.attributions[:TOP_K]
            ],
            n_windows=r.n_windows,
            baseline_source=source,
            model_id=m.model_id,
        )

    return app


app = create_app()
