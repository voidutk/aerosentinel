"""FastAPI service (TestClient) on a synthetic model directory."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from aerosentinel.serve.api import create_app
from serve_synth import ENGINES, build_model_dir, engine_rows, raw_windows


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    out = tmp_path_factory.mktemp("api") / "model"
    build_model_dir(out)
    with TestClient(create_app(out)) as c:
        yield c


def _windows(engine: str = ENGINES[0], n: int = 4) -> list:
    return raw_windows(engine_rows(10 + ENGINES.index(engine)), 8, n).tolist()


def test_health_and_engines(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["n_demo_engines"] == 2 and len(body["model_id"]) == 16
    assert client.get("/engines").json() == sorted(ENGINES)
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("n", [1, 4])
def test_predict_with_engine_id(client: TestClient, n: int) -> None:
    r = client.post("/predict", json={"windows": _windows(n=n), "engine_id": ENGINES[0]})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["rul_lower"] <= b["rul_median"] <= b["rul_upper"]
    assert b["decision"] == ("remove" if b["rul_lower"] <= b["lead_time"] else "continue")
    assert b["status"] in {"ok", "plan", "pull_now"}
    assert len(b["top_sensors"]) == 3 and b["n_windows"] == n
    assert (b["alpha"], b["alpha_lo"], b["alpha_hi"]) == (0.1, 0.05, 0.05)


def test_unknown_engine_is_404(client: TestClient) -> None:
    r = client.post("/predict", json={"windows": _windows(), "engine_id": "DS09-99"})
    assert r.status_code == 404
    assert "unknown engine_id" in r.json()["detail"]


def _bad(client: TestClient, payload: dict) -> int:
    return client.post("/predict", json=payload).status_code


def test_validation_errors_are_422(client: TestClient) -> None:
    w = _windows()
    assert _bad(client, {"windows": [row[:32] for row in w], "engine_id": ENGINES[0]}) == 422
    assert (
        _bad(client, {"windows": [[r[:17] for r in x] for x in w], "engine_id": ENGINES[0]}) == 422
    )
    assert _bad(client, {"windows": [], "engine_id": ENGINES[0]}) == 422
    assert _bad(client, {"windows": w}) == 422  # no baseline source
    assert _bad(client, {"windows": w, "engine_id": ENGINES[0], "alpha": 0.3}) == 422
    assert _bad(client, {"windows": w, "engine_id": ENGINES[0], "cycle": 3}) == 422
    assert _bad(client, {"windows": w, "engine_id": "../etc"}) == 422
    out = [[list(r) for r in x] for x in w]
    out[0][0][1] = 7.0  # Mach 7: outside the training range
    r = client.post("/predict", json={"windows": out, "engine_id": ENGINES[0]})
    assert r.status_code == 422 and "Mach" in r.json()["detail"]


def test_nan_is_rejected(client: TestClient) -> None:
    w = _windows()
    w[0][0][5] = float("nan")
    body = json.dumps({"windows": w, "engine_id": ENGINES[0]})  # emits a bare NaN token
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_baseline_round_trip(client: TestClient) -> None:
    rows = engine_rows(20)
    first = rows["cycle"] <= 6
    req = {
        "cycle": rows["cycle"][first].tolist(),
        "w": rows["w"][first].tolist(),
        "x_s": rows["x_s"][first].tolist(),
    }
    r = client.post("/baseline", json=req)
    assert r.status_code == 200, r.text
    art = r.json()
    assert art["format"] == "aerosentinel-baseline/1" and art["cycles"] == [1, 2, 3, 4, 5]
    win = raw_windows(rows, 8).tolist()
    p = client.post("/predict", json={"windows": win, "baseline": art})
    assert p.status_code == 200, p.text
    assert p.json()["baseline_source"] == "artifact:numpy-fit"
    both = client.post("/predict", json={"windows": win, "baseline": art, "engine_id": ENGINES[0]})
    assert both.status_code == 422
    few = {k: v[:100] for k, v in req.items()}  # rows of one cycle only
    assert client.post("/baseline", json=few).status_code == 422


def test_readme_example_request_is_valid() -> None:
    """The README's curl example (one real DS02-11 window) passes request validation."""
    import json
    from pathlib import Path

    from aerosentinel.serve.schemas import PredictRequest

    path = Path(__file__).resolve().parents[1] / "examples" / "predict_ds02-11_cycle40.json"
    req = PredictRequest.model_validate(json.loads(path.read_text()))
    assert req.engine_id == "DS02-11" and len(req.windows) == 1
