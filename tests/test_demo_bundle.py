"""Dashboard demo bundle: size, schema, and the fleet replay logic."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import fleet_data as fd  # noqa: E402

DATA = ROOT / "app" / "demo_data"
BANNED = {"hs", "theta", "unit", "x_v", "Fc"}


def test_bundle_is_small_and_complete() -> None:
    files = {p.name: p.stat().st_size for p in DATA.iterdir() if p.is_file()}
    assert set(files) >= {
        "cycles.parquet", "engines.parquet", "attributions.parquet", "profiles.parquet",
        "policy.json", "meta.json",
    }  # fmt: skip
    assert sum(files.values()) <= 10 * 1024 * 1024
    b = fd.load()
    assert b.engines["engine_id"].nunique() == len(b.engines) == b.meta["n_engines"]
    assert len(b.cycles) == b.meta["n_cycles"]
    assert b.cycles["cycle"].min() >= b.meta["first_decision_cycle"]
    for a in fd.ALPHAS:
        lo, hi = b.cycles[f"lo_{fd.akey(a)}"], b.cycles[f"hi_{fd.akey(a)}"]
        assert (lo <= b.cycles["med"] + 1e-4).all() and (b.cycles["med"] <= hi + 1e-4).all()
    wide, narrow = b.cycles["lo_05"], b.cycles["lo_20"]
    assert (wide <= narrow + 1e-6).all()  # lower bound rises as alpha grows
    assert list(b.attributions.columns[2:]) == list(fd.SENSOR_NAMES)
    assert set(b.policy) == {"5", "10", "50"}
    assert not BANNED & set(b.cycles.columns) and not BANNED & set(b.attributions.columns)


def _bundle(engines: list[dict], cycles: pd.DataFrame) -> fd.Bundle:
    meta = {"lead_time": 5, "plan_horizon": 10}
    empty = pd.DataFrame()
    return fd.Bundle(cycles, pd.DataFrame(engines), empty, empty, {}, meta)


def _cycles(eid: str, t_fail: int, lo_fn) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    rows = []
    for c in range(6, t_fail + 1):
        rul = t_fail - c
        lo = lo_fn(rul)
        rows.append({"engine_id": eid, "cycle": c, "rul_true": rul, "med": rul,
                     **{f"lo_{fd.akey(a)}": lo for a in fd.ALPHAS},
                     **{f"hi_{fd.akey(a)}": rul + 5 for a in fd.ALPHAS}})  # fmt: skip
    return pd.DataFrame(rows)


def _engine(eid: str, t_fail: int, decision: int) -> dict:
    out = {"engine_id": eid, "first_cycle": 6, "t_fail": t_fail}
    for a in fd.ALPHAS:
        k = fd.akey(a)
        rem = decision + 5 if decision >= 0 else -1
        safe = decision >= 0 and rem <= t_fail
        out |= {f"decision_{k}": decision, f"removal_{k}": rem, f"failed_{k}": not safe,
                f"waste_{k}": t_fail - rem if safe else 0}  # fmt: skip
    return out


def test_fleet_states_follow_the_policy_timeline() -> None:
    cyc = pd.concat([_cycles("A", 40, lambda r: r - 3), _cycles("B", 30, lambda r: r + 20)])
    b = _bundle([_engine("A", 40, 33), _engine("B", 30, -1)], cyc)
    s = lambda t: fd.fleet_at(b, t, 0.10).set_index("engine_id")["status"].to_dict()  # noqa: E731
    assert s(10) == {"A": "ok", "B": "ok"}
    assert s(25)["A"] == "plan"  # lower = 12 <= 5 + 10
    assert s(33)["A"] == "pull" and s(37)["A"] == "pull"
    assert s(38)["A"] == "removed"
    assert s(30)["B"] == "ok" and s(31)["B"] == "failed"
    st = fd.fleet_at(b, 90, 0.10).set_index("engine_id")
    assert st.loc["A", "cycle"] == 38 and st.loc["A", "waste"] == 2
    assert st.loc["B", "cycle"] == 30


@pytest.mark.parametrize(
    ("lower", "status"), [(5.0, "pull"), (5.5, "plan"), (15.0, "plan"), (16.0, "ok")]
)
def test_status_rule_matches_the_api(lower: float, status: str) -> None:
    from aerosentinel.serve.engine import status_of

    assert fd.status_of(lower, 5, 10) == status
    api = status_of(lower, 5)[1]
    assert {"pull_now": "pull"}.get(api, api) == status
