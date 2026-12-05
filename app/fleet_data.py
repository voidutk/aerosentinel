"""Demo-bundle loading and the fleet replay logic of the dashboard (pandas only).

Reads ``app/demo_data/`` (built by ``scripts/build_demo_bundle.py``); never the raw data,
the model or the ``aerosentinel`` package, so the Space installs only streamlit, plotly,
pandas and pyarrow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "demo_data"
ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.20)

SENSOR_NAMES: dict[str, str] = {
    "T24": "LPC outlet temperature",
    "T30": "HPC outlet temperature",
    "T48": "HPT outlet temperature",
    "T50": "LPT outlet temperature",
    "P15": "Bypass-duct pressure",
    "P2": "Fan inlet pressure",
    "P21": "Fan outlet pressure",
    "P24": "LPC outlet pressure",
    "Ps30": "HPC outlet static pressure",
    "P40": "Burner outlet pressure",
    "P50": "LPT outlet pressure",
    "Nf": "Fan speed",
    "Nc": "Core speed",
    "Wf": "Fuel flow",
}
#: Simulated fault modes per N-CMAPSS subset (Arias Chao et al., 2021).
FAULTS: dict[str, str] = {
    "DS01": "HPT efficiency",
    "DS02": "HPT efficiency; LPT efficiency and flow",
    "DS03": "HPT efficiency; LPT efficiency and flow",
    "DS04": "Fan efficiency and flow",
    "DS05": "HPC efficiency and flow",
    "DS06": "LPC and HPC efficiency and flow",
    "DS07": "LPT efficiency and flow",
}
FLIGHT_CLASS: dict[int, str] = {1: "short (1–3 h)", 2: "medium (3–5 h)", 3: "long (> 5 h)"}


def akey(alpha: float) -> str:
    """Column suffix of an alpha (``0.10`` -> ``10``)."""
    return f"{round(alpha * 100):02d}"


@dataclass(frozen=True)
class Bundle:
    """Everything the dashboard reads."""

    cycles: pd.DataFrame
    engines: pd.DataFrame
    attributions: pd.DataFrame
    profiles: pd.DataFrame
    policy: dict[str, Any]
    meta: dict[str, Any]

    @property
    def lead(self) -> int:
        """Lead time L (cycles from decision to removal)."""
        return int(self.meta["lead_time"])

    @property
    def plan_horizon(self) -> int:
        """Extra cycles above L that turn the status chip to "plan" (display only)."""
        return int(self.meta["plan_horizon"])


def load(data_dir: Path = DATA) -> Bundle:
    """Read the bundle from ``data_dir``."""
    return Bundle(
        cycles=pd.read_parquet(data_dir / "cycles.parquet"),
        engines=pd.read_parquet(data_dir / "engines.parquet"),
        attributions=pd.read_parquet(data_dir / "attributions.parquet"),
        profiles=pd.read_parquet(data_dir / "profiles.parquet"),
        policy=json.loads((data_dir / "policy.json").read_text()),
        meta=json.loads((data_dir / "meta.json").read_text()),
    )


def status_of(lower: float, lead: int, horizon: int) -> str:
    """Chip from the lower bound: ``pull`` (remove), ``plan`` or ``ok``."""
    if lower <= lead:
        return "pull"
    return "plan" if lower <= lead + horizon else "ok"


def engine_state(eng: pd.Series, cyc: pd.DataFrame, t: int, alpha: float, lead: int,
                 horizon: int) -> dict[str, Any]:  # fmt: skip
    """One engine at fleet cycle ``t`` under the conformal policy at ``alpha``.

    Returns the cycle shown (the engine stops at its removal or at failure), the interval
    there, and the status: ``ok`` / ``plan`` / ``pull`` (removal decided, waiting the lead
    time) / ``removed`` / ``failed``.
    """
    k = akey(alpha)
    dec, rem = int(eng[f"decision_{k}"]), int(eng[f"removal_{k}"])
    t_fail = int(eng["t_fail"])
    safe = dec >= 0 and rem <= t_fail
    end = rem if safe else t_fail
    shown = int(min(max(t, int(eng["first_cycle"])), end))
    row = cyc[cyc["cycle"] <= shown].iloc[-1]
    if safe and t >= rem:
        status = "removed"
    elif not safe and t > t_fail:
        status = "failed"
    elif dec >= 0 and t >= dec:
        status = "pull"
    else:
        status = status_of(float(row[f"lo_{k}"]), lead, horizon)
    return {
        "engine_id": eng["engine_id"],
        "cycle": int(row["cycle"]),
        "median": float(row["med"]),
        "lower": float(row[f"lo_{k}"]),
        "upper": float(row[f"hi_{k}"]),
        "rul_true": float(row["rul_true"]),
        "status": status,
        "decision": dec if dec >= 0 else None,
        "removal": rem if dec >= 0 else None,
        "t_fail": t_fail,
        "waste": int(eng[f"waste_{k}"]) if safe else None,
    }


def fleet_at(b: Bundle, t: int, alpha: float) -> pd.DataFrame:
    """Every engine's state at fleet cycle ``t``."""
    groups = dict(tuple(b.cycles.groupby("engine_id", sort=False)))
    rows = [
        engine_state(e, groups[e["engine_id"]], t, alpha, b.lead, b.plan_horizon)
        for _, e in b.engines.iterrows()
    ]
    return pd.DataFrame(rows)


def attribution_row(b: Bundle, engine_id: str, cycle: int) -> pd.Series:
    """The 14 residual-sensor deltas (RUL cycles) of one cycle, largest |delta| first."""
    a = b.attributions
    row = a[(a["engine_id"] == engine_id) & (a["cycle"] == cycle)]
    s = row.iloc[0][list(SENSOR_NAMES)].astype(float)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def profile(b: Bundle, engine_id: str, cycle: int) -> pd.DataFrame:
    """One flight's altitude and Mach over normalized flight time (0–100 %)."""
    p = b.profiles
    row = p[(p["engine_id"] == engine_id) & (p["cycle"] == cycle)].iloc[0]
    alt, mach = np.asarray(row["alt"], float), np.asarray(row["mach"], float)
    return pd.DataFrame({"t": np.linspace(0, 100, len(alt)), "alt": alt, "mach": mach})
