"""End-of-life audit (post hoc, Phase 5): do engines that stop at the maximum cycle look failed?

Usage: ``uv run python scripts/audit_end_of_life.py``
Writes ``reports/results/ncmapss-pooled_data_eol-audit.json``.

For every DS01–DS07 unit (dev and test) it reads, from the raw HDF5 (read-only): the last
cycle, the health state ``hs`` and the health parameters ``theta`` (mean over the rows of the
last cycle), and the change of each degrading theta over the last 5 cycles. Theta and hs are
labels, never model inputs; they are used here only to audit the RUL labels.

For each subset it lists the theta variables that degrade (non-zero at some unit's end of
life) and, for every unit that ends at the maximum cycle observed anywhere, the ratio of its
end-of-life theta to the median end-of-life theta of the subset's other units. The JSON
records facts only; the README states the decision taken from them.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import h5py
import numpy as np

from aerosentinel.runs import git_info
from aerosentinel.utils import get_paths

SUBSETS = ("DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07")
_EPS = 1e-9


def _names(f: h5py.File, key: str) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in f[key][:]]


def unit_end_of_life(f: h5py.File, split: str) -> list[dict[str, Any]]:
    """Per-unit last cycle, hs and theta at the last cycle, theta change over 5 cycles."""
    tv = _names(f, "T_var")
    a = f[f"A_{split}"][:]
    t = f[f"T_{split}"][:]
    unit, cycle, hs = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 3]
    out = []
    for u in np.unique(unit):
        m = unit == u
        c = cycle[m]
        last = int(c.max())
        th_u = t[m]
        at_last = th_u[c == last].mean(0)
        before = th_u[c == last - 5].mean(0) if (c == last - 5).any() else np.full(len(tv), np.nan)
        onset = c[hs[m] == 0]
        out.append(
            {
                "unit": int(u),
                "split": split,
                "last_cycle": last,
                "hs_last": float(hs[m][c == last].mean()),
                "abnormal_onset_cycle": int(onset.min()) if len(onset) else None,
                "theta_last": {n: float(v) for n, v in zip(tv, at_last, strict=True)},
                "theta_change_last5": {
                    n: float(v) for n, v in zip(tv, at_last - before, strict=True)
                },
            }
        )
    return out


def main() -> int:
    """Audit every subset and write the JSON."""
    paths = get_paths()
    raw = paths.data_raw / "ncmapss"
    subsets: dict[str, Any] = {}
    lives: list[int] = []
    for ds in SUBSETS:
        (h5,) = sorted(raw.glob(f"N-CMAPSS_{ds}*.h5"))
        with h5py.File(h5, "r") as f:
            units = unit_end_of_life(f, "dev") + unit_end_of_life(f, "test")
        names = list(units[0]["theta_last"])
        degrading = [n for n in names if any(abs(u["theta_last"][n]) > _EPS for u in units)]
        subsets[ds] = {"source": h5.name, "degrading_theta": degrading, "units": units}
        lives += [u["last_cycle"] for u in units]
    max_cycle = max(lives)
    counts = Counter(lives)
    at_max = []
    for ds, block in subsets.items():
        for u in block["units"]:
            if u["last_cycle"] != max_cycle:
                continue
            peers = [p for p in block["units"] if p["last_cycle"] != max_cycle]
            ratio = {
                n: u["theta_last"][n] / float(np.median([p["theta_last"][n] for p in peers]))
                for n in block["degrading_theta"]
            }
            at_max.append(
                {
                    "dataset": ds,
                    "split": u["split"],
                    "unit": u["unit"],
                    "unit_key": 100 * int(ds[2:]) + u["unit"],
                    "theta_last": {n: u["theta_last"][n] for n in block["degrading_theta"]},
                    "theta_ratio_to_peer_median": ratio,
                    "peer_theta_last_range": {
                        n: [
                            min(p["theta_last"][n] for p in peers),
                            max(p["theta_last"][n] for p in peers),
                        ]
                        for n in block["degrading_theta"]
                    },
                    "n_peers": len(peers),
                }
            )
    doc = {
        "experiment": "ncmapss-pooled_data_eol-audit",
        "dataset": "ncmapss-pooled",
        "model": "data",
        "setting": "eol-audit",
        "protocol": "policy-diag",
        "written_by": "scripts/audit_end_of_life.py",
        "post_hoc": True,
        "max_last_cycle": max_cycle,
        "n_units": len(lives),
        "n_units_per_last_cycle_ge_90": {str(k): v for k, v in sorted(counts.items()) if k >= 90},
        "units_at_max_cycle": at_max,
        "subsets": subsets,
        "git": git_info(paths.root),
    }
    out = paths.results / f"{doc['experiment']}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out.relative_to(paths.root)}")
    print(
        f"max last cycle {max_cycle}; units per last cycle >= 90: "
        f"{doc['n_units_per_last_cycle_ge_90']}"
    )
    for u in at_max:
        r = ", ".join(f"{n} {v:.2f}" for n, v in u["theta_ratio_to_peer_median"].items())
        print(f"  {u['unit_key']} ({u['split']}): theta / peer median: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
