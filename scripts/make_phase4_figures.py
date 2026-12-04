"""Phase 4 figures (intervals and attributions) -> ``reports/figures/``.

Usage: ``uv run python scripts/make_phase4_figures.py`` (after ``scripts/run_conformal.py
--stage evaluate`` and ``--stage explain``).

1. ``ncmapss_phase4_ds02_intervals.png``: DS02 test units 11, 14, 15, seed 0, α = 0.10:
   LightGBM window-level CQR band and TCN MC-dropout band against the capped truth. Carries
   the SPEC §6 DS02 caveat.
2. ``phase4_coverage.png``: test coverage per method and setting (FD002, FD004, pooled
   N-CMAPSS) with the 95 % unit-bootstrap interval and the 90 % target.
3. ``phase4_coverage_buckets.png``: coverage by true-RUL bucket, unit-level vs naive CQR.
4. ``ncmapss_phase4_attributions.png``: DS02 residual-sensor shares per test unit, TreeSHAP
   (LightGBM) and integrated gradients (TCN), bars colored by engine component.

Numbers come from ``reports/results/*.json``; the interval bands come from the per-cycle
parquet files those JSONs list (``outputs/runs/<experiment>/seed_0/intervals/``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from aerosentinel.explain.attributions import SENSOR_COMPONENT
from aerosentinel.utils import get_paths
from aerosentinel.viz import NEUTRAL, SERIES, TEXT_2, apply_style, save

SETTINGS = {
    "cmapss-fd002_lgbm_cqr-cap125-a10": "C-MAPSS FD002",
    "cmapss-fd004_lgbm_cqr-cap125-a10": "C-MAPSS FD004",
    "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10": "N-CMAPSS pooled DS01–07",
}
DS02_LGBM = "ncmapss-ds02_lgbm_cqr-single-full-res-cap48-ds10-a10"
DS02_TCN = "ncmapss-ds02_tcn_mcdropout-multi-full-res-cap48-ds10-a10"
ATTR = {
    "ncmapss-ds02_lgbm_shap-attr": "LightGBM, TreeSHAP",
    "ncmapss-ds02_tcn_ig-attr": "TCN, integrated gradients",
}
METHODS = {
    "cqr_unit": "CQR unit-level",
    "cqr_split": "CQR window-level (naive)",
    "cqr_cycle": "CQR cycle-level (diag.)",
    "qr_uncal": "Quantile LGBM, uncalibrated",
    "ens_uncal": "Fold ensemble, uncalibrated",
}
CALIBRATED = {"cqr_unit", "cqr_split", "cqr_cycle"}
TARGET = 0.90
COMPONENTS = ("fan / inlet", "LPC", "HPC", "combustor", "HP spool", "HPT", "LPT")


def load(results: Path, stem: str) -> dict[str, Any] | None:
    p = results / f"{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _a10(doc: dict[str, Any], method: str) -> dict[str, Any] | None:
    s = doc["summary"].get(method)
    return None if s is None else s.get(f"{float(doc['alpha']):.2f}")


def _band(doc: dict[str, Any], method: str) -> pd.DataFrame:
    root = get_paths().root
    rec = doc["per_seed"][0]["interval_files"][method]["test"]
    df = pd.read_parquet(root / rec["path"])
    return df[np.isclose(df["alpha"], float(doc["alpha"])) & (df["draw"] == 0)]


def fig_ds02_intervals(results: Path, out: Path) -> None:
    lg, tc = load(results, DS02_LGBM), load(results, DS02_TCN)
    if lg is None or tc is None:
        print("ds02 intervals: skipped (evaluate stage not run)")
        return
    bands = [
        (_band(lg, "cqr_split"), "LightGBM, window-level CQR", SERIES[0]),
        (_band(tc, "mc_dropout"), "TCN, MC dropout (uncalibrated)", SERIES[1]),
    ]
    units = sorted(int(u) for u in bands[0][0]["unit"].unique())  # JSON lists global keys
    fig, axes = plt.subplots(1, len(units), figsize=(4.2 * len(units), 3.4), sharey=True)
    for ax, u in zip(axes, units, strict=True):
        first = True
        for df, label, color in bands:
            g = df[df["unit"] == u].sort_values("cycle")
            if first:
                ax.plot(
                    g["cycle"], g["y_capped"], color=NEUTRAL, lw=1.6, ls="--",
                    label="true RUL (capped at 48)",
                )  # fmt: skip
                first = False
            ax.fill_between(g["cycle"], g["lo"], g["hi"], color=color, alpha=0.18, lw=0)
            ax.plot(g["cycle"], g["med"], color=color, lw=1.6, label=f"{label}: median, 90 % band")
        ax.set_title(f"Test unit {u}")
        ax.set_xlabel("cycle (flight)")
    axes[0].set_ylabel("RUL (cycles)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(
        "DS02 test units: 90 % RUL intervals, seed 0 (illustrative)",
        x=0.01, y=1.1, ha="left", fontsize=11, fontweight="bold",
    )  # fmt: skip
    fig.text(0.01, 1.0, lg["caveat"], ha="left", fontsize=8.5, color=TEXT_2)
    save(fig, out)


def fig_coverage(results: Path, out: Path) -> None:
    docs = [(lbl, load(results, s)) for s, lbl in SETTINGS.items()]
    docs = [(lbl, d) for lbl, d in docs if d is not None]
    if not docs:
        print("coverage: skipped (evaluate stage not run)")
        return
    fig, axes = plt.subplots(1, len(docs), figsize=(4.4 * len(docs), 3.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (lbl, d) in zip(axes, docs, strict=True):
        names = list(METHODS)  # one fixed method axis for every panel
        ys = np.arange(len(names))[::-1]
        for y, m in zip(ys, names, strict=True):
            s = _a10(d, m)
            if s is None:
                ax.annotate("n/a", (0.62, y), ha="center", va="center", fontsize=7.5,
                            color=TEXT_2)  # fmt: skip
                continue
            c = s["coverage"]["mean"]
            ci = s["bootstrap_ci_coverage"]
            color = SERIES[0] if m in CALIBRATED else NEUTRAL
            ax.plot([ci["lo"], ci["hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot([c], [y], "o", ms=8, color=color, mec="white", mew=2)
            ax.annotate(f"{100 * c:.1f}", (c, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7.5, color=TEXT_2)  # fmt: skip
        ax.axvline(TARGET, color=TEXT_2, lw=1, ls=":")
        ax.set_yticks(ys, [METHODS[m] for m in names] if ax is axes[0] else [""] * len(names))
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(f"{lbl}\n{d['n_cal_units']} calibration engines", fontsize=10)
        ax.set_xlabel("test coverage (capped truth)")
        ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    fig.legend(
        handles=[
            Patch(color=SERIES[0], label="conformally calibrated"),
            Patch(color=NEUTRAL, label="uncalibrated"),
        ],
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.16),
    )  # fmt: skip
    fig.suptitle(
        "Coverage of 90 % intervals on held-out test engines",
        x=0.01, y=1.16, ha="left", fontsize=11, fontweight="bold",
    )  # fmt: skip
    fig.text(
        0.01, 1.07,
        "Dot: mean over 3 seeds. Bar: 95 % unit-bootstrap interval. Dotted line: 90 % target.",
        ha="left", fontsize=8.5, color=TEXT_2,
    )  # fmt: skip
    save(fig, out)


def fig_buckets(results: Path, out: Path) -> None:
    docs = [(lbl, load(results, s)) for s, lbl in SETTINGS.items()]
    docs = [(lbl, d) for lbl, d in docs if d is not None]
    if not docs:
        print("buckets: skipped (evaluate stage not run)")
        return
    buckets = ("0-10", "10-30", "30+")
    fig, axes = plt.subplots(1, len(docs), figsize=(3.6 * len(docs), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (lbl, d) in zip(axes, docs, strict=True):
        for k, m in enumerate(("cqr_unit", "cqr_split")):
            s = _a10(d, m)
            if s is None:
                continue
            x = np.arange(len(buckets)) + (k - 0.5) * 0.22
            v = [s["buckets"].get(b, {}).get("coverage") for b in buckets]
            v = [np.nan if c is None else c for c in v]
            ax.plot(x, v, "o", ms=8, color=SERIES[k], mec="white", mew=2, label=METHODS[m])
        n = [_a10(d, "cqr_split")["buckets"].get(b, {}).get("n", 0) for b in buckets]  # type: ignore[index]
        ax.set_xticks(
            np.arange(len(buckets)),
            [f"RUL {b}\n(n = {c})" for b, c in zip(buckets, n, strict=True)],
        )
        ax.axhline(TARGET, color=TEXT_2, lw=1, ls=":")
        ax.set_title(lbl)
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    axes[0].set_ylabel("test coverage (capped truth)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(
        "Coverage by true-RUL bucket, α = 0.10 (dotted: 90 % target)",
        x=0.01, y=1.04, ha="left", fontsize=11, fontweight="bold",
    )  # fmt: skip
    save(fig, out)


def fig_attributions(results: Path, out: Path) -> None:
    docs = [(lbl, load(results, s)) for s, lbl in ATTR.items()]
    docs = [(lbl, d) for lbl, d in docs if d is not None]
    if not docs:
        print("attributions: skipped (explain stage not run)")
        return
    sensors = sorted(SENSOR_COMPONENT, key=lambda s: COMPONENTS.index(SENSOR_COMPONENT[s]))
    color = {c: SERIES[i] for i, c in enumerate(COMPONENTS)}
    fig, axes = plt.subplots(len(docs), 1, figsize=(8.6, 2.8 * len(docs)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (lbl, d) in zip(axes, docs, strict=True):
        sh = d["test"]["residual_sensor_shares"]
        units = list(sh)
        mean = np.array([np.mean([sh[u][s]["mean"] for u in units]) for s in sensors])
        x = np.arange(len(sensors))
        ax.bar(x, mean, width=0.7, color=[color[SENSOR_COMPONENT[s]] for s in sensors],
               edgecolor="white", linewidth=2)  # fmt: skip
        for k, u in enumerate(units):
            v = [sh[u][s]["mean"] for s in sensors]
            ax.plot(x + (k - 1) * 0.18, v, ls="none", marker=("o", "s", "^")[k % 3], ms=4.5,
                    mfc="white", mec="#191919", mew=1, label=f"test unit {u}")  # fmt: skip
        ax.axhline(1 / len(sensors), color=TEXT_2, lw=1, ls=":")
        ax.set_title(lbl, loc="left")
        ax.set_ylabel("share of residual\nattribution")
        ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f} %")
    axes[-1].set_xticks(np.arange(len(sensors)), [f"r_{s}" for s in sensors], rotation=45)
    comp_handles = [Patch(color=color[c], label=c) for c in COMPONENTS]
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles=comp_handles + h, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(
        "DS02 test units: which residual sensors drive the RUL prediction (bar: mean over "
        "units; markers: per unit; dotted: 1/14)",
        x=0.01, y=1.02, ha="left", fontsize=11, fontweight="bold",
    )  # fmt: skip
    save(fig, out)


def main() -> int:
    """Draw every Phase 4 figure that its inputs allow."""
    apply_style()
    paths = get_paths()
    fig_dir = paths.figures
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_ds02_intervals(paths.results, fig_dir / "ncmapss_phase4_ds02_intervals.png")
    fig_coverage(paths.results, fig_dir / "phase4_coverage.png")
    fig_buckets(paths.results, fig_dir / "phase4_coverage_buckets.png")
    fig_attributions(paths.results, fig_dir / "ncmapss_phase4_attributions.png")
    print(f"figures -> {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
