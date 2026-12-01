"""Phase 3 figures (N-CMAPSS deep models) -> ``reports/figures/ncmapss_phase3_*.png``.

Usage: ``uv run python scripts/make_phase3_figures.py`` (after the grid's evaluate stage and,
for the last figure, the LOFCO runs).

1. ``ncmapss_phase3_trajectories.png``: per-cycle RUL predictions on DS02 test units 11, 14,
   15 for the best LightGBM config and the two Kaggle picks (best config of the two best
   neural families, by OOF ranking), mean over seeds, cycles >= 6, against the capped truth.
2. ``ncmapss_phase3_model_comparison.png``: OOF validation vs test per-cycle RMSE (cycles
   >= 6) for all 14 grid configs, in ranking order, ± seed std.
3. ``ncmapss_phase3_lofco.png``: DS03 per-flight-class RMSE, leave-one-flight-class-out vs
   in-distribution, per evaluated LOFCO model.

Also writes ``reports/results/ncmapss-ds02_data_selection-check-cap48-ds10.json``: how well the
frozen OOF ranking agreed with test (Spearman over the 14 configs, OOF -> test gap per config).
This is a post-hoc check, read only after the ranking was committed; it changes no choice.

Numbers come from ``reports/results/*.json``; the trajectories come from the per-seed
``outputs/runs/<experiment>/seed_<s>/test_per_cycle.csv`` written by the evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from aerosentinel.runs import git_info, run_dir
from aerosentinel.utils import get_paths
from aerosentinel.viz import NEUTRAL, SERIES, TEXT_2, apply_style, save

RANKING = "ncmapss-ds02_data_model-ranking-cap48-ds10"
LABEL = {"lgbm": "LightGBM", "tcn": "TCN", "tsmixer": "TSMixer", "transformer": "Transformer"}
FIRST_SCORED_CYCLE = 6


def load(results: Path, stem: str) -> dict[str, Any] | None:
    p = results / f"{stem}.json"
    return json.loads(p.read_text()) if p.exists() else None


def short(stem: str) -> str:
    """``ncmapss-ds02_tcn_multi-full-res-cap48-ds10`` -> ``TCN multi-task, full flight``."""
    _, model, setting = stem.split("_", 2)
    task, where = setting.removeprefix("lofco-").split("-")[:2]
    t = "multi-task" if task == "multi" else "single-task"
    w = "full flight" if where == "full" else "cruise only"
    return f"{LABEL[model]} {t}, {w}"


def mean_test_cycles(stem: str, seeds: list[int]) -> pd.DataFrame:
    """Per-cycle test predictions averaged over seeds (cycles >= 6)."""
    paths = get_paths()
    frames = [pd.read_csv(run_dir(paths, stem, s) / "test_per_cycle.csv") for s in seeds]
    df = (
        pd.concat(frames)
        .groupby(["unit", "cycle"], as_index=False)
        .agg(rul_true_capped=("rul_true_capped", "first"), pred=("pred", "mean"))
    )
    return df[df["cycle"] >= FIRST_SCORED_CYCLE]


def fig_trajectories(results: Path, rk: dict[str, Any], out: Path) -> None:
    lgbm = next(r["experiment"] for r in rk["ranking"] if r["family"] == "lgbm")
    stems = [lgbm, *rk["kaggle_picks"]]
    docs = [load(results, s) for s in stems]
    if any(d is None for d in docs):
        print("trajectories: skipped (some picks are not evaluated yet)")
        return
    units = docs[0]["test_units"]  # type: ignore[index]
    fig, axes = plt.subplots(1, len(units), figsize=(4.2 * len(units), 3.4), sharey=True)
    for k, (stem, doc) in enumerate(zip(stems, docs, strict=True)):
        cyc = mean_test_cycles(stem, doc["seeds"])  # type: ignore[index]
        for ax, u in zip(axes, units, strict=True):
            g = cyc[cyc["unit"] == u].sort_values("cycle")
            if k == 0:
                ax.plot(
                    g["cycle"],
                    g["rul_true_capped"],
                    color=NEUTRAL,
                    lw=1.6,
                    ls="--",
                    label="true RUL (capped at 48)",
                )
            ax.plot(g["cycle"], g["pred"], color=SERIES[k], lw=1.6, label=short(stem))
            ax.set_title(f"Test unit {u}")
            ax.set_xlabel("cycle (flight)")
    axes[0].set_ylabel("RUL (cycles)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        "DS02 test units: per-cycle RUL, mean over seeds (cycles ≥ 6)",
        x=0.01,
        y=1.05,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    save(fig, out)


def fig_model_comparison(results: Path, rk: dict[str, Any], out: Path) -> None:
    rows = rk["ranking"]
    tests = [load(results, r["experiment"]) for r in rows]
    if any(t is None for t in tests):
        print("model comparison: skipped (grid not evaluated yet)")
        return
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(rows) + 1.2))
    for j, (name, get) in enumerate(
        (
            (
                "validation (out-of-fold)",
                lambda r, t: (r["oof_rmse_ge6_mean"], r["oof_rmse_ge6_std"]),
            ),
            (
                "test (units 11, 14, 15)",
                lambda r, t: (
                    t["summary"]["test_per_cycle_ge6_capped"]["rmse"]["mean"],
                    t["summary"]["test_per_cycle_ge6_capped"]["rmse"]["std"],
                ),
            ),
        )
    ):
        vals = np.array([get(r, t) for r, t in zip(rows, tests, strict=True)])
        off = 0.14 if j == 0 else -0.14
        ax.errorbar(
            vals[:, 0],
            y + off,
            xerr=vals[:, 1],
            fmt="o",
            ms=5,
            color=SERIES[j],
            ecolor=SERIES[j],
            elinewidth=1.2,
            capsize=0,
            label=name,
        )
    ax.set_yticks(y, [f"{r['rank']}. {short(r['experiment'])}" for r in rows])
    ax.set_xlabel("per-cycle RMSE, cycles ≥ 6 (cycles; lower is better)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.09), ncol=2)
    ax.set_title("DS02 grid in ranking order: validation vs test", loc="left")
    save(fig, out)


def fig_lofco(results: Path, out: Path) -> None:
    docs = sorted(
        (json.loads(p.read_text()) for p in results.glob("ncmapss-ds03_*_lofco-*.json")),
        key=lambda d: (list(LABEL).index(d["model"]), d["setting"]),
    )
    if not docs:
        print("lofco: skipped (no LOFCO results yet)")
        return
    fig, axes = plt.subplots(
        1, len(docs), figsize=(3.6 * len(docs), 3.2), sharey=True, squeeze=False
    )
    for ax, d in zip(axes[0], docs, strict=True):
        pc = d["summary"]["per_class"]
        ks = sorted(pc)
        x = np.arange(len(ks))
        for j, (key, name) in enumerate(
            (("indist_rmse", "in-distribution"), ("lofco_rmse", "class held out"))
        ):
            m = [pc[k][key]["mean"] for k in ks]
            s = [pc[k][key]["std"] for k in ks]
            ax.bar(
                x + (j - 0.5) * 0.38,
                m,
                width=0.36,
                yerr=s,
                color=SERIES[j],
                edgecolor="white",
                linewidth=2,
                error_kw={"elinewidth": 1, "ecolor": TEXT_2},
                label=name,
            )
        ax.set_xticks(x, [f"class {k}" for k in ks])
        ax.set_title(short(d["experiment"]).replace(", ", "\n"), fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("per-cycle RMSE, cycles ≥ 6")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "DS03 dev units: unseen flight class vs in-distribution",
        x=0.01,
        y=1.05,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    save(fig, out)


def selection_check(results: Path, rk: dict[str, Any]) -> None:
    """Agreement between the frozen OOF ranking and test RMSE (post hoc, changes nothing)."""
    rows = []
    for r in rk["ranking"]:
        t = load(results, r["experiment"])
        if t is None:
            print("selection check: skipped (grid not evaluated yet)")
            return
        test = t["summary"]["test_per_cycle_ge6_capped"]["rmse"]["mean"]
        rows.append(
            {
                "experiment": r["experiment"],
                "oof_rank": r["rank"],
                "oof_rmse_ge6": r["oof_rmse_ge6_mean"],
                "test_rmse_ge6": test,
                "gap_test_minus_oof": test - r["oof_rmse_ge6_mean"],
            }
        )
    order = sorted(rows, key=lambda x: x["test_rmse_ge6"])
    for i, x in enumerate(order, 1):
        x["test_rank"] = i
    rho = spearmanr([x["oof_rmse_ge6"] for x in rows], [x["test_rmse_ge6"] for x in rows])
    gaps = sorted(x["gap_test_minus_oof"] for x in rows)
    doc = {
        "experiment": "ncmapss-ds02_data_selection-check-cap48-ds10",
        "dataset": "ncmapss-ds02",
        "model": "data",
        "setting": "selection-check-cap48-ds10",
        "written_by": "scripts/make_phase3_figures.py",
        "note": "post-hoc agreement of the frozen OOF ranking with test; no choice depends on it",
        "spearman_oof_vs_test": float(rho.statistic),
        "spearman_pvalue": float(rho.pvalue),
        "gap_test_minus_oof": {
            "min": gaps[0],
            "median": float(np.median(gaps)),
            "max": gaps[-1],
        },
        "oof_top": rows[0]["experiment"],
        "test_top": order[0]["experiment"],
        "rows": rows,
        "git": git_info(get_paths().root),
    }
    out = results / f"{doc['experiment']}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"selection check -> {out}")


def main() -> int:
    """Draw every Phase 3 figure that its inputs allow."""
    apply_style()
    paths = get_paths()
    fig_dir = paths.figures
    fig_dir.mkdir(parents=True, exist_ok=True)
    rk = load(paths.results, RANKING)
    if rk is None:
        print("ranking JSON absent: run scripts/rank_models.py first")
        return 1
    fig_trajectories(paths.results, rk, fig_dir / "ncmapss_phase3_trajectories.png")
    fig_model_comparison(paths.results, rk, fig_dir / "ncmapss_phase3_model_comparison.png")
    fig_lofco(paths.results, fig_dir / "ncmapss_phase3_lofco.png")
    selection_check(paths.results, rk)
    print(f"figures -> {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
