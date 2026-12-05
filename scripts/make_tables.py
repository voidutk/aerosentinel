"""Build every README markdown table from ``reports/results/*.json``.

Each table lives in the README between ``<!-- results:<key>:start -->`` and
``<!-- results:<key>:end -->``. Later phases add builders to :data:`TABLES`.

Usage::

    uv run python scripts/make_tables.py          # rewrite README in place
    uv run python scripts/make_tables.py --check  # exit 1 if README is stale
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from aerosentinel.utils import get_paths

Result = dict[str, Any]

CMAPSS_MODELS: dict[str, str] = {
    "constant": "Constant",
    "ridge": "Ridge",
    "lgbm": "LightGBM",
    "cnn1d": "1D-CNN",
    "lstm": "LSTM",
}


def load_results(results_dir: Path) -> list[Result]:
    """Load every results JSON, sorted by file name."""
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]


def fmt(stat: dict[str, float], digits: int) -> str:
    """Format ``{"mean", "std"}`` as ``mean ± std``."""
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def render_cmapss_table(results: list[Result]) -> str:
    """C-MAPSS FD001–FD004 × model table (mean ± std over seeds) plus a footnote.

    Parameters
    ----------
    results : list of dict
        Results documents; non-C-MAPSS ones are ignored.

    Returns
    -------
    str
        Markdown (table + notes), without markers.
    """
    rows = [
        r for r in results if r["dataset"].startswith("cmapss-") and r["model"] in CMAPSS_MODELS
    ]
    if not rows:
        return "_No C-MAPSS results yet. Run `uv run python scripts/run_cmapss_baselines.py`._"
    order = list(CMAPSS_MODELS)
    rows.sort(key=lambda r: (r["dataset"], order.index(r["model"]), r["setting"]))
    best: dict[str, float] = {}
    for r in rows:
        m = r["summary"]["test_capped"]["rmse"]["mean"]
        best[r["dataset"]] = min(best.get(r["dataset"], float("inf")), m)

    head = (
        "| Subset | Model | RMSE (capped) | Score Σ (capped) | MAE (capped) "
        "| RMSE (uncapped) | Score Σ (uncapped) |\n"
        "|---|---|---:|---:|---:|---:|---:|"
    )
    lines = [head]
    for r in rows:
        c, u = r["summary"]["test_capped"], r["summary"]["test_uncapped"]
        rmse_c = fmt(c["rmse"], 2)
        if c["rmse"]["mean"] == best[r["dataset"]]:
            rmse_c = f"**{rmse_c}**"
        subset = r["dataset"].removeprefix("cmapss-").upper()
        lines.append(
            f"| {subset} | {CMAPSS_MODELS[r['model']]} | {rmse_c} | {fmt(c['score_sum'], 0)} "
            f"| {fmt(c['mae'], 2)} | {fmt(u['rmse'], 2)} | {fmt(u['score_sum'], 0)} |"
        )

    seeds = sorted({tuple(r["seeds"]) for r in rows})
    by_subset: dict[str, Result] = {}
    for r in rows:
        by_subset.setdefault(r["dataset"], r)
    units = ", ".join(
        f"{d.removeprefix('cmapss-').upper()} {r['n_train_units']}/{r['n_val_units']}/"
        f"{r['n_test_units']} ({r['n_padded_test_units']} padded)"
        for d, r in sorted(by_subset.items())
    )
    alarms = [r["experiment"] for r in rows if r["leakage_alarm"]["triggered"]]
    notes = [
        "",
        f"Mean ± sample std over seeds {', '.join(map(str, seeds[0]))} "
        f"({'all experiments' if len(seeds) == 1 else 'see JSONs'}). "
        "Lower is better everywhere; **bold** = best capped RMSE per subset. "
        "Score Σ = summed Saxena score with d = pred − true (late errors cost more).",
        "",
        "Protocol: unit-level split (val = 20% of train-file units, fixed split seed); regime "
        "normalization and sensor selection (variance threshold, plus sensors with ≤ 2 distinct "
        "raw values in every regime) fit on train-split units only; "
        "window 30, stride 1; one prediction per test unit from its last window; train targets "
        "capped at 125. Units train/val/test: " + units + ". Test units shorter than the window "
        "are edge-padded by repeating their first cycle.",
        "",
        "Constant and Ridge are deterministic, so their std over seeds is 0 by construction.",
    ]
    if alarms:
        notes += ["", f"⚠️ Leakage alarm (capped FD001 RMSE < 11) fired for: {', '.join(alarms)}."]
    return "\n".join([*lines, *notes])


#: Phase 1 targets on capped test truth (SPEC §3).
CMAPSS_TARGETS: dict[str, float] = {"cmapss-fd001": 13.0, "cmapss-fd004": 20.0}


def render_cmapss_targets(results: list[Result]) -> str:
    """Check the SPEC §3 Phase 1 targets.

    Per subset the model is picked by **validation** RMSE (mean over seeds, validation
    units only); the row then reports that model's capped test RMSE, per seed and as
    mean ± std. Test numbers never take part in the choice.

    A target is ``yes`` only if every seed meets it; ``inconclusive`` if the mean meets it
    but some seed does not; ``no`` if the mean misses.
    """
    lines = [
        "| Target (capped test RMSE) | Model (picked on val) | Val RMSE | Test RMSE (capped) "
        "| Test RMSE per seed | Met? |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dataset, target in CMAPSS_TARGETS.items():
        rows = [r for r in results if r["dataset"] == dataset and r["model"] in CMAPSS_MODELS]
        label = f"{dataset.removeprefix('cmapss-').upper()} ≤ {target:g}"
        if not rows:
            lines.append(f"| {label} | – | – | – | – | not run |")
            continue
        pick = min(rows, key=lambda r: r["summary"]["val"]["rmse"]["mean"])
        test = pick["summary"]["test_capped"]["rmse"]
        per_seed = [float(s["test_capped"]["rmse"]) for s in pick.get("per_seed", [])]
        n_ok = sum(v <= target for v in per_seed)
        if test["mean"] > target:
            met = "**no**"
        elif n_ok == len(per_seed):
            met = "yes"
        else:
            met = f"**inconclusive** (mean meets it; {n_ok}/{len(per_seed)} seeds do)"
        seeds = ", ".join(f"{v:.2f}" for v in per_seed) or "–"
        lines.append(
            f"| {label} | {CMAPSS_MODELS[pick['model']]} | "
            f"{fmt(pick['summary']['val']['rmse'], 2)} | {fmt(test, 2)} | {seeds} | {met} |"
        )
    return "\n".join(lines)


# --- N-CMAPSS (Phase 2) --------------------------------------------------------------------

NCMAPSS_SETTING = {"full": "full flight", "cruise": "cruise only"}


def primary_caps(results: list[Result]) -> dict[str, int]:
    """Primary RUL cap per N-CMAPSS dataset id (``ncmapss-ds02`` -> 48), from the cap check."""
    cap = next((r for r in results if r["experiment"] == "ncmapss-pooled_data_cap-check"), None)
    if cap is None:
        return {}
    return {f"ncmapss-{ds.lower()}": int(c) for ds, c in cap["caps_used"].items()}


def _ncmapss_runs(results: list[Result], primary: bool = True) -> list[Result]:
    """N-CMAPSS model runs at the primary cap (``primary=True``) or at any other cap.

    Without a cap-check result every run counts as primary.
    """
    caps = primary_caps(results)
    rows = []
    for r in results:
        if not r["dataset"].startswith("ncmapss-") or r["model"] != "lgbm":
            continue
        if r["setting"].startswith("lofco") or "summary" not in r:
            continue
        is_primary = (
            caps.get(r["dataset"], r["config"]["data"]["cap"]) == r["config"]["data"]["cap"]
        )
        if is_primary == primary:
            rows.append(r)
    order = {"full": 0, "cruise": 1}

    def key(r: Result) -> tuple[str, str, int, int, int]:
        parts = r["setting"].split("-")
        cap = int(r["config"]["data"]["cap"])
        inputs = {"res": 0, "nores6": 1, "nores": 2}.get(parts[2], 9)
        return (r["dataset"], r["model"], cap, order.get(parts[1], 9), inputs)

    return sorted(rows, key=key)


def _cruise_cell(r: Result) -> str:
    """RMSE on the cycles a cruise-only run can score, with their count."""
    st = r["summary"].get("test_per_cycle_cruise_cycles_capped")
    if not st:
        return "–"
    return f"{fmt(st['rmse'], 2)} ({r['cruise_scorable_test_cycles']['n']})"


def _inputs(r: Result) -> str:
    if "residuals" in r["protocol"]["inputs"]:
        return "W + X_s + residuals"
    first = r["protocol"].get("first_scored_cycle", 1)
    return "W + X_s (from cycle 6)" if first == 6 else "W + X_s"


def _best_ge6(rows: list[Result]) -> dict[str, float]:
    """Best (lowest) mean test per-cycle RMSE on cycles >= 6, per dataset."""
    best: dict[str, float] = {}
    for r in rows:
        m = r["summary"]["test_per_cycle_ge6_capped"]["rmse"]["mean"]
        best[r["dataset"]] = min(best.get(r["dataset"], float("inf")), m)
    return best


def _ge6_cell(r: Result, best: dict[str, float]) -> str:
    st = r["summary"]["test_per_cycle_ge6_capped"]["rmse"]
    cell = fmt(st, 2)
    return f"**{cell}**" if st["mean"] == best[r["dataset"]] else cell


def render_ncmapss_table(results: list[Result]) -> str:
    """N-CMAPSS per-cycle results (primary) plus secondary columns, and a per-unit table."""
    rows = _ncmapss_runs(results)
    if not rows:
        return "_No N-CMAPSS results yet. Run `uv run python scripts/run_ncmapss_baselines.py`._"
    best = _best_ge6(rows)
    lines = [
        "| Subset | Model | Setting | Inputs | Val RMSE (OOF) | Test RMSE | Test score "
        "(mean) | **Test RMSE, cycles ≥ 6** | Test RMSE, cruise-scorable cycles (n) "
        "| Test RMSE per window | Test RMSE uncapped | Test cycles scored / without window |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["summary"]
        rm = fmt(s["test_per_cycle_capped"]["rmse"], 2)
        ex = r["excluded_test_cycles"]["total"]
        lines.append(
            f"| {r['dataset'].removeprefix('ncmapss-').upper()} | LightGBM "
            f"| {NCMAPSS_SETTING[r['setting'].split('-')[1]]} | {_inputs(r)} "
            f"| {fmt(s['oof_val_per_cycle_capped']['rmse'], 2)} | {rm} "
            f"| {fmt(s['test_per_cycle_capped']['score_mean'], 2)} "
            f"| {_ge6_cell(r, best)} "
            f"| {_cruise_cell(r)} "
            f"| {fmt(s['test_per_window_capped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_uncapped']['rmse'], 2)} "
            f"| {ex['n_scored']} / {ex['n_without_window']} |"
        )
    units = rows[0]["test_units"]
    lines += [
        "",
        "Per test unit (per-cycle RMSE, capped truth):",
        "",
        "| Setting | Inputs | " + " | ".join(f"unit {u}" for u in units) + " |",
        "|---|---|" + "---:|" * len(units),
    ]
    for r in rows:
        pu = r["summary"]["test_per_unit_per_cycle_capped"]
        cells = " | ".join(fmt(pu[str(u)]["rmse"], 2) if pu[str(u)] else "–" for u in units)
        lines.append(f"| {NCMAPSS_SETTING[r['setting'].split('-')[1]]} | {_inputs(r)} | {cells} |")
    r0 = rows[0]
    cfg = r0["config"]["data"]
    lines += [
        "",
        f"Mean ± sample std over seeds {', '.join(map(str, r0['seeds']))}. Per-cycle metrics "
        "(median of a cycle's window predictions) are primary; RMSE in cycles, lower is better; "
        "**bold** = best test RMSE on cycles ≥ 6, the like-for-like column (every run scores "
        "those cycles; residual runs cannot score cycles 1–5). "
        "Score = mean Saxena score (d = pred − true). "
        f"Truth capped at {cfg['cap']} unless marked uncapped. Windows: T = {cfg['window']} "
        f"model samples at downsample {cfg['downsample_factor']} (one sample every "
        f"{cfg['downsample_factor']} s), stride {cfg['stride']} for every split. "
        "Val = out-of-fold per-cycle RMSE on the calibration unit of each of the 6 rotation "
        "folds (4 train / 1 early-stopping / 1 calib unit); the test prediction is the mean of "
        "the 6 fold models. Residual models are trained and scored from cycle 6 (their "
        'baseline uses cycles 1–5); "W + X_s (from cycle 6)" is the control trained and '
        "scored from cycle 6 too, so it differs from the residual run in inputs only. "
        '"Cruise-scorable cycles" scores every run on exactly the test cycles the cruise-only '
        "run with the same inputs can score (no retraining), so full flight and cruise only "
        "compare like for like in that column.",
    ]
    return "\n".join(lines)


def render_ncmapss_comparability(results: list[Result]) -> str:
    """Secondary table: the same N-CMAPSS runs at caps other than the primary one."""
    rows = _ncmapss_runs(results, primary=False)
    if not rows:
        return "_No secondary-cap N-CMAPSS runs yet._"
    lines = [
        "| Subset | Cap | Setting | Inputs | Val RMSE (OOF) | **Test RMSE** "
        "| Test RMSE, cycles ≥ 6 | Test RMSE, cruise-scorable cycles (n) "
        "| Test RMSE per window | Test score (mean) |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["summary"]
        lines.append(
            f"| {r['dataset'].removeprefix('ncmapss-').upper()} | {r['config']['data']['cap']} "
            f"| {NCMAPSS_SETTING[r['setting'].split('-')[1]]} | {_inputs(r)} "
            f"| {fmt(s['oof_val_per_cycle_capped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_capped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_ge6_capped']['rmse'], 2)} | {_cruise_cell(r)} "
            f"| {fmt(s['test_per_window_capped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_capped']['score_mean'], 2)} |"
        )
    lines += [
        "",
        "Same protocol, windows, seeds and models as the primary table; only the cap changes "
        "(training targets and capped truth). Test RMSE is per cycle unless marked per window.",
    ]
    return "\n".join(lines)


def _find(results: list[Result], experiment: str) -> Result | None:
    return next((r for r in results if r["experiment"] == experiment), None)


def render_ncmapss_data(results: list[Result]) -> str:
    """Phase 2 data audits: Fc audit, caps, cruise mask, window coverage, extrapolation."""
    out: list[str] = []
    fc = _find(results, "ncmapss-ds02_data_fc-audit")
    if fc:
        per = fc["audit"]
        out.append(
            "**Flight classes (dev units).** "
            + "; ".join(
                f"{ds}: "
                + ", ".join(f"class {c}: {len(u)}" for c, u in a["dev_units_per_class"].items())
                for ds, a in per.items()
            )
            + f". Leave-one-flight-class-out will run on **{fc['lofco_dataset']}** "
            "(rule: every class needs ≥ 2 dev units)."
        )
    cap = _find(results, "ncmapss-pooled_data_cap-check")
    if cap:
        cb = cap.get("cruisebench", {})
        eta = cb.get("caps_by_eta", {})
        out += [
            "",
            "**RUL caps.** "
            + (
                f"CruiseBench commit `{cb['commit'][:10]}`. "
                if cb.get("reachable")
                else "CruiseBench not reachable. "
            )
            + f"Caps used: **{cap['cap_source']}** — {cap.get('cap_source_reason', '')}.",
            "",
            "| Subset | SPEC (η = 5 %) | CruiseBench η = 5 % | CruiseBench η = 0 % "
            "| hs-derived (dev min abnormal cycles) | Used |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        used = cap.get("caps_used") or {}
        for ds in cap["hs_derived"]["caps"]:
            out.append(
                f"| {ds} | {cap['spec_caps_eta5'][ds]} "
                f"| {eta.get('eta5', {}).get('caps', {}).get(ds, '–')} "
                f"| {eta.get('eta0', {}).get('caps', {}).get(ds, '–')} "
                f"| {cap['hs_derived']['caps'][ds]} | {used.get(ds, '–')} |"
            )
        mc = cap.get("mask_comparison")
        if mc:
            iou = mc["iou"]
            out += [
                "",
                f"**Cruise mask vs CruiseBench** ({mc['dataset']}, {mc['n_flights_compared']} "
                f"flights): per-flight IoU median {iou['median']:.3f}, mean {iou['mean']:.3f}, "
                f"10th percentile {iou['p10']:.3f}, min {iou['min']:.3f}; "
                f"{iou['share_ge_0.9']:.0%} of flights ≥ 0.9. Flights with a cruise run: "
                f"ours {mc['accepted_ours']}, CruiseBench {mc['accepted_cruisebench']}. "
                f"Mean run length where both accept: ours {mc['mean_run_length_ours'] / 60:.0f} "
                f"min, CruiseBench {mc['mean_run_length_cruisebench'] / 60:.0f} min.",
            ]
    cov = _find(results, "ncmapss-ds02_data_window-coverage")
    if cov:
        grid = [g for g in cov["grid"] if g["min_cycle"] == 1]
        ts = sorted({g["window"] for g in grid})
        out += [
            "",
            "**Cycles with ≥ 1 window** (DS02 dev, all cycles). "
            f"Rule: {cov['rule']} → **T = {cov['chosen_window_ds10']}**.",
            "",
            "| Setting | Downsample | " + " | ".join(f"T = {t}" for t in ts) + " |",
            "|---|---:|" + "---:|" * len(ts),
        ]
        for setting in ("full_flight", "cruise_only"):
            for k in sorted({g["downsample"] for g in grid}):
                cells = []
                for t in ts:
                    g = next(
                        x
                        for x in grid
                        if x["setting"] == setting and x["downsample"] == k and x["window"] == t
                    )
                    cells.append(f"{g['fraction']:.1%}")
                out.append(f"| {setting} | {k} | " + " | ".join(cells) + " |")
    br = _find(results, "ncmapss-ds02_data_baseline-residuals")
    if br:
        parts = []
        for split in ("dev", "test"):
            us = br["splits"][split]["units"]
            parts.append(
                f"{split}: "
                + ", ".join(f"{u} {v['w_extrapolation_share']:.1%}" for u, v in us.items())
            )
        out += [
            "",
            "**W-extrapolation share** (rows after cycle 5 whose flight descriptors leave the "
            "range seen in the engine's own cycles 1–5; the risk of the healthy baseline): "
            + "; ".join(parts)
            + ".",
        ]
    return "\n".join(out) if out else "_No N-CMAPSS data audits yet._"


# --- N-CMAPSS (Phase 3) --------------------------------------------------------------------

MODEL_LABEL = {"lgbm": "LightGBM", "tcn": "TCN", "tsmixer": "TSMixer", "transformer": "Transformer"}
NET_FAMILIES = ("tcn", "tsmixer", "transformer")
RANKING = "ncmapss-ds02_data_model-ranking-cap48-ds10"
#: A family whose fits ran the whole epoch budget this often is flagged as possibly undertrained.
MAX_EPOCH_FLAG = 0.25


def _parts(r: Result) -> list[str]:
    return str(r["setting"]).split("-")


def _grid_runs(results: list[Result], cap: int = 48, ds: str = "ds10") -> list[Result]:
    """DS02 rotation runs with residual inputs at ``cap`` and ``ds`` (the Phase 3 grid)."""
    out = []
    for r in results:
        if r["dataset"] != "ncmapss-ds02" or r["model"] == "data" or "summary" not in r:
            continue
        p = _parts(r)
        if (
            len(p) < 5
            or p[2] != "res"
            or f"cap{cap}" not in p
            or ds not in p
            or "-lam" in r["setting"]
        ):
            continue
        out.append(r)
    fam = {m: i for i, m in enumerate(("lgbm", *NET_FAMILIES))}
    return sorted(out, key=lambda r: (fam.get(r["model"], 9), _parts(r)[0], _parts(r)[1] != "full"))


def _task(r: Result) -> str:
    return "multi-task" if _parts(r)[0] == "multi" else "single-task"


def _epochs_cell(r: Result) -> str:
    """Median epochs run and the share of fits that used the whole budget (nets only)."""
    fits = [s["fit"] for s in r["per_seed"]]
    if "epochs_run" not in fits[0]:
        its = sorted(i for f in fits for i in f["best_iterations"])
        return f"{its[len(its) // 2]} rounds"
    eps = sorted(e for f in fits for e in f["epochs_run"])
    hit = r["summary"]["share_fits_hit_max_epochs"]
    return f"{eps[len(eps) // 2]} ({hit:.0%})"


def _rank_of(results: list[Result]) -> dict[str, int]:
    rk = _find(results, RANKING)
    return {} if rk is None else {x["experiment"]: int(x["rank"]) for x in rk["ranking"]}


def render_ncmapss_grid(results: list[Result]) -> str:
    """Phase 3 grid on DS02 (ds10, cap 48, residual inputs): every model, task and setting."""
    rows = _grid_runs(results)
    rows = [r for r in rows if "oof_val_per_cycle_ge6_capped" in r["summary"]]
    if not rows:
        return "_No Phase 3 grid results yet. Run `scripts/run_ncmapss_grid.py`._"
    best = _best_ge6(rows)
    ranks = _rank_of(results)
    lines = [
        "| Model | Task | Setting | Params | Val RMSE (OOF, cycles ≥ 6) | Rank | "
        "**Test RMSE, cycles ≥ 6** | Test RMSE, cruise-scorable cycles (n) | "
        "Test RMSE per window | Test RMSE uncapped | Test score (mean) | Epochs (hit max) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        s = r["summary"]
        lines.append(
            f"| {MODEL_LABEL[r['model']]} | {_task(r)} | {NCMAPSS_SETTING[_parts(r)[1]]} "
            f"| {r['per_seed'][0]['n_params']:,} "
            f"| {fmt(s['oof_val_per_cycle_ge6_capped']['rmse'], 2)} "
            f"| {ranks.get(r['experiment'], '–')} | {_ge6_cell(r, best)} | {_cruise_cell(r)} "
            f"| {fmt(s['test_per_window_capped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_uncapped']['rmse'], 2)} "
            f"| {fmt(s['test_per_cycle_capped']['score_mean'], 2)} | {_epochs_cell(r)} |"
        )
    units = rows[0]["test_units"]
    lines += [
        "",
        "Per test unit (per-cycle RMSE, cycles ≥ 6 for every run here, capped truth):",
        "",
        "| Model | Task | Setting | " + " | ".join(f"unit {u}" for u in units) + " |",
        "|---|---|---|" + "---:|" * len(units),
    ]
    for r in rows:
        pu = r["summary"]["test_per_unit_per_cycle_capped"]
        cells = " | ".join(fmt(pu[str(u)]["rmse"], 2) if pu[str(u)] else "–" for u in units)
        lines.append(
            f"| {MODEL_LABEL[r['model']]} | {_task(r)} | {NCMAPSS_SETTING[_parts(r)[1]]} "
            f"| {cells} |"
        )
    budget = next((r.get("train_budget") for r in rows if r.get("train_budget")), None)
    lines += [
        "",
        f"Mean ± sample std over seeds {', '.join(map(str, rows[0]['seeds']))}; DS02 test "
        "units 11, 14, 15; inputs W + X_s + residuals, trained and scored from cycle 6; truth "
        "capped at 48; T = 64 at downsample 10, stride 10 for every split. **Bold** = best "
        "test RMSE on cycles ≥ 6. Rank = position in the frozen ranking by out-of-fold "
        "validation RMSE (never test). Params: trainable weights (nets) or leaves summed over "
        "the 6 fold models (LightGBM). Epochs: median epochs run over all fits and the share "
        "of fits that never early-stopped (LightGBM: median best boosting round).",
    ]
    if budget:
        lines[-1] += (
            f" Net budget, identical for every net: {budget['max_epochs']} epochs × "
            f"{budget['steps_per_epoch']} steps × batch {budget['batch_size']}, AdamW lr "
            f"{budget['lr']:g}, cosine with warmup, early stopping (patience "
            f"{budget['patience']}) on the validation unit's per-cycle RMSE."
        )
    return "\n".join(lines)


def render_ncmapss_ranking(results: list[Result]) -> str:
    """The frozen OOF ranking, the Kaggle picks and the multi-task lambda sweep."""
    rk = _find(results, RANKING)
    if rk is None:
        return "_Ranking not frozen yet (`scripts/rank_models.py`)._"
    lines = [
        "| Rank | Model | Task | Setting | Val RMSE (OOF, cycles ≥ 6) | per seed |",
        "|---:|---|---|---|---:|---|",
    ]
    for x in rk["ranking"]:
        seeds = ", ".join(f"{v:.2f}" for v in x["oof_rmse_ge6_per_seed"])
        task = "multi-task" if x["task"] == "multi" else "single-task"
        lines.append(
            f"| {x['rank']} | {MODEL_LABEL[x['family']]} | {task} "
            f"| {NCMAPSS_SETTING[x['setting']]} "
            f"| {x['oof_rmse_ge6_mean']:.2f} ± {x['oof_rmse_ge6_std']:.2f} | {seeds} |"
        )
    picks = ", ".join(f"`{p}`" for p in rk["kaggle_picks"])
    lines += [
        "",
        "Cruise-only configs are ranked on the cycles they can score (400 of 416 dev cycles; "
        "141 of 187 test cycles); full-flight configs on all of them. Re-scoring full-flight "
        "out-of-fold predictions on the cruise-scorable cycles changes no rank among the picks "
        "(review check, not a script output).",
        "",
        f"Kaggle full-resolution picks (best config of the two best neural families): {picks}. "
        'This deviates from SPEC §12\'s "top 2 models": LightGBM is not a GPU candidate, and two '
        "configs of one family would not test H12 across architectures. The rule was committed "
        "in `e3b631d`, before training.",
    ]
    if rk["lgbm_in_overall_top2"]:
        lines[-1] += (
            " **LightGBM ranks in the overall top 2**; it stays at downsample 10 and is not "
            "rerun at full resolution."
        )
    else:
        lines[-1] += " LightGBM is not in the overall top 2."
    sweeps = [
        r
        for r in results
        if r["dataset"] == "ncmapss-ds02" and r["setting"].startswith("lambda-sweep")
    ]
    if sweeps:
        lines += [
            "",
            "Multi-task λ (λ_hs = λ_theta), picked on the folds' validation units, seed 0, "
            "full flight. Values are each fold's best-epoch per-cycle RMSE on its early-stopping "
            "unit, averaged over folds: optimistic by construction and not comparable with the "
            "out-of-fold RMSE above. Every dev unit is a validation unit in one fold, so λ was "
            "chosen on the same 6 engines whose calibration-unit predictions form the ranking "
            "(different predictions, same engines): multi-task out-of-fold numbers are not "
            "nested with respect to λ. The grid was {0.1, 1}, and 0.1 is at its edge.",
            "",
            "| Model | "
            + " | ".join(f"λ = {c['lambda']:g}" for c in sweeps[0]["candidates"])
            + " | Chosen |",
            "|---|" + "---:|" * (len(sweeps[0]["candidates"]) + 1),
        ]
        for r in sorted(sweeps, key=lambda r: NET_FAMILIES.index(r["model"])):
            cells = " | ".join(f"{c['val_unit_per_cycle_rmse_mean']:.2f}" for c in r["candidates"])
            lines.append(f"| {MODEL_LABEL[r['model']]} | {cells} | {r['chosen_lambda']:g} |")
    return "\n".join(lines)


def render_ncmapss_budget(results: list[Result]) -> str:
    """Per net family: share of fits that used the whole epoch budget (undertraining flag)."""
    nets = [
        r
        for r in results
        if r["model"] in NET_FAMILIES
        and "summary" in r
        and "per_seed" in r
        and r["per_seed"]
        and "hit_max_epochs" in r["per_seed"][0].get("fit", {})
    ]
    if not nets:
        return "_No neural-net results yet._"
    lines = [
        "| Model | Experiments | Fits | Fits that hit the epoch cap | Flag |",
        "|---|---:|---:|---:|---|",
    ]
    for fam in NET_FAMILIES:
        rs = [r for r in nets if r["model"] == fam]
        hits = [h for r in rs for s in r["per_seed"] for h in s["fit"]["hit_max_epochs"]]
        if not hits:
            continue
        share = sum(hits) / len(hits)
        flag = "**possible undertraining**" if share > MAX_EPOCH_FLAG else "–"
        lines.append(
            f"| {MODEL_LABEL[fam]} | {len(rs)} | {len(hits)} | {sum(hits)} ({share:.0%}) | {flag} |"
        )
    lines += [
        "",
        "Counted over every evaluated net experiment (DS02 grid, cap-34 reruns, DS03 LOFCO, "
        "Kaggle downsample-1 runs). "
        f"Flag: more than {MAX_EPOCH_FLAG:.0%} of a family's fits ran all epochs without early "
        "stopping. The budget was fixed before any Phase 3 test evaluation and was not changed "
        "after.",
    ]
    return "\n".join(lines)


def render_ncmapss_lofco(results: list[Result]) -> str:
    """Leave-one-flight-class-out on DS03 dev units vs the in-distribution rotation."""
    rows = [
        r for r in results if r["dataset"] == "ncmapss-ds03" and r["setting"].startswith("lofco")
    ]
    if not rows:
        return "_No leave-one-flight-class-out results yet._"
    order = {m: i for i, m in enumerate(("lgbm", *NET_FAMILIES))}
    rows.sort(key=lambda r: (order[r["model"]], _parts(r)[1]))
    lines = [
        "| Model | Task | Setting | Held-out class (units) | LOFCO RMSE | In-distribution "
        "RMSE | Gap | Train units LOFCO / in-dist. | Cycles |",
        "|---|---|---|---|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        p = _parts(r)
        task = "multi-task" if p[1] == "multi" else "single-task"
        for k, v in sorted(r["summary"]["per_class"].items()):
            units = ", ".join(map(str, v["held_out_units"]))
            lines.append(
                f"| {MODEL_LABEL[r['model']]} | {task} | {NCMAPSS_SETTING[p[2]]} "
                f"| {k} ({units}) | {fmt(v['lofco_rmse'], 2)} | {fmt(v['indist_rmse'], 2)} "
                f"| {fmt(v['gap_rmse'], 2)} | {v['n_lofco_train_units']} / "
                f"{v['n_indist_train_units']} | {v['n_cycles']} |"
            )
    lines += [
        "",
        "DS03 dev units only (no official test unit is read); cap 36; per-cycle RMSE on cycles "
        "≥ 6, capped truth; mean ± sample std over seeds 0, 1, 2. LOFCO: the held-out class's "
        "units are predicted by the mean of 3 models trained on the other classes (each "
        "early-stopping on a different training-class unit). In-distribution: the same units' "
        "out-of-fold predictions from the standard 9-fold unit rotation, whose models saw the "
        "class. Gap = LOFCO − in-distribution. Not like for like: LOFCO models train on fewer "
        "units, but LOFCO predictions average 3 models while the in-distribution reference uses "
        "one. The cap (36) comes from all DS03 dev units' hs, including held-out class 1 (it "
        "would be 37 from the training classes alone, for both LOFCO and the reference).",
    ]
    return "\n".join(lines)


def render_ncmapss_secondary(results: list[Result]) -> str:
    """Cap-34 reruns of the ranked neural picks, next to their cap-48 numbers."""
    rows = [r for r in _grid_runs(results, cap=34) if r["model"] in NET_FAMILIES]
    if not rows:
        return "_No cap-34 neural reruns yet._"
    by48 = {r["experiment"]: r for r in _grid_runs(results, cap=48)}
    lines = [
        "| Model | Task | Setting | Cap | Val RMSE (OOF, cycles ≥ 6) | Test RMSE, cycles ≥ 6 "
        "| Test RMSE per window |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        for rr in (by48.get(r["experiment"].replace("-cap34-", "-cap48-")), r):
            if rr is None:
                continue
            s = rr["summary"]
            lines.append(
                f"| {MODEL_LABEL[rr['model']]} | {_task(rr)} | {NCMAPSS_SETTING[_parts(rr)[1]]} "
                f"| {rr['config']['data']['cap']} "
                f"| {fmt(s['oof_val_per_cycle_ge6_capped']['rmse'], 2)} "
                f"| {fmt(s['test_per_cycle_ge6_capped']['rmse'], 2)} "
                f"| {fmt(s['test_per_window_capped']['rmse'], 2)} |"
            )
    lines += [
        "",
        "Compare rows only at the same cap: the capped truth differs (LightGBM at cap 34 is in "
        "the secondary table above).",
    ]
    return "\n".join(lines)


def render_ncmapss_fullres(results: list[Result]) -> str:
    """Full-resolution (downsample 1) reruns of the Kaggle picks, or pending."""
    rk = _find(results, RANKING)
    if rk is None:
        return "_Pending: the ranking is not frozen yet._"
    lines = [
        "| Experiment | Test RMSE, cycles ≥ 6 (ds1) | Same config at ds10 |",
        "|---|---:|---:|",
    ]
    for stem in rk["kaggle_picks"]:
        r1 = _find(results, stem.replace("-ds10", "-ds1"))
        r10 = _find(results, stem)
        c10 = fmt(r10["summary"]["test_per_cycle_ge6_capped"]["rmse"], 2) if r10 else "–"
        c1 = (
            fmt(r1["summary"]["test_per_cycle_ge6_capped"]["rmse"], 2)
            if r1
            else "pending (run `scripts/kaggle_train.sh`)"
        )
        lines.append(f"| `{stem.replace('-ds10', '-ds1')}` | {c1} | {c10} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Phase 4
CONFORMAL_SETTINGS: dict[str, str] = {
    "cmapss-fd002_lgbm_cqr-cap125-a10": "C-MAPSS FD002",
    "cmapss-fd004_lgbm_cqr-cap125-a10": "C-MAPSS FD004",
    "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10": "N-CMAPSS pooled DS01–07",
}
CONFORMAL_DS02 = "ncmapss-ds02_lgbm_cqr-single-full-res-cap48-ds10-a10"
MCDROPOUT_DS02 = "ncmapss-ds02_tcn_mcdropout-multi-full-res-cap48-ds10-a10"
ATTRIBUTIONS = {
    "ncmapss-ds02_lgbm_shap-attr": "LightGBM TreeSHAP",
    "ncmapss-ds02_tcn_ig-attr": "TCN integrated gradients",
}
METHOD_LABEL = {
    "cqr_unit": "CQR, unit-level (one cycle per engine)",
    "cqr_split": "CQR, naive window-level",
    "cqr_cycle": "CQR, cycle-level (diagnostic)",
    "qr_uncal": "Quantile LightGBM, uncalibrated",
    "ens_uncal": "Fold ensemble ± z·std, uncalibrated",
    "mc_dropout": "MC dropout (p = 0.1), uncalibrated",
    "ens_all_uncal": "Deep ensemble, 18 fold × seed members, uncalibrated",
}
PENDING = "_Pending: run `scripts/run_conformal.py --stage evaluate`._"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def _pct_pm(stat: dict[str, Any] | None) -> str:
    if stat is None or stat.get("mean") is None:
        return "—"
    if stat.get("std_seeds") is None:  # a single interval over all seeds
        return f"{100 * stat['mean']:.1f}"
    return f"{100 * stat['mean']:.1f} ± {100 * stat['std_seeds']:.1f}"


def _draws(stat: dict[str, Any], method: str) -> str:
    """Std over the one-cycle-per-engine draws (cqr_unit only), in points."""
    if method != "cqr_unit" or stat.get("std_draws") is None:
        return "—"
    return f"{100 * stat['std_draws']:.1f}"


def _ds02_caveat(results: list[Result]) -> list[str]:
    """The SPEC §6 DS02 caveat, verbatim from the DS02 results JSON, as a quote block."""
    r = _find(results, CONFORMAL_DS02) or _find(results, MCDROPOUT_DS02)
    return [] if r is None else [f"> **DS02 caveat.** {r['caveat']}", ""]


def _a10(r: Result, method: str) -> dict[str, Any] | None:
    s = r["summary"].get(method)
    return None if s is None else s.get(f"{float(r['alpha']):.2f}")


def render_conformal(results: list[Result]) -> str:
    """Headline: interval coverage on held-out engines at alpha = 0.10 (SPEC §6)."""
    rows = [(lbl, _find(results, stem)) for stem, lbl in CONFORMAL_SETTINGS.items()]
    if not any(r for _, r in rows):
        return PENDING
    out = [
        "| Setting | Method | Cal. engines | α_lo / α_hi | Coverage % (capped) "
        "| Std over draws (pts) | 95% unit-bootstrap CI | Below lower % | Above upper % "
        "| Mean width (cycles) | Coverage % (uncapped) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in rows:
        if r is None:
            out.append(f"| {lbl} | — | | | pending | | | | | | |")
            continue
        for m in ("cqr_unit", "cqr_split", "cqr_cycle", "qr_uncal", "ens_uncal", "mc_dropout"):
            s = _a10(r, m)
            if s is None:
                if m == "mc_dropout":
                    out.append(
                        f"| {lbl} | {METHOD_LABEL[m]} | | | not run (no net trained in this "
                        "setting) | | | | | | |"
                    )
                continue
            ci = s["bootstrap_ci_coverage"]
            out.append(
                f"| {lbl} | {METHOD_LABEL[m]} | {r['n_cal_units']} "
                f"| {s['alpha_lo']:g} / {s['alpha_hi']:g} | {_pct_pm(s['coverage'])} "
                f"| {_draws(s['coverage'], m)} "
                f"| {_pct(ci['lo'])}–{_pct(ci['hi'])} | {_pct_pm(s['lower_violation'])} "
                f"| {_pct_pm(s['upper_violation'])} | {s['mean_width']['mean']:.1f} "
                f"| {_pct_pm(s['coverage_uncapped'])} |"
            )
    out += [
        "",
        "Coverage gap between naive and unit-level calibration (percentage points, positive = "
        "the naive interval covers more), and cqr_unit coverage across the α grid:",
        "",
        "| Setting | Split − unit | Cycle − unit | cqr_unit @ α=0.05 | @ α=0.10 | @ α=0.20 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in rows:
        if r is None:
            continue
        u, sp, cy = (_a10(r, m) for m in ("cqr_unit", "cqr_split", "cqr_cycle"))

        def gap(a: dict[str, Any] | None, b: dict[str, Any] | None) -> str:
            if a is None or b is None:
                return "n/a (window = cycle)"
            return f"{100 * (a['coverage']['mean'] - b['coverage']['mean']):+.1f}"

        grid = [r["summary"]["cqr_unit"].get(k) for k in ("0.05", "0.10", "0.20")]
        cells = [_pct_pm(g["coverage"]) if g else "—" for g in grid]
        out.append(f"| {lbl} | {gap(sp, u)} | {gap(cy, u)} | " + " | ".join(cells) + " |")
    out += [
        "",
        "Mean ± std over 3 seeds (the ± is seed-to-seed). cqr_unit also averages 20 random "
        "one-cycle-per-engine calibration draws per seed; their spread is the 'Std over draws' "
        "column (std over the 20 draws, averaged over seeds; the other methods have one "
        "calibration set). C-MAPSS: last cycle of each of the test engines; N-CMAPSS: every "
        "test cycle ≥ 6. The bootstrap resamples test engines.",
    ]
    return "\n".join(out)


def render_conformal_buckets(results: list[Result]) -> str:
    """Conditional coverage by true-RUL bucket (H16)."""
    rows = [(lbl, _find(results, stem)) for stem, lbl in CONFORMAL_SETTINGS.items()]
    rows.append(("N-CMAPSS DS02 (illustrative)", _find(results, CONFORMAL_DS02)))
    rows.append(("N-CMAPSS DS02 TCN (illustrative)", _find(results, MCDROPOUT_DS02)))
    if not any(r for _, r in rows):
        return PENDING
    out = _ds02_caveat(results) + [
        "| Setting | Method | RUL 0–10: coverage % (n) | RUL 10–30 | RUL 30+ |",
        "|---|---|---:|---:|---:|",
    ]
    for lbl, r in rows:
        if r is None:
            continue
        for m in ("cqr_unit", "cqr_split", "mc_dropout"):
            s = _a10(r, m)
            if s is None:
                continue
            cells = []
            for b in ("0-10", "10-30", "30+"):
                v = s["buckets"].get(b, {})
                cov = v.get("coverage")
                ok = cov is not None and cov == cov
                cells.append(f"{_pct(cov) if ok else '—'} ({v.get('n', 0)})")
            out.append(f"| {lbl} | {METHOD_LABEL[m]} | " + " | ".join(cells) + " |")
    out += ["", "Buckets use the uncapped true RUL; coverage is of the capped truth."]
    return "\n".join(out)


def render_conformal_ds02(results: list[Result]) -> str:
    """DS02 (6 dev engines, 3 test engines): window-level intervals, illustrative only."""
    lg, tc = _find(results, CONFORMAL_DS02), _find(results, MCDROPOUT_DS02)
    if lg is None and tc is None:
        return PENDING
    caveat = (lg or tc or {})["caveat"]
    out = [
        f"> **Caveat.** {caveat}",
        "",
        "| Model | Method | α_lo / α_hi | Coverage % (capped) | Below lower % | Above upper % "
        "| Mean width (cycles) | Median RMSE (capped) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, r, methods in (
        ("LightGBM (quantile)", lg, ("cqr_split", "qr_uncal", "ens_uncal")),
        ("TCN multi-task (Phase 3)", tc, ("mc_dropout", "ens_uncal", "ens_all_uncal")),
    ):
        if r is None:
            out.append(f"| {model} | pending | | | | | | |")
            continue
        for m in methods:
            s = _a10(r, m)
            if s is None:
                continue
            out.append(
                f"| {model} | {METHOD_LABEL[m]} | {s['alpha_lo']:g} / {s['alpha_hi']:g} "
                f"| {_pct_pm(s['coverage'])} | {_pct_pm(s['lower_violation'])} "
                f"| {_pct_pm(s['upper_violation'])} | {s['mean_width']['mean']:.1f} "
                f"| {s['point_median_rmse_capped']:.2f} |"
            )
    out += [
        "",
        "Every test cycle ≥ 6 of units 11, 14, 15; mean ± std over 3 seeds (the 18-member "
        "ensemble is one interval over all seeds, so it has no std).",
    ]
    return "\n".join(out)


def render_attributions(results: list[Result]) -> str:
    """DS02 residual-sensor attributions per test unit (H18)."""
    found = [(lbl, _find(results, stem)) for stem, lbl in ATTRIBUTIONS.items()]
    if not any(r for _, r in found):
        return "_Pending: run `scripts/run_conformal.py --stage explain`._"
    out = [
        "| Model | Test unit | Top residual sensors (share %) | Turbine group T48+T50+P50 % "
        "| Top component | H18 holds |",
        "|---|---:|---|---:|---|---|",
    ]
    for lbl, r in found:
        if r is None:
            out.append(f"| {lbl} | pending | | | | |")
            continue
        sh = r["test"]["residual_sensor_shares"]
        comp = r["test"]["component_shares"]
        for u, h in r["test"]["h18"]["per_unit"].items():
            top = ", ".join(f"{s} {100 * sh[u][s]['mean']:.0f}" for s in h["ranking"][:3])
            c = max(comp[u], key=comp[u].get)
            ok = "yes" if h["top_is_turbine"] and h["turbine_share_above_chance"] else "no"
            out.append(
                f"| {lbl} | {u} | {top} | {100 * h['turbine_share']:.0f} "
                f"| {c} ({100 * comp[u][c]:.0f}%) | {ok} |"
            )
    out += [
        "",
        "Shares among the 14 residual channels (chance 1/14 ≈ 7% per sensor, 21% for the "
        "turbine group); mean over 3 seeds of the fold-ensemble attribution.",
    ]
    return "\n".join(out)


def render_conformal_glance(results: list[Result]) -> str:
    """One-line-per-setting coverage summary for Results at a glance."""
    rows = [(lbl, _find(results, stem)) for stem, lbl in CONFORMAL_SETTINGS.items()]
    if not any(r for _, r in rows):
        return PENDING
    out = [
        "| Setting (target 90%) | Unit-level CQR | Naive window-level CQR | Uncalibrated QR "
        "| Uncalibrated fold ensemble |",
        "|---|---:|---:|---:|---:|",
    ]
    for lbl, r in rows:
        if r is None:
            continue
        cells = [
            _pct_pm(s["coverage"]) if (s := _a10(r, m)) else "—"
            for m in ("cqr_unit", "cqr_split", "qr_uncal", "ens_uncal")
        ]
        out.append(f"| {lbl} | " + " | ".join(cells) + " |")
    out += [
        "",
        "Coverage % of the capped truth on held-out test engines, mean ± seed-to-seed std over "
        "3 seeds; the unit-level spread over calibration draws is in the Phase 4 table.",
    ]
    return "\n".join(out)


DIAG = {
    "cmapss-fd002_lgbm_cqr-diag-a10": "C-MAPSS FD002",
    "cmapss-fd004_lgbm_cqr-diag-a10": "C-MAPSS FD004",
    "ncmapss-pooled_lgbm_cqr-diag-a10": "N-CMAPSS pooled DS01–07",
    "ncmapss-ds02_lgbm_cqr-diag-a10": "N-CMAPSS DS02 (illustrative)",
}


def render_conformal_diag(results: list[Result]) -> str:
    """Post-hoc: the point mass of the capped target at the cap vs the upper-tail budget."""
    rows = [(lbl, _find(results, stem)) for stem, lbl in DIAG.items()]
    if not any(r for _, r in rows):
        return "_Pending: run `scripts/phase4_diagnostics.py`._"
    out = _ds02_caveat(results) + [
        "| Setting | Method | α_lo / α_hi | Rows with true RUL at the cap: dev / test % "
        "| Upper bound at the cap: test % | Above upper: dev / test % "
        "| Below lower: dev / test % |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in rows:
        if r is None:
            continue
        cap = r["share_rows_at_cap"]
        for m in ("cqr_unit", "cqr_split", "cqr_cycle"):
            s = r["summary"].get(m)
            if not s:
                continue
            d, t = s["dev_oof"], s["test"]
            out.append(
                f"| {lbl} | {METHOD_LABEL[m]} | {r['alpha_lo']:g} / {r['alpha_hi']:g} "
                f"| {_pct(cap['dev_oof'])} / {_pct(cap['test'])} "
                f"| {_pct(t['share_upper_bound_at_or_above_cap'])} "
                f"| {_pct(d['upper_violation'])} / {_pct(t['upper_violation'])} "
                f"| {_pct(d['lower_violation'])} / {_pct(t['lower_violation'])} |"
            )
    caps = []
    for lbl, r in rows:
        if r is None or "boosting_rounds" not in r:
            continue
        br = r["boosting_rounds"]
        hit = ", ".join(f"q{lv} {n}" for lv, n in br["hit_cap_per_level"].items())
        few = ", ".join(f"q{lv} {n}" for lv, n in br.get("fewest_rounds_per_level", {}).items())
        caps.append(f"{lbl}: {hit} of {br['fits_per_level']} fold fits (fewest rounds: {few})")
    if caps:
        out += [
            "",
            "Quantile boosters that ran into the round cap (budget flag; best iteration within "
            "the last early-stopping window): " + "; ".join(caps) + ".",
        ]
    out += [
        "",
        "Post hoc (`scripts/phase4_diagnostics.py`, written after the first test results; "
        "not pre-registered). α = 0.10, mean over seeds (and draws). Dev rows: every dev "
        "cycle, out-of-fold model, leave-unit-out calibration.",
    ]
    return "\n".join(out)


SUPERSEDED = {
    "cmapss-fd002_lgbm_cqr-cap125-a10": ("C-MAPSS FD002", "cmapss-fd002_lgbm_cqr-diag-a10"),
    "cmapss-fd004_lgbm_cqr-cap125-a10": ("C-MAPSS FD004", "cmapss-fd004_lgbm_cqr-diag-a10"),
    CONFORMAL_DS02: ("N-CMAPSS DS02 (illustrative)", "ncmapss-ds02_lgbm_cqr-diag-a10"),
}


def render_conformal_superseded(results: list[Result], superseded: list[Result]) -> str:
    """Bug note: the first (superseded) fits next to the corrected ones, same α = 0.10."""
    if not superseded:
        return "_No superseded Phase 4 results._"
    out = _ds02_caveat(results) + [
        "| Setting | Method | Coverage %: first fit → corrected | Below lower % | Above upper % "
        "| Mean width (cycles) | Upper bound at the cap, test % | Fewest rounds, upper booster |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stem, (lbl, diag) in SUPERSEDED.items():
        old, new = _find(superseded, stem), _find(results, stem)
        dold, dnew = _find(superseded, diag), _find(results, diag)
        if old is None:
            continue
        up = f"{old['quantile_levels'][2]:g}"  # the upper quantile level
        for m in ("cqr_unit", "cqr_split", "qr_uncal"):
            so = _a10(old, m)
            if so is None:
                continue
            sn = _a10(new, m) if new else None

            def pair(key: str, so: dict[str, Any] = so, sn: dict[str, Any] | None = sn) -> str:
                return f"{_pct_pm(so[key])} → {_pct_pm(sn[key]) if sn else 'pending'}"

            def at_cap(d: Result | None, m: str = m) -> str:
                t = (d or {}).get("summary", {}).get(m, {}).get("test")
                return _pct(t["share_upper_bound_at_or_above_cap"]) if t else "—"

            def rounds(d: Result | None, up: str = up) -> str:
                f = (d or {}).get("boosting_rounds", {}).get("fewest_rounds_per_level", {})
                return str(f.get(up, "—"))

            wn = f"{sn['mean_width']['mean']:.1f}" if sn else "pending"
            out.append(
                f"| {lbl} | {METHOD_LABEL[m]} | {pair('coverage')} | {pair('lower_violation')} "
                f"| {pair('upper_violation')} | {so['mean_width']['mean']:.1f} → {wn} "
                f"| {at_cap(dold)} → {at_cap(dnew)} | {rounds(dold)} → {rounds(dnew)} |"
            )
    out += [
        "",
        "First fit: `reports/results/superseded/` (LightGBM's default `boost_from_average=True`). "
        "Corrected: the same configs and seeds refit with `boost_from_average=False` for the "
        "quantile boosters only. α = 0.10, mean ± seed std; diagnostics from "
        "`scripts/phase4_diagnostics.py` (post hoc).",
    ]
    return "\n".join(out)


# --- Phase 5: maintenance policies ----------------------------------------------------------

POLICY_PENDING = "_Pending: run `uv run python scripts/run_policy.py --stage simulate`._"
POLICY_LABELS: dict[str, str] = {
    "fixed_subset": "Fixed interval, T* per subset",
    "fixed_pooled": "Fixed interval, pooled T*",
    "point": "Point threshold, OOF-tuned margin",
    "conformal_a05": "Conformal lower bound, α = 0.05",
    "conformal_a10": "**Conformal lower bound, α = 0.10**",
    "conformal_a20": "Conformal lower bound, α = 0.20",
    "conformal_alpha_star": "Conformal lower bound, α* chosen on dev OOF",
    "oracle": "Oracle (removal exactly at t_fail)",
}
POLICY_SETTINGS = {"ncmapss-pooled": "N-CMAPSS pooled DS01–07", "ncmapss-ds02": "N-CMAPSS DS02"}


def is_policy(r: Result) -> bool:
    """True for Phase 5 documents (simulations, diagnostics); only policy tables read them."""
    return str(r.get("protocol", "")).startswith("policy")


def _setting_doc(results: list[Result], prefix: str) -> Result | None:
    """The one document whose setting starts with ``prefix``, or None."""
    docs = [r for r in results if str(r.get("setting", "")).startswith(prefix)]
    return docs[0] if docs else None


def _policy_docs(results: list[Result], dataset: str) -> list[Result]:
    """Simulation documents of one dataset, by increasing C_f/C_p."""
    docs = [r for r in results if is_policy(r) and r["dataset"] == dataset and "results" in r]
    return sorted(docs, key=lambda r: float(r["assumptions"]["cost_ratio"]))


def _num(stat: dict[str, Any], digits: int, scale: float = 1.0) -> str:
    m, s = stat.get("mean"), stat.get("std_seeds")
    if m is None:
        return "—"
    return f"{scale * m:.{digits}f} ± {scale * (s or 0.0):.{digits}f}"


def _ci(ci: dict[str, Any] | None, digits: int, scale: float = 1.0) -> str:
    if not ci or ci.get("lo") is None:
        return "—"
    return f"{scale * ci['lo']:.{digits}f}–{scale * ci['hi']:.{digits}f}"


def _saving(sv: dict[str, Any] | None, key: str = "pct_of_base") -> str:
    if not sv or sv[key].get("estimate") is None:
        return "—"
    s = sv[key]
    return f"{s['estimate']:.1f} ({_ci(s, 1)})"


def _ratio(r: Result) -> str:
    return f"{float(r['assumptions']['cost_ratio']):g}"


POLICY_CHECK = "ncmapss-pooled_lgbm_policy-interval-check"


def render_policy_check(results: list[Result]) -> str:
    """The alpha-grid interval verification (dev recomputation, test consistency)."""
    r = _find(results, POLICY_CHECK)
    if r is None:
        return "_Pending: run `uv run python scripts/run_policy.py --stage check`._"
    out = [
        "| Setting | Method | Seeds passed | Dev OOF rows recomputed | Max abs. difference "
        "(cycles) | Test rows with bounds not monotone in α | Max coverage difference vs "
        "Phase 4 JSON |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds, b in r["settings"].items():
        ps = b["per_seed"]
        rows = sum(int(s["dev"]["rows_compared"]) for s in ps)
        diff = max(float(s["dev"]["max_abs_diff"]) for s in ps)
        mono = sum(
            int(s["test"]["rows_lower_bound_decreasing_in_alpha"])
            + int(s["test"]["rows_upper_bound_increasing_in_alpha"])
            for s in ps
        )
        cov = max(float(s["test"]["max_coverage_diff_vs_phase4_json"]) for s in ps)
        n_ok = sum(bool(s["passed"]) for s in ps)
        out.append(
            f"| {POLICY_SETTINGS.get(ds, ds)} | `{b['method']}` | {n_ok} of {len(ps)} | {rows:,} "
            f"| {diff:.1e} | {mono} | {cov:.1e} |"
        )
    out += [
        "",
        f"Overall: {'passed' if r['passed'] else 'FAILED'}. Every α ∈ {{0.05, 0.10, 0.20}} and "
        "every calibration draw; dev bounds recomputed from `oof_per_window.npz` (saved OOF "
        "quantiles and scores), test bounds checked, not re-predicted.",
    ]
    return "\n".join(out)


def _short_lived(t: dict[str, Any]) -> list[int]:
    """Test engines that the per-subset fixed interval let fail in every run."""
    return sorted(
        int(u["unit_key"]) for u in t["per_unit"]["fixed_subset"] if float(u["failed"]) == 1.0
    )


def _unit(t: dict[str, Any], pol: str, key: int) -> dict[str, Any]:
    return next(u for u in t["per_unit"][pol] if int(u["unit_key"]) == key)


def _within(ci: dict[str, Any]) -> bool:
    return bool(ci["lo"] <= 0.0 <= ci["hi"])


def _runs_line(h: dict[str, Any]) -> str:
    """``46 of 60 runs had no failure, at most 3 in one run`` from a failure histogram."""
    zero = int(h["failures_per_run"].get("0", 0))
    return f"{zero} of {h['runs']} runs had no failure; at most {h['max']} failed in one run"


def render_policy_glance(results: list[Result]) -> str:
    """Results at a glance: the conformal policy against the fixed intervals, no general claim.

    The text is generated: whether each cost difference is within bootstrap uncertainty, which
    engines the per-subset fixed interval let fail, what each policy did with them, and the
    per-run failure counts are read from the results and diagnostics JSONs.
    """
    docs = _policy_docs(results, "ncmapss-pooled")
    head = [r for r in docs if float(r["assumptions"]["cost_ratio"]) == 10.0]
    if not head:
        return POLICY_PENDING
    r = head[0]
    t = r["results"]["test"]
    sv = t["savings"]["conformal_a10"]
    pc, pp = t["policies"]["conformal_a10"], t["policies"]["point"]
    fs, fp = t["policies"]["fixed_subset"], t["policies"]["fixed_pooled"]
    n = pc["n_engines"]
    ss, sp_ = sv["fixed_subset"]["pct_of_base"], sv["fixed_pooled"]["pct_of_base"]
    t_sub = {g: v["t_star"] for g, v in r["tuned"]["fixed_subset"].items()}
    t_pool = next(iter(r["tuned"]["fixed_pooled"].values()))["t_star"]
    cost = "{:.3f}".format

    def diff(stat: dict[str, Any]) -> str:
        return f"{stat['estimate']:.1f} % of its cost, 95 % CI {_ci(stat, 1)} %"

    rel_sub = (
        "within bootstrap uncertainty of"
        if _within(ss)
        else ("below" if ss["estimate"] > 0 else "above")
    )
    rel_pool = (
        "its cost is within bootstrap uncertainty"
        if _within(sp_)
        else f"its cost is {'lower' if sp_['estimate'] > 0 else 'higher'}, interval excluding 0"
    )
    short = _short_lived(t)
    parts = []
    for u in short:
        ds = f"DS{u // 100:02d}"
        c, q = _unit(t, "conformal_a10", u), _unit(t, "point", u)
        both = float(_unit(t, "fixed_pooled", u)["failed"]) == 1.0
        who = "both fixed intervals let it fail" if both else "the per-subset T* let it fail"
        safe = (
            "in every seed and draw"
            if float(c["failed"]) == 0
            else f"failing in {100 * float(c['failed']):.0f} % of runs"
        )
        p_safe = (
            "in every seed"
            if float(q["failed"]) == 0
            else f"failing in {100 * float(q['failed']):.0f} % of seeds"
        )
        parts.append(
            f"unit {u % 100} of {ds} (`{u}`) ended before its subset's "
            f"T* = {t_sub[ds]} (pooled T* = {t_pool}), so {who} in service; the conformal "
            f"policy removed it in time {safe}, wasting {float(c['waste']):.1f} cycles on "
            f"average, and the point-threshold policy removed it {p_safe}, wasting "
            f"{float(q['waste']):.1f}"
        )
    diag = _setting_doc(results, "policy-diag")
    runs = ""
    if diag is not None:
        h = diag["per_ratio"][_ratio(r)]["test"]["failure_counts"]["conformal_a10"]
        runs = f" ({_runs_line(h)})"
    vp = t["conformal_a10_vs_point"]["absolute"]  # point minus conformal
    d_est, d_lo, d_hi = -vp["estimate"], -vp["hi"], -vp["lo"]
    if d_lo <= 0.0 <= d_hi:
        rel_point = (
            f"{'higher' if d_est > 0 else 'lower'} on the point estimate but within bootstrap "
            "uncertainty"
        )
    else:
        rel_point = f"{'higher' if d_est > 0 else 'lower'}, interval excluding 0"
    margins = sorted({int(x["margin"]) for x in r["tuned"]["per_seed"]})
    out = [
        f"This is not a general cost saving. On {n} held-out pooled N-CMAPSS engines run to "
        f"failure (C_f/C_p = 10, α = 0.10, L = 5, illustrative costs), the conformal "
        f"lower-bound policy's cost per engine ({cost(pc['cost_per_engine']['mean'])}) is "
        f"{rel_sub} the fixed interval with T* tuned per subset "
        f"({cost(fs['cost_per_engine']['mean'])}; difference {diff(ss)}). Against one pooled "
        f"T* ({cost(fp['cost_per_engine']['mean'])}), the weaker baseline, {rel_pool} "
        f"({diff(sp_)}). Its advantage over the fixed intervals is catching atypically "
        f"short-lived engines, the {len(short)} on which the fixed intervals' cost depends: "
        f"{'; '.join(parts)}. It does so with {pc['n_failures']['mean']:.2f} of {n} engines "
        f"failing on average over seeds and calibration draws{runs}, and with no "
        "cost-specific parameter tuned.",
        "",
        f"This advantage is not specific to the conformal policy. The point-threshold policy "
        f"(remove when the median prediction ≤ L + margin, margin "
        f"{'–'.join(str(m) for m in (margins[0], margins[-1])) if len(margins) > 1 else margins[0]}"
        f" cycles tuned on dev out of fold) catches the same engines, "
        + (
            "lets no test engine fail in any seed"
            if pp["n_failures"]["mean"] == 0
            else f"lets {pp['n_failures']['mean']:.2f} of {n} engines fail on average"
        )
        + f", and costs {cost(pp['cost_per_engine']['mean'])} per engine; the conformal "
        f"policy's cost is {rel_point} (conformal minus point: "
        f"{d_est:+.3f} per engine, 95 % CI {d_lo:.3f} to {d_hi:.3f}). These numbers include a "
        "post-hoc correction: 5 dev engines that stop at the 100-cycle simulation cap are "
        "treated as right-censored ([details](#post-hoc-correction-censored-dev-engines)).",
        "",
        "| Policy (pooled N-CMAPSS, C_f/C_p = 10, L = 5) | Cost / engine | Difference vs "
        "fixed interval, T* per subset | Difference vs fixed interval, pooled T* "
        "| Failures (of engines) | Mean waste (cycles) | "
        + " | ".join(f"Unit `{u}`" for u in short)
        + " |",
        "|---|---:|---:|---:|---:|---:|" + "---|" * len(short),
    ]

    def outcome(pol: str, u: int) -> str:
        x = _unit(t, pol, u)
        f = float(x["failed"])
        if f == 1.0:
            return "fails"
        tail = "" if f == 0 else f", fails in {100 * f:.0f} % of runs"
        return f"removed, {float(x['waste']):.1f} wasted{tail}"

    rows = (
        ("conformal_a10", "Conformal lower bound, α = 0.10"),
        ("point", "Point threshold, OOF-tuned margin"),
        ("fixed_subset", "Fixed interval, T* per subset"),
        ("fixed_pooled", "Fixed interval, pooled T*"),
    )
    for pol, lbl in rows:
        p = t["policies"][pol]
        s = t["savings"].get(pol)
        out.append(
            f"| {lbl} | {cost(p['cost_per_engine']['mean'])} "
            f"| {_saving(s['fixed_subset']) + ' %' if s else '—'} "
            f"| {_saving(s['fixed_pooled']) + ' %' if s else '—'} "
            f"| {p['n_failures']['mean']:.2f} of {n} | {_num(p['mean_waste'], 1)} | "
            + " | ".join(outcome(pol, u) for u in short)
            + " |"
        )
    out += [
        "",
        "Difference = baseline cost minus policy cost, as % of the baseline's cost per engine "
        "(positive = the policy is cheaper), with the 95 % paired unit-bootstrap interval in "
        "brackets (test engines resampled). Unit outcomes are averaged over seeds and "
        "calibration draws. Illustrative costs; details in "
        "[From predictions to decisions](#from-predictions-to-decisions).",
    ]
    return "\n".join(out)


def _change(x: dict[str, Any], y: dict[str, Any], k: str, fmt: Callable[[Any], str] = str) -> str:
    """``x[k]`` if unchanged, else ``x[k] → y[k]``."""
    return fmt(x[k]) if x[k] == y[k] else f"{fmt(x[k])} → {fmt(y[k])}"


def _fmt_g(v: Any) -> str:
    return f"{float(v):g}"


def _fmt_tstar(v: dict[str, Any]) -> str:
    return ", ".join(f"{g} {t}" for g, t in sorted(v.items()))


def _fmt_list(v: list[Any]) -> str:
    return ", ".join(str(x) for x in v)


def _fmt_alphas(v: list[Any]) -> str:
    return ", ".join(f"{float(a):.2f}" for a in v)


EFFECT_POLICIES = ("fixed_subset", "fixed_pooled", "point", "conformal_a10", "conformal_alpha_star")


def render_policy_censoring(results: list[Result]) -> str:
    """Post-hoc censoring correction: the end-of-life audit and results before / after."""
    audit = _setting_doc(results, "eol-audit")
    eff = _setting_doc(results, "policy-censoring-effect")
    if audit is None or eff is None:
        return (
            "_Pending: run `scripts/audit_end_of_life.py` and "
            "`scripts/policy_censoring_effect.py`._"
        )
    counts = ", ".join(f"{k}: {v}" for k, v in audit["n_units_per_last_cycle_ge_90"].items())
    out = [
        f"Last cycle of the {audit['n_units']} DS01–DS07 engines (dev and test), from 90 up: "
        f"{counts}. No engine runs past {audit['max_last_cycle']}.",
        "",
        "| Engine | Split | Degrading health parameters at the last cycle | Range at the last "
        "cycle, the subset's other engines | Ratio to their median |",
        "|---|---|---|---|---|",
    ]
    for u in audit["units_at_max_cycle"]:
        names = list(u["theta_last"])
        val = ", ".join(f"{n} {u['theta_last'][n]:.4f}" for n in names)
        rng = ", ".join(
            f"{u['peer_theta_last_range'][n][0]:.4f} to {u['peer_theta_last_range'][n][1]:.4f}"
            for n in names
        )
        ratio = ", ".join(f"{u['theta_ratio_to_peer_median'][n]:.2f}" for n in names)
        out.append(
            f"| `{u['unit_key']}` ({u['dataset']} unit {u['unit']}) | {u['split']} | {val} "
            f"| {rng} ({u['n_peers']} engines) | {ratio} |"
        )
    out += [
        "",
        "Health parameters (`theta`) and `hs` are labels, never model inputs; "
        "`scripts/audit_end_of_life.py` reads them from the raw HDF5 only for this audit. Every "
        "engine is in the abnormal state (hs = 0) at its last cycle, so hs does not separate "
        "the cases.",
        "",
        "| C_f/C_p | Split | Policy | Cost / engine, before → after | Failure %, before → after "
        "| Mean waste, before → after |",
        "|---:|---|---|---:|---:|---:|",
    ]
    split_lbl = {"test": "test", "dev_oof": "dev OOF"}
    for ratio, b in eff["per_ratio"].items():
        for sp in ("test", "dev_oof"):
            for pol in EFFECT_POLICIES:
                x, y = b[sp]["before"]["policies"][pol], b[sp]["after"]["policies"][pol]
                out.append(
                    f"| {ratio} | {split_lbl[sp]} | {POLICY_LABELS[pol].replace('**', '')} "
                    f"| {x['cost']:.3f} → {y['cost']:.3f} "
                    f"| {100 * x['failure_rate']:.1f} → {100 * y['failure_rate']:.1f} "
                    f"| {x['waste']:.1f} → {y['waste']:.1f} |"
                )
    out += [
        "",
        "| C_f/C_p | Dev engines | Typical life | T* per subset | Pooled T* | Point margin "
        "(seeds) | α* (seeds) |",
        "|---:|---|---:|---|---:|---|---|",
    ]
    for ratio, b in eff["per_ratio"].items():
        x, y = b["tuned"]["before"], b["tuned"]["after"]
        out.append(
            f"| {ratio} | {x['n_dev_units']} → {y['n_dev_units']} "
            f"| {_change(x, y, 'typical_life', _fmt_g)} "
            f"| {_change(x, y, 't_star_subset', _fmt_tstar)} "
            f"| {_change(x, y, 't_star_pooled')} "
            f"| {_change(x, y, 'margin_per_seed', _fmt_list)} "
            f"| {_change(x, y, 'alpha_star_per_seed', _fmt_alphas)} |"
        )
    cens = eff["censoring"]
    out += [
        "",
        f"Before: the results committed at `{eff['before_commit']}` (every dev engine counted as "
        f"run to failure). After: dev engines {', '.join(f'`{u}`' for u in cens['dev_units'])} "
        f"dropped from tuning and evaluation as right-censored (last cycle = "
        f"{cens['censor_at_cycle']}); "
        + (
            "no test engine reaches the cap"
            if not cens["test_units"]
            else f"test engines {cens['test_units']} dropped the same way"
        )
        + ". Means over seeds (and calibration draws). Written by "
        "`scripts/policy_censoring_effect.py` from the two sets of results JSONs.",
    ]
    return "\n".join(out)


def render_policy_diag(results: list[Result]) -> str:
    """Per-run failure counts and costs without the short-lived test engines (post hoc)."""
    diag = _setting_doc(results, "policy-diag")
    if diag is None:
        return "_Pending: run `uv run python scripts/policy_diagnostics.py`._"
    b = (
        diag["per_ratio"]["10"]
        if "10" in diag["per_ratio"]
        else next(iter(diag["per_ratio"].values()))
    )
    pols = ("point", "conformal_a05", "conformal_a10", "conformal_a20")
    out = [
        "| Policy | Split | Runs | Failures per run: count of runs | Runs with ≥ 2 failures "
        "| Mean failures per run |",
        "|---|---|---:|---|---:|---:|",
    ]
    for sp, lbl in (("test", "test"), ("dev_oof", "dev OOF")):
        for pol in pols:
            h = b[sp]["failure_counts"][pol]
            dist = ", ".join(f"{k}: {v}" for k, v in h["failures_per_run"].items())
            out.append(
                f"| {POLICY_LABELS[pol].replace('**', '')} | {lbl} | {h['runs']} | {dist} "
                f"| {100 * h['share_runs_ge_2']:.0f} % | {h['mean']:.2f} |"
            )
    w = b["test"]["cost_without_short_lived"]
    out += [
        "",
        "A run is one seed (point threshold) or one seed × calibration draw (conformal). The "
        "point margin is the one tuned at C_f/C_p = 10; failure counts of the conformal policy "
        "do not depend on C_f/C_p.",
        "",
        f"Cost per engine at C_f/C_p = 10 on the {w['n_engines']} test engines other than "
        f"{', '.join(f'`{u}`' for u in w['dropped_units'])} (the engines the per-subset fixed "
        "interval let fail):",
        "",
        "| Policy | Cost / engine |",
        "|---|---:|",
    ]
    for pol in ("fixed_subset", "fixed_pooled", "point", "conformal_a10", "conformal_alpha_star"):
        out.append(f"| {POLICY_LABELS[pol].replace('**', '')} | {w['cost_per_engine'][pol]:.3f} |")
    out += ["", "Post hoc, not pre-registered. Written by `scripts/policy_diagnostics.py`."]
    return "\n".join(out)


def render_policy(results: list[Result]) -> str:
    """Cost table: every policy x C_f/C_p on the pooled test engines (SPEC §7)."""
    docs = _policy_docs(results, "ncmapss-pooled")
    if not docs:
        return POLICY_PENDING
    out = [
        "| C_f/C_p | Policy | Cost / engine | 95% CI | Failure % | 95% CI | Mean waste (cycles) "
        "| Cost difference vs T* per subset, % | Cost difference vs pooled T*, % "
        "| Cost / engine, dev OOF |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in docs:
        t, d = r["results"]["test"], r["results"]["dev_oof"]
        for pol, lbl in POLICY_LABELS.items():
            p, ci = t["policies"][pol], t["ci"][pol]
            sv = t["savings"].get(pol)
            out.append(
                f"| {_ratio(r)} | {lbl} | {_num(p['cost_per_engine'], 3)} | {_ci(ci['cost'], 3)} "
                f"| {_num(p['failure_rate'], 1, 100)} | {_ci(ci['failed'], 1, 100)} "
                f"| {_num(p['mean_waste'], 1)} "
                f"| {_saving(sv['fixed_subset']) if sv else '—'} "
                f"| {_saving(sv['fixed_pooled']) if sv else '—'} "
                f"| {_num(d['policies'][pol]['cost_per_engine'], 3)} |"
            )
    r0 = docs[0]
    a = r0["assumptions"]
    t0 = r0["results"]["test"]["policies"]["oracle"]
    out += [
        "",
        f"{t0['n_engines']} test engines (every cycle ≥ {a['first_decision_cycle']} of DS01–DS07 "
        f"units, run to failure), lead time L = {a['lead']}, C_p = {a['c_p']:g}, waste cost "
        f"C_p / {a['typical_life']:g} per cycle (median dev-unit life). Mean ± seed-to-seed std "
        f"over {len(r0['seeds'])} seeds (conformal rows: also averaged over "
        f"{r0['n_draws']} calibration draws). CIs: 95 % unit-cluster bootstrap "
        "(engines resampled; per-engine values averaged over seeds and draws). Cost "
        "differences are paired. Dev OOF column: tuned parameters are in-sample there.",
        "",
        "Tuned on dev units only:",
        "",
        "| C_f/C_p | T* per subset | Pooled T* | Point margin (seeds) | α* (seeds) |",
        "|---:|---|---:|---|---|",
    ]
    for r in docs:
        tu = r["tuned"]
        sub = ", ".join(f"{g} {v['t_star']}" for g, v in sorted(tu["fixed_subset"].items()))
        pooled = next(iter(tu["fixed_pooled"].values()))["t_star"]
        margins = ", ".join(str(s["margin"]) for s in tu["per_seed"])
        astar = ", ".join(f"{s['alpha_star']:.2f}" for s in tu["per_seed"])
        out.append(f"| {_ratio(r)} | {sub} | {pooled} | {margins} | {astar} |")
    return "\n".join(out)


def render_policy_savings(results: list[Result]) -> str:
    """Paired savings (absolute, % of cost, % of excess over the oracle) and conformal - point."""
    docs = _policy_docs(results, "ncmapss-pooled")
    if not docs:
        return POLICY_PENDING
    out = [
        "| C_f/C_p | Policy | Baseline | Cost difference / engine | % of baseline cost "
        "| % of baseline's excess over oracle |",
        "|---:|---|---|---:|---:|---:|",
    ]
    base_lbl = {"fixed_subset": "T* per subset", "fixed_pooled": "pooled T*"}
    for r in docs:
        sv = r["results"]["test"]["savings"]
        for pol in ("conformal_a10", "point"):
            for b, bl in base_lbl.items():
                s = sv[pol][b]
                out.append(
                    f"| {_ratio(r)} | {POLICY_LABELS[pol].replace('**', '')} | {bl} "
                    f"| {s['absolute']['estimate']:.3f} ({_ci(s['absolute'], 3)}) "
                    f"| {_saving(s, 'pct_of_base')} | {_saving(s, 'pct_of_excess')} |"
                )
        d = r["results"]["test"]["conformal_a10_vs_point"]["absolute"]
        out.append(
            f"| {_ratio(r)} | Conformal (α = 0.10) vs point threshold | point threshold "
            f"| {d['estimate']:.3f} ({_ci(d, 3)}) | — | — |"
        )
    out += [
        "",
        "Pooled test engines; 95 % paired unit-bootstrap intervals in brackets. Difference = "
        "baseline cost minus policy cost (positive = the policy is cheaper); an interval that "
        "includes 0 means no difference is shown.",
    ]
    return "\n".join(out)


def render_policy_alpha(results: list[Result]) -> str:
    """The conformal policy across alpha: the safety/efficiency trade-off, dev and test."""
    docs = _policy_docs(results, "ncmapss-pooled")
    if not docs:
        return POLICY_PENDING
    out = [
        "| C_f/C_p | α | Cost / engine (test) | 95% CI | Failure % (test) | Mean waste (test) "
        "| Cost / engine (dev OOF) | Failure % (dev OOF) | Mean waste (dev OOF) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in docs:
        t, d = r["results"]["test"], r["results"]["dev_oof"]
        for a in r["alpha_grid"]:
            pol = f"conformal_a{round(100 * float(a)):02d}"
            p, q = t["policies"][pol], d["policies"][pol]
            out.append(
                f"| {_ratio(r)} | {float(a):.2f} | {_num(p['cost_per_engine'], 3)} "
                f"| {_ci(t['ci'][pol]['cost'], 3)} | {_num(p['failure_rate'], 1, 100)} "
                f"| {_num(p['mean_waste'], 1)} | {_num(q['cost_per_engine'], 3)} "
                f"| {_num(q['failure_rate'], 1, 100)} | {_num(q['mean_waste'], 1)} |"
            )
    r0 = docs[0]
    a_lo, a_hi = (float(x) for x in r0["alpha_lo_hi_at_headline"])
    split = (
        "split 50/50 between the tails"
        if abs(a_lo - a_hi) < 1e-12
        else f"split {a_lo:g} / {a_hi:g} at α = {float(r0['alpha']):g}"
    )
    out += [
        "",
        "The conformal policy at a fixed α has no tuned parameter, so its dev OOF numbers are "
        f"out of sample. Total α is {split} ({r0['n_cal_units']} calibration engines, SPEC §6 "
        "rule). Failure % and waste do not depend on C_f/C_p; only the cost does.",
    ]
    return "\n".join(out)


def render_policy_ds02(results: list[Result]) -> str:
    """DS02 (3 test engines, window-level intervals): illustrative only."""
    docs = _policy_docs(results, "ncmapss-ds02")
    if not docs:
        return POLICY_PENDING
    out = [
        f"> **DS02 caveat.** {docs[0]['caveat']}",
        "",
        f"| C_f/C_p | Policy | Cost / engine | Failures (of {len(docs[0]['test_units'])}) "
        "| Mean waste (cycles) | Cost / engine, dev OOF |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in docs:
        t, d = r["results"]["test"], r["results"]["dev_oof"]
        for pol, lbl in POLICY_LABELS.items():
            if pol == "fixed_pooled":
                continue  # DS02 is one subset: pooled T* = per-subset T*
            p = t["policies"][pol]
            out.append(
                f"| {_ratio(r)} | {lbl.replace('T* per subset', 'T*')} "
                f"| {_num(p['cost_per_engine'], 3)} | {p['n_failures']['mean']:.2f} "
                f"| {_num(p['mean_waste'], 1)} | {_num(d['policies'][pol]['cost_per_engine'], 3)} |"
            )
    r0 = docs[0]
    t0 = r0["results"]["test"]["per_unit"]
    units = ", ".join(str(int(u) % 100) for u in r0["test_units"])
    waste = ", ".join(
        f"{int(u['unit_key']) % 100}: {float(u['waste']):.0f}" for u in t0["conformal_a10"]
    )
    out += [
        "",
        f"Test units {units}; tuned on the {len(r0['dev_units'])} DS02 dev units' out-of-fold "
        "predictions. Window-level CQR (`cqr_split`) intervals of the DS02 quantile LightGBM. "
        f"Wasted cycles per test unit under the conformal policy at α = 0.10: {waste}.",
    ]
    return "\n".join(out)


def is_serve(r: Result) -> bool:
    """True for Phase 6 serving documents; only the serving table reads them."""
    return str(r.get("setting", "")).startswith("serve")


def _ms(stat: dict[str, Any] | None) -> str:
    return "not measured" if not stat else f"{stat['p50_ms']:.1f} / {stat['p95_ms']:.1f}"


def render_serve(results: list[Result]) -> str:
    """Phase 6: ONNX parity, Phase 4 reproduction, baseline refit, latency, image size."""
    doc = next((r for r in results if r.get("setting") == "serve-benchmark"), None)
    if doc is None:
        return "_Not run yet: `uv run python scripts/benchmark_serving.py`._"
    par, rep, ref = doc["parity"], doc["phase4_reproduction"], doc["baseline_refit_effect"]
    lat, http = doc["latency_inprocess"], doc.get("latency_http", {})
    img = doc.get("image")
    sv = doc["served"]
    wpc = rep["windows_per_cycle"]
    md = rep["max_abs_diff"]
    rows = [
        "| Check | Result |",
        "|---|---|",
        f"| ONNX vs LightGBM, 15 quantile boosters (max abs diff, {par['n_dev_windows']:,} dev "
        f"windows) | {par['boosters_max']:.1e} cycles ({'pass' if par['boosters_pass'] else 'FAIL'}"
        f", tolerance {par['tolerance']:g}) |",
        f"| ONNX vs torch, {len(par['baseline_max_abs_diff'])} engine baselines (max abs diff "
        f"of residuals) | {par['baselines_max']:.1e} "
        f"({'pass' if par['baselines_pass'] else 'FAIL'}) |",
        f"| Served intervals vs Phase 4 `cqr_unit` (seed {sv['seed']}, draw "
        f"{sv['calibration_draw']}, α = 0.10), {rep['n_engines']} test engines, "
        f"{rep['n_cycles']:,} cycles | max abs diff lower {md['lower']:.1e}, "
        f"median {md['median']:.1e}, upper "
        f"{md['upper']:.1e} cycles ({rep['rows_over_1e-4']} cycles differ by > 1e-4); same "
        f"decision on {100 * rep['decision_agreement']:.1f} % of cycles |",
        f"| Numpy-refit baseline (`POST /baseline`) vs training baseline, {len(ref['engines'])} "
        f"test engines | median RUL moves {ref['mean_abs_diff_median']:.2f} cycles on average "
        f"(max {ref['max_abs_diff_median']:.2f}); lower bound {ref['mean_abs_diff_lower']:.2f}; "
        f"decision cycle changed on {ref['decision_cycle_changes']} of {len(ref['engines'])}; "
        f"fit takes {ref['fit_seconds_median']:.0f} s (median) |",
        f"| Latency, batch 1 (one window + 14-row occlusion attribution), in process, p50 / p95 "
        f"| {_ms(lat['batch1_predict'])} ms |",
        f"| Latency, batch 1 without attribution, in process | "
        f"{_ms(lat['batch1_no_attribution'])} ms |",
        f"| Latency, one full cycle ({lat['cycle_windows']} windows), in process | "
        f"{_ms(lat['full_cycle_predict'])} ms |",
        f"| Latency, batch 1 `POST /predict` over HTTP to the Docker container, p50 / p95 | "
        f"{_ms(http.get('batch1_predict'))} ms |",
        "| API image size, compressed (pull) / unpacked | "
        + (
            f"{img['compressed_mb']:.0f} MB / {img['unpacked_mb']:.0f} MB |"
            if img
            else "not measured |"
        ),
    ]
    tol = 0.01
    rep_ok = max(md.values()) <= tol and rep["decision_agreement"] == 1.0
    par_ok = par["boosters_pass"] and par["baselines_pass"]
    ref_ok = ref["mean_abs_diff_median"] < 1 and ref["decision_cycle_changes"] <= 1
    http_p95 = (http.get("batch1_predict") or {}).get("p95_ms")
    if not img or http_p95 is None:
        h29, h29_size = "not measured", ""
    else:
        fast = lat["batch1_predict"]["p95_ms"] < 50 and http_p95 < 50
        h29 = "supported" if fast and img["unpacked_mb"] < 500 else "partly supported"
        h29_size = (
            f" over HTTP to the container; the image is {img['unpacked_mb']:.0f} MB unpacked "
            f"({img['compressed_mb']:.0f} MB compressed)"
        )
    rep_gap = (
        ""
        if rep_ok
        else f", but the median differs by up to {md['median']:.3f} cycles, above that "
        f"tolerance ({rep['rows_over_1e-4']} of {rep['n_cycles']:,} cycles differ by more than "
        "1e-4). The most likely cause, not verified: residuals that differ from the Phase 4 "
        "ones by float32 rounding put a window feature on the other side of a split threshold "
        "in a few trees"
    )
    findings = [
        f"- **H26 (parity): {'supported' if par_ok else 'not supported'}.** Max abs diff "
        f"{par['boosters_max']:.1e} cycles over the 15 boosters and {par['baselines_max']:.1e} "
        f"over the baselines, against a tolerance of {par['tolerance']:g}.",
        f"- **H27 (reproduction): {'supported' if rep_ok else 'partly supported'}.** The bounds "
        f"stay within the {tol:g} tolerance (largest gap {max(md['lower'], md['upper']):.1e} "
        "cycles) and the decision is the "
        f"same on {100 * rep['decision_agreement']:.1f} % of cycles{rep_gap}.",
        f"- **H28 (client-fitted baselines): {'supported' if ref_ok else 'not supported'}.** The "
        f"numpy refit moves the per-cycle median by {ref['mean_abs_diff_median']:.2f} cycles on "
        f"average (largest single cycle {ref['max_abs_diff_median']:.1f}) and changes the "
        f"decision cycle on {ref['decision_cycle_changes']} of {len(ref['engines'])} engines.",
        f"- **H29 (latency and size): {h29}.** p95 at batch 1 is "
        f"{lat['batch1_predict']['p95_ms']:.0f} ms in process"
        + (f" and {http_p95:.0f} ms" if http_p95 is not None else "")
        + f"{h29_size}.",
    ]
    note = (
        f"Model `{sv['model_id']}`: {sv['n_folds']} fold models x 3 quantile boosters. Windows "
        f"per test cycle: median {wpc['median']:.0f} (min {wpc['min']}, max {wpc['max']}). "
        f"CPU: {doc['machine']['platform']}; latency over {lat['batch1_predict']['n']} calls after "
        "warm-up. Written by `scripts/benchmark_serving.py`."
    )
    return "\n".join(findings) + "\n\n" + "\n".join(rows) + "\n\n" + note


TABLES: dict[str, Callable[[list[Result]], str]] = {
    "cmapss": render_cmapss_table,
    "cmapss-targets": render_cmapss_targets,
    "ncmapss": render_ncmapss_table,
    "ncmapss-comparability": render_ncmapss_comparability,
    "ncmapss-data": render_ncmapss_data,
    "ncmapss-grid": render_ncmapss_grid,
    "ncmapss-ranking": render_ncmapss_ranking,
    "ncmapss-budget": render_ncmapss_budget,
    "ncmapss-secondary": render_ncmapss_secondary,
    "ncmapss-lofco": render_ncmapss_lofco,
    "ncmapss-fullres": render_ncmapss_fullres,
    "conformal-glance": render_conformal_glance,
    "conformal": render_conformal,
    "conformal-buckets": render_conformal_buckets,
    "conformal-ds02": render_conformal_ds02,
    "conformal-diag": render_conformal_diag,
    "attributions": render_attributions,
    "policy-glance": render_policy_glance,
    "policy-check": render_policy_check,
    "policy": render_policy,
    "policy-savings": render_policy_savings,
    "policy-alpha": render_policy_alpha,
    "policy-ds02": render_policy_ds02,
    "policy-censoring": render_policy_censoring,
    "policy-diag": render_policy_diag,
    "serve": render_serve,
}


def replace_between_markers(text: str, key: str, body: str) -> str:
    """Replace the content between the ``key`` markers (markers kept, idempotent).

    Raises
    ------
    KeyError
        If the README has no (or more than one) marker pair for ``key``.
    """
    start, end = f"<!-- results:{key}:start -->", f"<!-- results:{key}:end -->"
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if len(pat.findall(text)) != 1:
        raise KeyError(f"expected exactly one {start} ... {end} block")
    return pat.sub(lambda _: f"{start}\n{body.strip()}\n{end}", text)


#: Setting prefixes of Phase 4 results (interval and attribution documents).
PHASE4_SETTINGS = ("cqr", "mcdropout", "shap", "ig")


def is_phase4(r: Result) -> bool:
    """True for Phase 4 results, which only the Phase 4 tables read."""
    return str(r.get("setting", "")).split("-")[0] in PHASE4_SETTINGS


def load_superseded(results_dir: Path) -> list[Result]:
    """Superseded result documents (kept for the bug note), or none."""
    d = results_dir / "superseded"
    return load_results(d) if d.is_dir() else []


def render_readme(
    readme: str, results: list[Result], superseded: list[Result] | None = None
) -> str:
    """Return the README text with every registered table rebuilt.

    Phase 4 documents have a different schema; earlier tables never see them. Superseded
    documents feed only the bug-note table.
    """
    serve = [r for r in results if is_serve(r)]
    policy = [r for r in results if is_policy(r)]
    results = [r for r in results if not is_policy(r) and not is_serve(r)]
    earlier = [r for r in results if not is_phase4(r)]
    for key, build in TABLES.items():
        phase4 = key.startswith("conformal") or key == "attributions"
        docs = (
            serve
            if key == "serve"
            else policy
            if key.startswith("policy")
            else results
            if phase4
            else earlier
        )
        readme = replace_between_markers(readme, key, build(docs))
    if superseded is not None:
        readme = replace_between_markers(
            readme, "conformal-superseded", render_conformal_superseded(results, superseded)
        )
    return readme


def main(argv: list[str] | None = None) -> int:
    """Rewrite (or ``--check``) README tables."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if README is out of date")
    args = ap.parse_args(argv)
    paths = get_paths()
    readme_path = paths.root / "README.md"
    old = readme_path.read_text()
    new = render_readme(old, load_results(paths.results), load_superseded(paths.results))
    if args.check:
        if new != old:
            print("README tables are stale: run scripts/make_tables.py", file=sys.stderr)
            return 1
        print("README tables are up to date.")
        return 0
    readme_path.write_text(new)
    print(f"Updated {len(TABLES)} table block(s) in {readme_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
