"""Phase 5 pipeline: maintenance-policy simulation on saved Phase 4 intervals (SPEC §7).

Nothing is retrained or re-predicted. Inputs are the per-cycle interval parquet files that
``scripts/run_conformal.py --stage evaluate`` wrote under
``outputs/runs/<source>/seed_<s>/intervals/`` (test and dev out of fold, every alpha of the
grid, every calibration draw).

Stages
------
:func:`interval_check` (dev data, plus read-only consistency checks on the saved test file)
    Recomputes every dev out-of-fold bound from the saved OOF quantiles
    (``oof_per_window.npz``) and calibration scores, for every seed, alpha and draw, and
    compares them with the parquet. On test it checks that bounds are monotone in alpha and
    that coverage equals the Phase 4 results JSON.
:func:`simulate_all`
    Tunes on dev OOF predictions only, simulates every policy on dev and test, and writes one
    results JSON per (setting, C_f/C_p). Refuses to run unless the Phase 5 hypotheses are
    committed in README.md and the compute paths are clean.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from aerosentinel.decision.policy import (
    CostModel,
    Outcome,
    PredictionSet,
    Trajectory,
    bootstrap_means,
    censored_units,
    paired_saving,
    percentile_ci,
    run_fixed,
    run_oracle,
    run_threshold,
    select_alpha,
    trajectories,
    tune_fixed_interval,
    tune_margin,
    unit_frame,
)
from aerosentinel.pipelines.conformal import (
    DS02_CAVEAT,
    ProvenanceError,
    _atomic_write_text,
    _clean,
    leave_unit_out_dev,
    preregistration_commit,
    scores_of,
    to_cycles,
)
from aerosentinel.runs import git_info, require_clean, run_dir
from aerosentinel.uncertainty.conformal import alpha_split, one_cycle_per_unit
from aerosentinel.utils import get_paths

#: Searched for in README history before any Phase 5 simulation.
PREREG_MARKER = "Phase 5 pre-registered hypotheses"
COST_ASSUMPTION = (
    "Illustrative costs: planned removal C_p = 1; unscheduled failure C_f = ratio x C_p "
    "(replaces the removal, no waste); each cycle of life thrown away costs C_p / typical "
    "life, with typical life = median dev-unit lifetime."
)
POLICIES = (
    "fixed_subset",
    "fixed_pooled",
    "point",
    "conformal_a05",
    "conformal_a10",
    "conformal_a20",
    "conformal_alpha_star",
    "oracle",
)
#: Policies compared against both fixed-interval baselines.
COMPARED = ("conformal_a10", "point", "conformal_a05", "conformal_a20", "conformal_alpha_star")
BASELINES = ("fixed_subset", "fixed_pooled")


def load_policy_cfg(path: Path | None = None) -> DictConfig:
    """The Phase 5 config (``configs/policy/ncmapss.yaml`` by default)."""
    p = path if path is not None else get_paths().root / "configs" / "policy" / "ncmapss.yaml"
    cfg = OmegaConf.load(p)
    assert isinstance(cfg, DictConfig)
    return cfg


def akey(alpha: float) -> str:
    """``0.1`` -> ``"0.10"`` (the Phase 4 JSON keys)."""
    return f"{alpha:.2f}"


def conformal_name(alpha: float) -> str:
    """``0.05`` -> ``conformal_a05``."""
    return f"conformal_a{round(100 * alpha):02d}"


def experiment_name(dataset: str, method: str, ratio: float, lead: int) -> str:
    """``ncmapss-pooled_lgbm_policy-cqr-unit-cf10-l5`` (SPEC §4 naming)."""
    return f"{dataset}_lgbm_policy-{method.replace('_', '-')}-cf{ratio:g}-l{lead}"


# --- sources -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """A Phase 4 conformal run: its results JSON and per-seed interval files."""

    name: str
    doc: dict[str, Any]

    @classmethod
    def load(cls, name: str) -> Source:
        """Read ``reports/results/<name>.json``."""
        path = get_paths().results / f"{name}.json"
        return cls(name, json.loads(path.read_text()))

    @property
    def seeds(self) -> list[int]:
        """Seeds of the run."""
        return [int(s) for s in self.doc["seeds"]]

    @property
    def test_units(self) -> frozenset[int]:
        """Global keys of the official test units."""
        return frozenset(int(u) for u in self.doc["test_units"])

    @property
    def oof_units(self) -> frozenset[int]:
        """Dev units held out by some fold model (their predictions are out of fold)."""
        return frozenset(int(u) for f in self.doc["folds"] for u in f["held_units"])

    def interval_path(self, seed: int, method: str, split: str) -> Path:
        """Parquet of one seed, method and split (``test`` or ``dev_oof``)."""
        block = next(s for s in self.doc["per_seed"] if int(s["seed"]) == seed)
        rel = block["interval_files"][method][split]["path"]
        if rel is None:
            raise FileNotFoundError(f"{self.name}: no {method} {split} intervals")
        return get_paths().root / str(rel)

    def frame(self, seed: int, method: str, split: str) -> pd.DataFrame:
        """Interval rows of one seed, method and split."""
        return pd.read_parquet(self.interval_path(seed, method, split))

    def seed_metrics(self, seed: int, method: str, alpha: float) -> list[dict[str, Any]]:
        """Phase 4 per-draw test metrics of one seed and alpha."""
        block = next(s for s in self.doc["per_seed"] if int(s["seed"]) == seed)
        out: list[dict[str, Any]] = block["methods"][method][akey(alpha)]
        return out


def prediction_sets(
    frame: pd.DataFrame, src: Source, split: str, alpha: float
) -> list[PredictionSet]:
    """One :class:`PredictionSet` per calibration draw at ``alpha``."""
    f = frame[np.isclose(frame["alpha"], alpha)]
    if f.empty:
        raise ValueError(f"no rows at alpha {alpha}")
    source = "dev_oof" if split == "dev_oof" else "test"
    return [
        PredictionSet(g.reset_index(drop=True), source, src.test_units, src.oof_units)  # type: ignore[arg-type]
        for _, g in f.groupby("draw", sort=True)
    ]


# --- interval check ------------------------------------------------------------------------


def _dev_recompute(src: Source, seed: int, method: str) -> dict[str, Any]:
    """Recompute dev OOF bounds from saved OOF quantiles + scores; compare with the parquet."""
    rd = run_dir(get_paths(), src.name, seed)
    meta = json.loads((rd / "train_meta.json").read_text())
    conf = src.doc["config"]["conformal"]
    with np.load(rd / "oof_per_window.npz") as z:
        oof = {k: z[k] for k in z.files}
    dev = to_cycles(
        oof["unit"], oof["cycle"], oof["y"], oof["y_cap"], oof["q"][None], fold=oof["fold"]
    )
    if method == "cqr_unit":
        scores = scores_of(dev.q[0], dev.y_cap, dev.fold, dev.unit)  # type: ignore[arg-type]
    elif method == "cqr_split":
        scores = scores_of(oof["q"], oof["y_cap"], oof["fold"], oof["unit"])
    else:
        raise ValueError(f"unsupported method {method}")
    saved = src.frame(seed, method, "dev_oof")
    n_cal = int(meta["n_cal_units"])
    max_abs = 0.0
    n_rows = 0
    for alpha in sorted({float(a) for a in saved["alpha"].unique()}):
        a_lo, a_hi = alpha_split(n_cal, alpha, int(conf["min_units_asymmetric"]))
        at = saved[np.isclose(saved["alpha"], alpha)]
        if not (np.allclose(at["alpha_lo"], a_lo) and np.allclose(at["alpha_hi"], a_hi)):
            raise RuntimeError(f"{src.name} seed {seed}: alpha split differs at {alpha}")
        draws = sorted(int(d) for d in at["draw"].unique())
        for r in draws:
            s = scores
            if method == "cqr_unit":
                idx = one_cycle_per_unit(
                    dev.unit, np.random.default_rng([int(conf["draw_seed"]), r])
                )
                s = scores.take(idx)
            iv = leave_unit_out_dev(dev, s.lo, s.hi, s.unit, a_lo, a_hi)
            got = at[at["draw"] == r]
            if not (
                np.array_equal(got["unit_key"].to_numpy(), dev.unit)
                and np.array_equal(got["cycle"].to_numpy(), dev.cycle)
            ):
                raise RuntimeError(f"{src.name} seed {seed}: dev row order differs")
            for col, ref in (("lo", iv.lo), ("med", iv.med), ("hi", iv.hi)):
                max_abs = max(max_abs, float(np.max(np.abs(got[col].to_numpy() - ref))))
            n_rows += len(got)
    return {"n_cal_units": n_cal, "rows_compared": n_rows, "max_abs_diff": max_abs}


def _test_consistency(src: Source, seed: int, method: str) -> dict[str, Any]:
    """Saved test bounds: monotone in alpha, one median, and Phase 4 coverage reproduced."""
    f = src.frame(seed, method, "test")
    keys = ["draw", "unit_key", "cycle"]
    grid = sorted({float(a) for a in f["alpha"].unique()})
    piv = {a: f[np.isclose(f["alpha"], a)].sort_values(keys).reset_index(drop=True) for a in grid}
    ref = piv[grid[0]]
    lo_viol = hi_viol = 0
    med_diff = 0.0
    for a, b in zip(grid, grid[1:], strict=False):
        pa, pb = piv[a], piv[b]
        if not pa[keys].equals(pb[keys]):
            raise RuntimeError(f"{src.name} seed {seed}: test rows differ across alpha")
        lo_viol += int((pb["lo"].to_numpy() < pa["lo"].to_numpy() - 1e-9).sum())
        hi_viol += int((pb["hi"].to_numpy() > pa["hi"].to_numpy() + 1e-9).sum())
    for a in grid:
        med_diff = max(med_diff, float(np.max(np.abs(piv[a]["med"] - ref["med"]))))
    cov_diff = 0.0
    lv_diff = 0.0
    for a in grid:
        p = piv[a]
        saved = src.seed_metrics(seed, method, a)
        for r, m in enumerate(saved):
            g = p[p["draw"] == r]
            y = g["y_capped"].to_numpy()
            cov = float(((y >= g["lo"].to_numpy()) & (y <= g["hi"].to_numpy())).mean())
            lv = float((y < g["lo"].to_numpy()).mean())
            cov_diff = max(cov_diff, abs(cov - float(m["capped"]["coverage"])))
            lv_diff = max(lv_diff, abs(lv - float(m["capped"]["lower_violation"])))
    return {
        "alpha_grid": grid,
        "rows_lower_bound_decreasing_in_alpha": lo_viol,
        "rows_upper_bound_increasing_in_alpha": hi_viol,
        "max_median_diff_across_alpha_and_draws": med_diff,
        "max_coverage_diff_vs_phase4_json": cov_diff,
        "max_lower_violation_diff_vs_phase4_json": lv_diff,
    }


def interval_check(cfg: DictConfig) -> dict[str, Any]:
    """Verify the saved alpha-grid intervals before any policy uses them.

    Returns
    -------
    dict
        The check document (also written to
        ``reports/results/ncmapss-pooled_lgbm_policy-interval-check.json``); ``passed`` is
        False if any dev bound differs by more than 1e-9 or any test check fails.
    """
    root = get_paths().root
    git = git_info(root)
    out: dict[str, Any] = {}
    passed = True
    for st in cfg.settings:
        src = Source.load(str(st.source))
        per_seed = []
        for seed in src.seeds:
            dev = _dev_recompute(src, seed, str(st.method))
            test = _test_consistency(src, seed, str(st.method))
            ok = (
                dev["max_abs_diff"] <= 1e-9
                and test["rows_lower_bound_decreasing_in_alpha"] == 0
                and test["rows_upper_bound_increasing_in_alpha"] == 0
                and test["max_median_diff_across_alpha_and_draws"] <= 1e-9
                and test["max_coverage_diff_vs_phase4_json"] <= 1e-12
                and test["max_lower_violation_diff_vs_phase4_json"] <= 1e-12
            )
            passed = passed and ok
            per_seed.append({"seed": seed, "passed": ok, "dev": dev, "test": test})
        out[str(st.dataset)] = {
            "source": src.name,
            "method": str(st.method),
            "source_eval_sha": src.doc["eval_git"]["sha"],
            "per_seed": per_seed,
        }
    doc = {
        "experiment": "ncmapss-pooled_lgbm_policy-interval-check",
        "dataset": "ncmapss-pooled",
        "model": "lgbm",
        "setting": "policy-interval-check",
        "protocol": "policy",
        "written_by": "scripts/run_policy.py --stage check",
        "passed": passed,
        "validity_note": (
            "CQR's finite-sample guarantee (and CV+'s 1 - 2 alpha) holds for any fixed base "
            "quantile functions, so the boosters trained at the alpha = 0.10 levels may be "
            "recalibrated at another alpha: validity is kept, only the width changes. Dev "
            "out-of-fold bounds are recomputed here from the saved OOF quantiles and "
            "calibration scores; test bounds are checked for monotonicity in alpha and "
            "against the Phase 4 coverage, not re-predicted."
        ),
        "settings": out,
        "eval_git": git,
    }
    path = get_paths().results / f"{doc['experiment']}.json"
    _atomic_write_text(path, json.dumps(_clean(doc), indent=2) + "\n")
    return doc


# --- simulation ----------------------------------------------------------------------------


def check_preregistered(allow_dirty: bool) -> dict[str, Any]:
    """Refuse to simulate unless the Phase 5 hypotheses are committed and the tree is clean."""
    root = get_paths().root
    git = git_info(root)
    sha = preregistration_commit(root, PREREG_MARKER)
    if not allow_dirty:
        if sha is None:
            raise ProvenanceError(f"'{PREREG_MARKER}' is not committed in README.md")
        require_clean(git, False)
    return {"preregistration_commit": sha, "eval_git": {**git, "allow_dirty": allow_dirty}}


@dataclass
class Runs:
    """Per-unit outcome frames: ``runs[policy][split]`` = list of (seed, draw, frame)."""

    data: dict[str, dict[str, list[tuple[int, int, pd.DataFrame]]]]

    @classmethod
    def empty(cls) -> Runs:
        """No runs yet."""
        return cls({p: {"dev_oof": [], "test": []} for p in POLICIES})

    def add(
        self, policy: str, split: str, seed: int, draw: int, outs: Sequence[Outcome], cm: CostModel
    ) -> None:
        """Record one simulation."""
        self.data[policy][split].append((seed, draw, unit_frame(outs, cm)))


def _per_seed(rows: list[tuple[int, int, pd.DataFrame]]) -> dict[int, list[pd.DataFrame]]:
    out: dict[int, list[pd.DataFrame]] = {}
    for seed, _, f in rows:
        out.setdefault(seed, []).append(f)
    return out


def _metric(frames: list[pd.DataFrame], name: str) -> float:
    if name == "cost_per_engine":
        return float(np.mean([f["cost"].mean() for f in frames]))
    if name == "failure_rate":
        return float(np.mean([f["failed"].mean() for f in frames]))
    if name == "n_failures":
        return float(np.mean([f["failed"].sum() for f in frames]))
    if name == "mean_waste":
        return float(np.mean([f["waste"].mean() for f in frames]))
    vals = [f.loc[~f["failed"], "waste"].mean() for f in frames if (~f["failed"]).any()]
    return float(np.mean(vals)) if vals else float("nan")


METRICS = ("cost_per_engine", "failure_rate", "n_failures", "mean_waste", "mean_waste_removed")


def summarize_runs(rows: list[tuple[int, int, pd.DataFrame]]) -> dict[str, Any]:
    """Mean over draws per seed, then mean and std over seeds; std over draws averaged."""
    by_seed = _per_seed(rows)
    out: dict[str, Any] = {}
    for m in METRICS:
        seed_vals = np.array([_metric(fs, m) for fs in by_seed.values()], dtype=np.float64)
        draw_std = [
            float(np.std([_metric([f], m) for f in fs], ddof=1)) if len(fs) > 1 else 0.0
            for fs in by_seed.values()
        ]
        out[m] = {
            "mean": float(np.nanmean(seed_vals)),
            "std_seeds": float(np.nanstd(seed_vals, ddof=1)) if len(seed_vals) > 1 else 0.0,
            "std_draws": float(np.mean(draw_std)),
        }
    out["n_engines"] = int(len(rows[0][2]))
    out["n_runs"] = len(rows)
    return out


def per_unit_mean(rows: list[tuple[int, int, pd.DataFrame]]) -> pd.DataFrame:
    """Per-engine cost, failure and waste averaged over seeds and draws."""
    cat = pd.concat([f for _, _, f in rows], ignore_index=True)
    cat["failed"] = cat["failed"].astype(np.float64)
    return cat.groupby("unit_key", sort=True)[["cost", "failed", "waste"]].mean().reset_index()


def _bootstrap_block(
    runs: Runs, split: str, n_boot: int, seed: int, level: float
) -> dict[str, Any]:
    """Unit-bootstrap CIs per policy and paired savings vs both fixed-interval baselines."""
    pu = {p: per_unit_mean(runs.data[p][split]) for p in POLICIES if runs.data[p][split]}
    ref = pu["oracle"]["unit_key"].to_numpy()
    for p, f in pu.items():
        if not np.array_equal(f["unit_key"].to_numpy(), ref):
            raise RuntimeError(f"{p}: engines differ from the oracle's")
    ci: dict[str, Any] = {}
    for p, f in pu.items():
        bt = bootstrap_means(
            {k: f[k].to_numpy() for k in ("cost", "failed", "waste")}, n_boot, seed
        )
        ci[p] = {
            k: percentile_ci(bt[k], float(f[k].mean()), level) for k in ("cost", "failed", "waste")
        }
    savings: dict[str, Any] = {}
    oracle = pu["oracle"]["cost"].to_numpy()
    for p in COMPARED:
        if p not in pu:
            continue
        savings[p] = {
            b: paired_saving(
                pu[b]["cost"].to_numpy(), pu[p]["cost"].to_numpy(), oracle, n_boot, seed, level
            )
            for b in BASELINES
        }
    conf_vs_point = paired_saving(
        pu["point"]["cost"].to_numpy(),
        pu["conformal_a10"]["cost"].to_numpy(),
        oracle,
        n_boot,
        seed,
        level,
    )
    per_unit = {
        p: f.assign(unit_key=f["unit_key"].astype(int)).to_dict(orient="records")
        for p, f in pu.items()
    }
    return {
        "ci": ci,
        "savings": savings,
        "conformal_a10_vs_point": conf_vs_point,
        "per_unit": per_unit,
    }


def _lifetimes(trajs: Sequence[Trajectory]) -> tuple[dict[int, int], dict[int, str]]:
    return {t.unit_key: t.t_fail for t in trajs}, {t.unit_key: t.group for t in trajs}


def simulate_setting(
    cfg: DictConfig, st: DictConfig, ratio: float, prov: dict[str, Any]
) -> dict[str, Any]:
    """Tune on dev OOF, simulate every policy on dev and test, return the results document."""
    src = Source.load(str(st.source))
    method = str(st.method)
    lead = int(cfg.lead)
    first = int(cfg.first_decision_cycle)
    alpha0 = float(cfg.alpha)
    grid = [float(a) for a in cfg.alpha_grid]
    margins = list(range(int(cfg.margin_grid.start), int(cfg.margin_grid.stop) + 1))

    frames = {s: {sp: src.frame(s, method, sp) for sp in ("dev_oof", "test")} for s in src.seeds}
    s0 = src.seeds[0]
    cap = cfg.get("censor_at_cycle")
    cap = None if cap is None else int(cap)
    censored = {sp: censored_units(frames[s0][sp], cap) for sp in ("dev_oof", "test")}
    for s in src.seeds:
        for sp in ("dev_oof", "test"):
            if censored_units(frames[s][sp], cap) != censored[sp]:
                raise RuntimeError(f"seed {s} {sp}: censored units differ across seeds")
            f = frames[s][sp]
            frames[s][sp] = f[~f["unit_key"].isin(censored[sp])].reset_index(drop=True)
    dev_ref = prediction_sets(frames[s0]["dev_oof"], src, "dev_oof", alpha0)[0]
    dev_trajs0 = trajectories(dev_ref.frame)
    lifetimes, groups = _lifetimes(dev_trajs0)
    typical_life = float(np.median(list(lifetimes.values())))
    cm = CostModel.from_ratio(ratio, typical_life, float(cfg.c_p))

    fixed_subset = tune_fixed_interval(lifetimes, groups, cm, lead, first, src.test_units)
    fixed_pooled = tune_fixed_interval(lifetimes, None, cm, lead, first, src.test_units)
    t_sub = {g: int(v["t_star"]) for g, v in fixed_subset.items()}
    t_pool = {g: int(v["t_star"]) for g, v in fixed_pooled.items()}

    runs = Runs.empty()
    tuned_seeds: list[dict[str, Any]] = []
    for seed in src.seeds:
        sets = {
            sp: {a: prediction_sets(frames[seed][sp], src, sp, a) for a in grid}
            for sp in ("dev_oof", "test")
        }
        dev10 = sets["dev_oof"][alpha0][0]
        margin = tune_margin(dev10, cm, lead, margins, first)
        astar = select_alpha(sets["dev_oof"], cm, lead, first)
        for sp in ("dev_oof", "test"):
            base = trajectories(sets[sp][alpha0][0].frame)
            runs.add(
                "point",
                sp,
                seed,
                0,
                run_threshold(base, "med", lead + margin["margin"], lead, first),
                cm,
            )
            if seed == s0:  # truth-only policies do not depend on the seed
                runs.add("fixed_subset", sp, seed, 0, run_fixed(base, t_sub, lead, first), cm)
                runs.add("fixed_pooled", sp, seed, 0, run_fixed(base, t_pool, lead, first), cm)
                runs.add("oracle", sp, seed, 0, run_oracle(base, lead, first), cm)
            for a in grid:
                for r, ps in enumerate(sets[sp][a]):
                    outs = run_threshold(trajectories(ps.frame), "lo", lead, lead, first)
                    runs.add(conformal_name(a), sp, seed, r, outs, cm)
                    if np.isclose(a, astar["alpha"]):
                        runs.add("conformal_alpha_star", sp, seed, r, outs, cm)
        tuned_seeds.append(
            {
                "seed": seed,
                "margin": margin["margin"],
                "margin_dev_cost": margin["dev_cost"],
                "margin_curve": margin["curve"],
                "alpha_star": astar["alpha"],
                "alpha_star_dev_cost": astar["dev_cost"],
                "alpha_curve_dev_cost": {akey(a): v for a, v in astar["curve"].items()},
            }
        )

    nb, bs, lvl = int(cfg.n_boot), int(cfg.boot_seed), float(cfg.boot_level)
    results: dict[str, Any] = {}
    for sp in ("dev_oof", "test"):
        results[sp] = {
            "policies": {p: summarize_runs(runs.data[p][sp]) for p in POLICIES},
            **_bootstrap_block(runs, sp, nb, bs, lvl),
        }
    for sp in ("dev_oof", "test"):  # sanity: the oracle removes every engine at t_fail
        o = results[sp]["policies"]["oracle"]
        if o["failure_rate"]["mean"] != 0 or o["mean_waste"]["mean"] != 0:
            raise RuntimeError("oracle failed or wasted life")

    name = experiment_name(str(st.dataset), method, ratio, lead)
    a_lo, a_hi = (
        float(src.doc["alpha_lo"]),
        float(src.doc["alpha_hi"]),
    )
    return {
        "experiment": name,
        "dataset": str(st.dataset),
        "model": "lgbm",
        "setting": name.split("_", 2)[2],
        "protocol": "policy",
        "written_by": "scripts/run_policy.py --stage simulate",
        "caveat": DS02_CAVEAT if bool(st.illustrative) else None,
        "source": {
            "experiment": src.name,
            "method": method,
            "eval_sha": src.doc["eval_git"]["sha"],
            "train_commit": src.doc["train_commit"],
            "interval_files": {
                str(s): {
                    sp: str(src.interval_path(s, method, sp).relative_to(get_paths().root))
                    for sp in ("dev_oof", "test")
                }
                for s in src.seeds
            },
        },
        "assumptions": {
            "c_p": cm.c_p,
            "c_f": cm.c_f,
            "cost_ratio": float(ratio),
            "typical_life": typical_life,
            "waste_per_cycle": cm.waste_per_cycle,
            "lead": lead,
            "first_decision_cycle": first,
            "failure_rule": "removal r = t + L; failure iff r > t_fail; waste = t_fail - r",
            "text": COST_ASSUMPTION,
        },
        "alpha": alpha0,
        "alpha_grid": grid,
        "alpha_lo_hi_at_headline": [a_lo, a_hi],
        "n_cal_units": src.doc["n_cal_units"],
        "seeds": src.seeds,
        "n_draws": len(prediction_sets(frames[s0]["test"], src, "test", alpha0)),
        "test_units": sorted(set(src.test_units) - set(censored["test"])),
        "dev_units": sorted(lifetimes),
        "censoring": {
            "post_hoc": True,
            "censor_at_cycle": cap,
            "rule": (
                "Right-censored: a unit whose last cycle reaches the simulation cap may have "
                "been stopped by the simulation, not by failure. It is dropped from tuning and "
                "from evaluation (dev and test)."
            ),
            "dev_units": censored["dev_oof"],
            "test_units": censored["test"],
            "audit": "reports/results/ncmapss-pooled_data_eol-audit.json",
        },
        "tuned": {
            "fixed_subset": fixed_subset,
            "fixed_pooled": fixed_pooled,
            "per_seed": tuned_seeds,
        },
        "results": results,
        "notes": {
            "dev_oof": (
                "Dev rows: out-of-fold predictions. Fixed-interval T*, the point margin and "
                "alpha* were tuned on these same rows, so their dev numbers are in-sample with "
                "respect to tuning; the conformal policies at a fixed alpha have no tuned "
                "parameter."
            ),
            "aggregation": (
                "Per seed: mean over calibration draws. Reported: mean and std over seeds, and "
                "the std over draws averaged over seeds. Bootstrap: per-engine values averaged "
                "over seeds and draws, engines resampled with replacement."
            ),
        },
        "preregistration_commit": prov["preregistration_commit"],
        "eval_git": prov["eval_git"],
    }


def simulate_all(cfg: DictConfig, allow_dirty: bool = False) -> list[Path]:
    """Every setting x cost ratio; returns the written results paths."""
    prov = check_preregistered(allow_dirty)
    written = []
    for st in cfg.settings:
        for ratio in cfg.cost_ratios:
            doc = simulate_setting(cfg, st, float(ratio), prov)
            path = get_paths().results / f"{doc['experiment']}.json"
            _atomic_write_text(path, json.dumps(_clean(doc), indent=2) + "\n")
            written.append(path)
            print(f"[policy] wrote {path.relative_to(get_paths().root)}")
    return written
