"""Build ``site/data.json`` (every number on the landing page) from ``reports/results/*.json``.

Nothing on the landing page is typed by hand: each value here is read from a results JSON
and carries its source (file stem + JSON path), so the page can cite it. The interlude
charts are re-plotted on the page (in its palette) from the series written here.

Standard library only, so the GitHub Pages workflow can run it with plain ``python3``.

Usage::

    python3 scripts/make_site_data.py          # write site/data.json
    python3 scripts/make_site_data.py --check  # exit 1 if the committed data.json is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results"
SITE = ROOT / "site"
OUT = SITE / "data.json"

# Results files the page reads (stems), named once.
DS02_RES = "ncmapss-ds02_lgbm_single-full-res-cap48-ds10"
DS02_NORES6 = "ncmapss-ds02_lgbm_single-full-nores6-cap48-ds10"
RANKING = "ncmapss-ds02_data_model-ranking-cap48-ds10"
EDA = "ncmapss-ds02_data_eda"
POLICY = "ncmapss-pooled_lgbm_policy-cqr-unit-cf10-l5"
CONFORMAL = {
    "cmapss-fd002_lgbm_cqr-cap125-a10": "C-MAPSS FD002",
    "cmapss-fd004_lgbm_cqr-cap125-a10": "C-MAPSS FD004",
    "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10": "N-CMAPSS pooled DS01–07",
}
POOLED_CQR = "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10"
NETS = ("tcn", "tsmixer", "transformer")

# Sensor and policy names for the interlude charts (labels only; every value is read below).
SENSORS = {
    "T50": "LPT outlet temp",
    "T48": "HPT outlet temp",
    "Wf": "Fuel flow",
    "P50": "LPT outlet pressure",
}
COVERAGE_METHODS = {
    "cqr_unit": ("Unit-level CQR", True),
    "cqr_split": ("Window-level CQR", True),
    "qr_uncal": ("Quantile model, uncalibrated", False),
    "ens_uncal": ("Fold ensemble, uncalibrated", False),
}
POLICIES = {
    "fixed_pooled": "Fixed, one interval",
    "fixed_subset": "Fixed, per subset",
    "point": "Point threshold",
    "conformal_a10": "Interval policy",
    "oracle": "Oracle",
}


def load(stem: str) -> dict[str, Any]:
    """One results document by file stem."""
    return dict(json.loads((RESULTS / f"{stem}.json").read_text()))


def get(doc: dict[str, Any], path: str) -> Any:
    """Walk a slash path (``a/b/c``, JSON-pointer style) into a results document."""
    cur: Any = doc
    for key in path.split("/"):
        cur = cur[key]
    return cur


def val(stem: str, path: str, digits: int, scale: float = 1.0) -> dict[str, Any]:
    """A number with its source: ``{"value", "source": {"file", "path"}}``."""
    x = float(get(load(stem), path)) * scale
    return {"value": round(x, digits), "source": {"file": stem, "path": path}}


def _src(stem: str, path: str) -> dict[str, str]:
    return {"file": stem, "path": path}


def residual_gain() -> dict[str, Any]:
    """Per-engine healthy baseline: DS02 LightGBM, same cycles, inputs differ only."""
    path = "summary/test_per_cycle_ge6_capped/rmse/mean"
    without = float(get(load(DS02_NORES6), path))
    with_ = float(get(load(DS02_RES), path))
    return {
        "without": round(without, 2),
        "with": round(with_, 2),
        "reduction_pct": round(100 * (without - with_) / without, 1),
        "unit": "cycles RMSE",
        "sources": [_src(DS02_NORES6, path), _src(DS02_RES, path)],
    }


def coverage() -> dict[str, Any]:
    """Unit-level CQR coverage at alpha = 0.10 on each setting with enough engines."""
    path = "summary/cqr_unit/0.10/coverage/mean"
    rows = []
    for stem, label in CONFORMAL.items():
        doc = load(stem)
        rows.append(
            {
                "setting": label,
                "coverage_pct": round(100 * float(get(doc, path)), 1),
                "n_cal_units": int(doc["n_cal_units"]),
                "alpha_lo": float(doc["alpha_lo"]),
                "alpha_hi": float(doc["alpha_hi"]),
            }
        )
    covs = [r["coverage_pct"] for r in rows]
    target = round(100 * (1 - float(load(POOLED_CQR)["alpha"])), 0)
    return {
        "target_pct": target,
        "min_pct": min(covs),
        "max_pct": max(covs),
        "settings": rows,
        "sources": [_src(stem, path) for stem in CONFORMAL],
    }


def nets_vs_lgbm() -> dict[str, Any]:
    """Best deep net vs LightGBM on DS02 test (cycles >= 6), and the validation ranking."""
    ranking = load(RANKING)["ranking"]
    path = "summary/test_per_cycle_ge6_capped/rmse"
    best_net: dict[str, Any] | None = None
    for row in ranking:
        if row["family"] in NETS:
            stat = get(load(row["experiment"]), path)
            if best_net is None or stat["mean"] < best_net["rmse"]:
                best_net = {
                    "experiment": row["experiment"],
                    "family": row["family"],
                    "rmse": float(stat["mean"]),
                    "std": float(stat["std"]),
                    "rank": int(row["rank"]),
                }
    assert best_net is not None
    lgbm = next(r for r in ranking if r["family"] == "lgbm" and r["experiment"] == DS02_RES)
    lstat = get(load(DS02_RES), path)
    gap = lstat["mean"] - best_net["rmse"]
    return {
        "net": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in best_net.items()},
        "lgbm": {
            "rmse": round(float(lstat["mean"]), 2),
            "std": round(float(lstat["std"]), 2),
            "rank": int(lgbm["rank"]),
        },
        "gap": round(gap, 2),
        "within_net_std": abs(gap) <= best_net["std"],
        "n_configs_ranked": len(ranking),
        "sources": [
            _src(best_net["experiment"], path),
            _src(DS02_RES, path),
            _src(RANKING, "ranking"),
        ],
    }


def failures() -> dict[str, Any]:
    """Engines failing in service per policy, out of the pooled held-out test engines."""
    doc = load(POLICY)
    pol = doc["results"]["test"]["policies"]
    names = {
        "conformal_a10": "Conformal lower bound",
        "point": "Point threshold",
        "fixed_subset": "Fixed interval",
    }
    base = "results/test/policies"
    return {
        "n_engines": int(pol["conformal_a10"]["n_engines"]),
        "policies": [
            {
                "key": k,
                "label": label,
                "failures": round(float(pol[k]["n_failures"]["mean"]), 2),
                "cost_per_engine": round(float(pol[k]["cost_per_engine"]["mean"]), 3),
            }
            for k, label in names.items()
        ],
        "cost_ratio": float(doc["assumptions"]["cost_ratio"]),
        "lead": int(doc["assumptions"]["lead"]),
        "sources": [_src(POLICY, f"{base}/{k}/n_failures/mean") for k in names],
    }


def steps() -> list[dict[str, Any]]:
    """The four pinned engine steps, each with one number from the results."""
    eda = load(EDA)["residual_drift"]
    t50 = [float(v["last5_mean"]) for v in eda["T50"].values()]
    t50_pre = [float(v["pre_onset_mean"]) for v in eda["T50"].values()]
    pooled = load(POOLED_CQR)
    a10 = "summary/cqr_unit/0.10"
    pol = load(POLICY)["results"]["test"]
    sv = pol["savings"]["conformal_a10"]["fixed_subset"]["pct_of_base"]
    within = float(sv["lo"]) <= 0.0 <= float(sv["hi"])
    return [
        {
            "word": "DETECT",
            "figure": f"{min(t50):.2f}–{max(t50):.2f} σ",
            "figure_label": (
                f"T50 residual over each engine's last 5 flights, up from within "
                f"±{max(abs(x) for x in t50_pre):.2f} σ before damage onset "
                f"({len(t50)} DS02 engines)"
            ),
            "source": _src(EDA, "residual_drift/T50/*/last5_mean"),
        },
        {
            "word": "PREDICT",
            "figure": f"{float(get(pooled, a10 + '/point_median_rmse_capped')):.1f} cycles",
            "figure_label": (
                f"RMSE of the median prediction on {int(pooled['n_test_units'])} held-out engines"
            ),
            "source": _src(POOLED_CQR, a10 + "/point_median_rmse_capped"),
        },
        {
            "word": "CALIBRATE",
            "figure": f"{100 * float(get(pooled, a10 + '/coverage/mean')):.1f} %",
            "figure_label": (
                f"coverage at a {100 * (1 - float(pooled['alpha'])):.0f} % target, mean width "
                f"{float(get(pooled, a10 + '/mean_width/mean')):.1f} cycles"
            ),
            "source": _src(POOLED_CQR, a10 + "/coverage/mean"),
        },
        {
            "word": "DECIDE",
            "figure": (
                f"{float(pol['policies']['conformal_a10']['cost_per_engine']['mean']):.2f} vs "
                f"{float(pol['policies']['fixed_subset']['cost_per_engine']['mean']):.2f}"
            ),
            "figure_label": (
                "cost per engine, interval policy vs fixed interval"
                + (" (within bootstrap uncertainty)" if within else "")
            ),
            "within_uncertainty": within,
            "source": _src(POLICY, "results/test/policies/*/cost_per_engine/mean"),
        },
    ]


def charts() -> dict[str, Any]:
    """Series for the three interlude charts, re-plotted on the page in its own palette."""
    pooled = load(POOLED_CQR)
    a10 = pooled["summary"]
    target = round(100 * (1 - float(pooled["alpha"])))
    n = int(pooled["n_test_units"])
    rows = []
    for key, (label, calibrated) in COVERAGE_METHODS.items():
        st = a10[key]["0.10"]
        ci = st["bootstrap_ci_coverage"]
        rows.append(
            {
                "label": label,
                "calibrated": calibrated,
                "pct": round(100 * float(st["coverage"]["mean"]), 1),
                "lo": round(100 * float(ci["lo"]), 1),
                "hi": round(100 * float(ci["hi"]), 1),
            }
        )
    eda = load(EDA)["residual_drift"]

    def sigma_range(vals: list[float]) -> str:
        # Same formatting as the DETECT step figure, with true minus signs.
        lo, hi = (f"{v:.2f}".replace("-", "\u2212") for v in (min(vals), max(vals)))
        return f"{lo}–{hi} σ"

    sensors = [
        {
            "code": code,
            "name": name,
            "range": sigma_range([float(v["last5_mean"]) for v in eda[code].values()]),
            "engines": [
                {
                    "unit": int(u),
                    "pre": round(float(v["pre_onset_mean"]), 3),
                    "last5": round(float(v["last5_mean"]), 3),
                }
                for u, v in eda[code].items()
            ],
        }
        for code, name in SENSORS.items()
    ]
    n_eng = len(sensors[0]["engines"])
    pol = load(POLICY)["results"]["test"]["policies"]
    points = [
        {
            "key": k,
            "label": label,
            "failures": round(float(pol[k]["n_failures"]["mean"]), 2),
            "waste": round(float(pol[k]["mean_waste"]["mean"]), 1),
            "highlight": k == "conformal_a10",
        }
        for k, label in POLICIES.items()
    ]
    n_pol = int(pol["conformal_a10"]["n_engines"])
    return {
        "coverage": {
            "caption": f"Coverage on {n} held-out engines, {target} % target",
            "target_pct": target,
            "rows": rows,
            "source": _src(POOLED_CQR, "summary/*/0.10/{coverage,bootstrap_ci_coverage}"),
        },
        "drift": {
            "caption": f"Residuals before damage vs last 5 flights, {n_eng} engines",
            "sensors": sensors,
            "source": _src(EDA, "residual_drift/*/*/{pre_onset_mean,last5_mean}"),
        },
        "policy": {
            "caption": f"Failures vs wasted life per policy, {n_pol} engines",
            "n_engines": n_pol,
            "points": points,
            "source": _src(POLICY, "results/test/policies/*/{n_failures,mean_waste}/mean"),
        },
    }


def num(x: float, digits: int) -> str:
    """Format for display; drop a zero fraction (``2.00`` -> ``2``)."""
    out = f"{x:.{digits}f}"
    return out.split(".")[0] if float(out) == int(float(out)) else out


FAMILY = {"tcn": "TCN", "tsmixer": "TSMixer", "transformer": "Transformer"}


def display(n: dict[str, Any]) -> dict[str, str]:
    """Display strings for the page, formatted from the numbers above (no new values)."""
    rg, cv, nl, fl = n["residual_gain"], n["coverage"], n["nets_vs_lgbm"], n["failures"]
    pol = {p["key"]: p for p in fl["policies"]}
    return {
        "residual_pct": num(rg["reduction_pct"], 1),
        "residual_without": f"{rg['without']:.2f}",
        "residual_with": f"{rg['with']:.2f}",
        "cov_min": f"{cv['min_pct']:.1f}",
        "cov_max": f"{cv['max_pct']:.1f}",
        "cov_target": num(cv["target_pct"], 0),
        "cov_n_settings": str(len(cv["settings"])),
        "net_name": FAMILY[nl["net"]["family"]],
        "net_rmse": f"{nl['net']['rmse']:.2f}",
        "net_std": f"{nl['net']['std']:.2f}",
        "lgbm_rmse": f"{nl['lgbm']['rmse']:.2f}",
        "lgbm_std": f"{nl['lgbm']['std']:.2f}",
        "lgbm_rank": str(nl["lgbm"]["rank"]),
        "n_configs": str(nl["n_configs_ranked"]),
        "nets_verdict": (
            "A tie within seed noise"
            if nl["within_net_std"]
            else ("The deep net is ahead" if nl["gap"] > 0 else "LightGBM is ahead")
        ),
        "fail_conformal": num(pol["conformal_a10"]["failures"], 2),
        "fail_point": num(pol["point"]["failures"], 2),
        "fail_fixed": num(pol["fixed_subset"]["failures"], 2),
        "n_engines": str(fl["n_engines"]),
        "cost_ratio": num(fl["cost_ratio"], 0),
        "lead": str(fl["lead"]),
    }


def build() -> dict[str, Any]:
    """Every number and figure reference the landing page shows."""
    numbers = {
        "residual_gain": residual_gain(),
        "coverage": coverage(),
        "nets_vs_lgbm": nets_vs_lgbm(),
        "failures": failures(),
    }
    return {
        "generated_by": "scripts/make_site_data.py",
        "numbers": numbers,
        "display": display(numbers),
        "steps": steps(),
        "charts": charts(),
    }


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if site/data.json is stale")
    args = ap.parse_args(argv)
    text = render(build())
    if args.check:
        if not OUT.exists() or OUT.read_text() != text:
            print("site/data.json is stale: run python3 scripts/make_site_data.py", file=sys.stderr)
            return 1
        print("site/data.json is up to date")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
