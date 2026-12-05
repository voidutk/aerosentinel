"""Phase 5 figures (maintenance policies) -> ``reports/figures/``.

Usage: ``uv run python scripts/make_policy_report.py`` (after ``scripts/run_policy.py --stage
simulate``).

1. ``phase5_cost_vs_alpha.png``: cost per engine of the conformal lower-bound policy against
   total alpha, one panel per C_f/C_p, on the pooled test engines (95 % unit-bootstrap
   interval) and on dev out of fold (dashed). Reference lines: the two fixed-interval
   baselines, the OOF-tuned point threshold and the oracle.
2. ``phase5_failure_vs_waste.png``: failure rate against mean wasted cycles per engine on the
   pooled test engines, every policy and C_f/C_p, with bootstrap whiskers; the oracle sits at
   the origin.

Numbers come only from ``reports/results/ncmapss-pooled_lgbm_policy-*-cf*-l*.json``.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt

from aerosentinel.utils import get_paths
from aerosentinel.viz import NEUTRAL, SERIES, TEXT_2, apply_style, save

CONFORMAL, FIXED, POINT = SERIES[0], SERIES[1], SERIES[2]


def load_docs() -> list[dict[str, Any]]:
    """Pooled policy documents by increasing C_f/C_p."""
    paths = get_paths()
    docs = [
        json.loads(p.read_text())
        for p in sorted(paths.results.glob("ncmapss-pooled_lgbm_policy-*-cf*-l*.json"))
    ]
    return sorted(docs, key=lambda d: float(d["assumptions"]["cost_ratio"]))


def _pol(a: float) -> str:
    return f"conformal_a{round(100 * a):02d}"


def cost_vs_alpha(docs: list[dict[str, Any]]) -> plt.Figure:
    """One panel per cost ratio; x = alpha, y = cost per engine."""
    fig, axes = plt.subplots(1, len(docs), figsize=(4.1 * len(docs), 3.8), squeeze=False)
    for ax, d in zip(axes[0], docs, strict=True):
        grid = [float(a) for a in d["alpha_grid"]]
        t, dv = d["results"]["test"], d["results"]["dev_oof"]
        y = [t["policies"][_pol(a)]["cost_per_engine"]["mean"] for a in grid]
        lo = [t["ci"][_pol(a)]["cost"]["lo"] for a in grid]
        hi = [t["ci"][_pol(a)]["cost"]["hi"] for a in grid]
        ydev = [dv["policies"][_pol(a)]["cost_per_engine"]["mean"] for a in grid]
        ax.fill_between(grid, lo, hi, color=CONFORMAL, alpha=0.15, lw=0)
        ax.plot(grid, y, "-o", color=CONFORMAL, ms=8, mec="white", mew=2,
                label="conformal, test (95 % CI)")  # fmt: skip
        ax.plot(grid, ydev, "--", color=CONFORMAL, lw=1.4, label="conformal, dev OOF")
        refs = (
            ("fixed_subset", "fixed interval, T* per subset", FIXED, "-"),
            ("fixed_pooled", "fixed interval, pooled T*", FIXED, ":"),
            ("point", "point threshold (OOF margin)", POINT, "-"),
            ("oracle", "oracle", NEUTRAL, "-"),
        )
        for key, lbl, color, ls in refs:
            v = t["policies"][key]["cost_per_engine"]["mean"]
            ax.axhline(v, color=color, ls=ls, lw=1.4, label=lbl)
        ax.set_xscale("log")
        ax.set_xticks(grid)
        ax.set_xticklabels([f"{a:.2f}" for a in grid])
        ax.minorticks_off()
        ax.set_xlabel("total α of the lower bound (removal when lower bound ≤ L)")
        ax.set_title(f"C_f / C_p = {float(d['assumptions']['cost_ratio']):g}")
    axes[0][0].set_ylabel("cost per engine (C_p = 1)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    n = docs[0]["results"]["test"]["policies"]["oracle"]["n_engines"]
    fig.text(
        0.01, 1.01,
        f"Pooled N-CMAPSS DS01–07, {n} test engines, lead time L = {docs[0]['assumptions']['lead']}"
        f"; illustrative costs. Mean over {len(docs[0]['seeds'])} seeds and "
        f"{docs[0]['n_draws']} calibration draws.",
        ha="left", fontsize=8.5, color=TEXT_2,
    )  # fmt: skip
    fig.tight_layout()
    return fig


def failure_vs_waste(docs: list[dict[str, Any]]) -> plt.Figure:
    """Failure rate vs mean waste, every policy and cost ratio (test engines)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    def point(
        t: dict[str, Any],
        key: str,
        color: str,
        marker: str,
        text: str,
        lbl: str,
        offset: tuple[float, float] = (5, 5),
    ) -> None:
        p, ci = t["policies"][key], t["ci"][key]
        x, yv = p["mean_waste"]["mean"], 100 * p["failure_rate"]["mean"]
        ax.plot([ci["waste"]["lo"], ci["waste"]["hi"]], [yv, yv], color=color, lw=1.2, alpha=0.6)
        ax.plot([x, x], [100 * ci["failed"]["lo"], 100 * ci["failed"]["hi"]], color=color,
                lw=1.2, alpha=0.6)  # fmt: skip
        ax.plot([x], [yv], marker, ms=8, color=color, mec="white", mew=2, label=lbl)
        ax.annotate(text, (x, yv), xytext=offset, textcoords="offset points", fontsize=7.5,
                    color=TEXT_2)  # fmt: skip

    seen: set[str] = set()

    def once(lbl: str) -> str:
        if lbl in seen:
            return "_nolegend_"
        seen.add(lbl)
        return lbl

    tuned = (
        ("fixed_subset", FIXED, "s", "fixed interval, T* per subset"),
        ("fixed_pooled", FIXED, "D", "fixed interval, pooled T*"),
        ("point", POINT, "^", "point threshold (OOF margin)"),
    )
    for key, color, marker, lbl in tuned:
        # tuned per ratio: ratios whose tuned policy lands on the same point share one marker
        spots: dict[tuple[float, float], list[tuple[str, dict[str, Any]]]] = {}
        for d in docs:
            p = d["results"]["test"]["policies"][key]
            xy = (round(p["mean_waste"]["mean"], 6), round(p["failure_rate"]["mean"], 6))
            spots.setdefault(xy, []).append((f"{float(d['assumptions']['cost_ratio']):g}", d))
        for group in spots.values():
            ratios = ", ".join(r for r, _ in group)
            text = "every C_f/C_p" if len(group) == len(docs) else f"C_f/C_p {ratios}"
            off = (5.0, -12.0) if key in ("fixed_pooled", "point") else (5.0, 5.0)
            point(group[0][1]["results"]["test"], key, color, marker, text, once(lbl), off)
    t0 = docs[0]["results"]["test"]
    for a in docs[0]["alpha_grid"]:
        point(t0, _pol(float(a)), CONFORMAL, "o", f"α {float(a):.2f}",
              once("conformal lower bound"))  # fmt: skip
    point(t0, "oracle", NEUTRAL, "o", "oracle", once("oracle"))
    ax.set_xlabel("mean wasted cycles per engine (test)")
    ax.set_ylabel("engines failing in service (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    n = t0["policies"]["oracle"]["n_engines"]
    ax.set_title(f"Safety vs waste on {n} pooled N-CMAPSS test engines")
    fig.text(
        0.01, -0.02,
        "Whiskers: 95 % unit-cluster bootstrap intervals. Fixed-interval and point-threshold "
        "policies are tuned per C_f/C_p (labels); the conformal policy does not depend on it.",
        ha="left", fontsize=8, color=TEXT_2,
    )  # fmt: skip
    fig.tight_layout()
    return fig


def main() -> int:
    """Write both figures."""
    apply_style()
    docs = load_docs()
    if not docs:
        print("no policy results; run scripts/run_policy.py --stage simulate first")
        return 1
    out = get_paths().root / "reports" / "figures"
    save(cost_vs_alpha(docs), out / "phase5_cost_vs_alpha.png")
    save(failure_vs_waste(docs), out / "phase5_failure_vs_waste.png")
    print(f"wrote {out / 'phase5_cost_vs_alpha.png'} and {out / 'phase5_failure_vs_waste.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
