"""Run the Phase 4 experiments in stages; resumable and safe to run detached.

Usage::

    setsid nohup uv run python scripts/run_conformal.py --stage train \\
        > outputs/logs/conformal_train.log 2>&1 < /dev/null &
    uv run python scripts/run_conformal.py --status

Stages:

- ``train``: quantile LightGBM cross-fitting for every Phase 4 experiment, 3 seeds each, one
  process per (experiment, seed). Never reads test units. A seed whose ``train_meta.json``
  has the current config hash is skipped; unfinished seeds resume at fold level.
- ``evaluate``: interval evaluation of every experiment (CQR methods, uncalibrated
  baselines, MC dropout on the Phase 3 TCN), then ``scripts/make_tables.py``. Opens test
  units, so it refuses to run unless the Phase 4 hypotheses are committed in README.md and
  the tree is clean (checked again inside every evaluation).
- ``explain``: DS02 TreeSHAP and integrated-gradients attributions of the Phase 3 models.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from aerosentinel.runs import config_hash, git_info, run_dir
from aerosentinel.utils import get_paths

ROOT = get_paths().root
LOGS = ROOT / "outputs" / "logs"
#: Trained experiments, cheapest first (the pooled run is by far the largest).
TRAIN = (
    "cmapss-fd002_lgbm_cqr-cap125-a10",
    "cmapss-fd004_lgbm_cqr-cap125-a10",
    "ncmapss-ds02_lgbm_cqr-single-full-res-cap48-ds10-a10",
    "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10",
)
#: Evaluation-only experiments (reuse Phase 3 checkpoints).
EVAL_ONLY = ("ncmapss-ds02_tcn_mcdropout-multi-full-res-cap48-ds10-a10",)
STAGES = ("train", "evaluate", "explain")


def compose_cfg(stem: str) -> DictConfig:
    """Composed Hydra config of an experiment."""
    with initialize_config_dir(str(ROOT / "configs"), version_base="1.3"):
        return compose("config", overrides=[f"experiment={stem}"])


def trained(stem: str, seed: int) -> bool:
    """True if the seed finished training with the current config."""
    cfg = compose_cfg(stem)
    meta = run_dir(get_paths(), stem, seed) / "train_meta.json"
    return meta.is_file() and json.loads(meta.read_text())["config_hash"] == config_hash(cfg)


def _run(cmd: list[str], log: Path, threads: int) -> int:
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def require_clean() -> None:
    """Refuse to launch from a dirty tree (runs record the commit they were trained from)."""
    if git_info(ROOT).get("dirty"):
        raise SystemExit("working tree is dirty: commit code and configs first")


def stage_train(stems: list[str], jobs: int, threads: int) -> int:
    """Train every (experiment, seed) not trained yet, ``jobs`` processes at a time."""
    require_clean()
    tasks = [(s, int(seed)) for s in stems for seed in compose_cfg(s).seeds]
    todo = [t for t in tasks if not trained(*t)]
    print(f"[train] {len(tasks) - len(todo)} of {len(tasks)} (experiment, seed) already done")

    def one(t: tuple[str, int]) -> tuple[str, int, int]:
        stem, seed = t
        cmd = [sys.executable, "-m", "aerosentinel.train", f"experiment={stem}", f"seed={seed}"]
        rc = _run(cmd, LOGS / f"{stem}_seed{seed}.log", threads)
        print(f"[train] {stem} seed={seed} rc={rc}", flush=True)
        return stem, seed, rc

    with ThreadPoolExecutor(jobs) as pool:
        failed = [f"{s} seed={sd}" for s, sd, rc in pool.map(one, todo) if rc != 0]
    if failed:
        print("FAILED:\n" + "\n".join(failed), file=sys.stderr)
        return 1
    return 0


def stage_evaluate(stems: list[str], threads: int) -> int:
    """Evaluate every experiment (opens test units), then rebuild the README tables."""
    require_clean()
    failed = []
    for stem in stems:
        cmd = [sys.executable, "-m", "aerosentinel.evaluate", f"experiment={stem}"]
        rc = _run(cmd, LOGS / f"{stem}_eval.log", threads)
        print(f"[evaluate] {stem} rc={rc}", flush=True)
        if rc != 0:
            failed.append(stem)
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py")], cwd=ROOT)
    if failed or rc.returncode != 0:
        print(f"FAILED: {failed or 'make_tables'}", file=sys.stderr)
        return 1
    return 0


def stage_explain(seeds: list[int]) -> int:
    """DS02 attributions of the Phase 3 LightGBM (TreeSHAP) and TCN (integrated gradients)."""
    require_clean()
    from aerosentinel.pipelines.explain import run_ds02_attributions

    cfg = OmegaConf.create({"allow_dirty": False})
    assert isinstance(cfg, DictConfig)
    run_ds02_attributions(cfg, seeds)
    return 0


def status(stems: list[str]) -> None:
    """Folds and seeds finished per experiment."""
    for stem in stems:
        cfg = compose_cfg(stem)
        parts = []
        for seed in cfg.seeds:
            rd = run_dir(get_paths(), stem, int(seed))
            n = len(list(rd.glob("fold_*.done.json"))) if rd.is_dir() else 0
            parts.append(f"seed {seed}: {'done' if trained(stem, int(seed)) else f'{n} folds'}")
        res = (ROOT / "reports" / "results" / f"{stem}.json").is_file()
        print(f"{stem}: {', '.join(parts)}; results JSON: {'yes' if res else 'no'}")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run a stage."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="subset of experiment stems")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 3))
    args = ap.parse_args(argv)
    train_stems = [s for s in TRAIN if args.only is None or s in args.only]
    eval_stems = [s for s in (*TRAIN, *EVAL_ONLY) if args.only is None or s in args.only]
    if args.status:
        status(train_stems)
        return 0
    if args.stage == "train":
        return stage_train(train_stems, args.jobs, args.threads)
    if args.stage == "evaluate":
        return stage_evaluate(eval_stems, args.threads)
    if args.stage == "explain":
        return stage_explain([0, 1, 2])
    ap.error("pass --stage or --status")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
