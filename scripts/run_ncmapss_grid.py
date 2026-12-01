"""Run the Phase 3 N-CMAPSS experiments in stages; resumable and safe to run detached.

Usage (each stage detached, log in outputs/logs/)::

    setsid nohup uv run python scripts/run_ncmapss_grid.py --stage grid \\
        > outputs/logs/grid_grid.log 2>&1 < /dev/null &
    uv run python scripts/run_ncmapss_grid.py --status        # progress, ETA, runner alive?

Stages (run in this order):

- ``lambda``: multi-task lambda sweep (seed 0, full flight, per net). Writes
  ``ncmapss-ds02_<net>_lambda-sweep-cap48-ds10.json``; the pick minimizes the mean per-cycle
  RMSE on the folds' *validation* (early-stopping) units, so calib-unit OOF stays clean.
- ``grid``: every ``ncmapss-ds02_lgbm_*`` config (Phase 2 retrains, nores6 controls) and the
  12 net grid configs, 3 seeds each. Training only; no test split is read.
- ``rank``: ``scripts/rank_models.py`` (OOF only).
- ``evaluate``: test evaluation of every trained DS02 experiment, then ``make_tables.py``.
  Refuses to run unless the ranking JSON is committed (so the ranking provably predates any
  Phase 3 test metric).
- ``post``: cap-34 reruns of the ranked picks and DS03 leave-one-flight-class-out (train +
  aggregate). Configs come from ``scripts/make_experiment_configs.py`` after ranking.

Resuming: rerun the same command. A (experiment, seed) whose ``train_meta.json`` has the
current config hash is skipped; inside an unfinished seed, folds with a ``.done.json`` are
reused (``aerosentinel.pipelines.ncmapss.fit_fold``). Before every launch the runner checks
that code and configs are committed; training itself refuses a dirty tree as well.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from aerosentinel.runs import config_hash, git_info, run_dir
from aerosentinel.utils import get_paths

ROOT = get_paths().root
LOGS = ROOT / "outputs" / "logs"
EXP = ROOT / "configs" / "experiment"
RESULTS = ROOT / "reports" / "results"
NETS = ("tcn", "tsmixer", "transformer")
RANKING = RESULTS / "ncmapss-ds02_data_model-ranking-cap48-ds10.json"
STAGES = ("lambda", "grid", "rank", "evaluate", "post")
#: Expected folds per (experiment, seed): rotation over 6 DS02 dev units; LOFCO on DS03
#: = 3 classes x 3 val rotations + 9 rotation folds.
FOLDS = {"rotation": 6, "lofco": 18}


def stems(pattern: str) -> list[str]:
    """Experiment stems matching a glob in ``configs/experiment``."""
    return sorted(p.stem for p in EXP.glob(f"{pattern}.yaml"))


def stage_stems(stage: str) -> list[str]:
    """Experiments trained by a stage (LightGBM first: its no-residual runs are the slowest)."""
    if stage == "lambda":
        return [s for n in NETS for s in stems(f"ncmapss-ds02_{n}_multi-full-res-cap48-ds10-lam*")]
    if stage == "grid":
        lgbm = stems("ncmapss-ds02_lgbm_*")
        slow = [s for s in lgbm if "nores" in s]
        nets = [s for n in NETS for s in stems(f"ncmapss-ds02_{n}_*-cap48-ds10")]
        return slow + [s for s in lgbm if s not in slow] + nets
    if stage == "post":
        cap34 = [s for n in NETS for s in stems(f"ncmapss-ds02_{n}_*-cap34-ds10")]
        return cap34 + stems("ncmapss-ds03_*_lofco-*")
    return []


def compose_cfg(stem: str) -> DictConfig:
    """Composed Hydra config of an experiment."""
    with initialize_config_dir(str(ROOT / "configs"), version_base="1.3"):
        return compose("config", overrides=[f"experiment={stem}"])


def tasks_of(stage: str) -> list[tuple[str, int, DictConfig]]:
    """(stem, seed, cfg) for every training task of a stage."""
    out = []
    for st in stage_stems(stage):
        cfg = compose_cfg(st)
        out += [(st, int(s), cfg) for s in cfg.seeds]
    return out


def seed_state(stem: str, seed: int, cfg: DictConfig) -> dict[str, Any]:
    """Completion of one (experiment, seed): done flag, finished folds, fit seconds."""
    rd = run_dir(get_paths(), stem, seed)
    h = config_hash(cfg)
    meta = rd / "train_meta.json"
    done = meta.is_file() and json.loads(meta.read_text()).get("config_hash") == h
    secs = []
    for p in rd.glob("*.done.json") if rd.is_dir() else []:
        rec = json.loads(p.read_text())
        if rec.get("config_hash") == h:
            secs.append(float(rec["fit_seconds"]))
    protocol = str(cfg.get("protocol", "rotation"))
    return {"done": done, "folds_done": len(secs), "folds": FOLDS[protocol], "fit_seconds": secs}


def family(stem: str) -> str:
    """Model family of an experiment stem."""
    return stem.split("_")[1]


def _pid_file(stage: str) -> Path:
    return LOGS / f"grid_{stage}.pid"


def _alive(stage: str) -> bool:
    p = _pid_file(stage)
    if not p.is_file():
        return False
    try:
        os.kill(int(p.read_text().strip()), 0)
    except (OSError, ValueError):
        return False
    return True


def status(jobs: int) -> int:
    """Print done / pending fits per stage and family, an ETA, and whether runners are alive."""
    for stage in ("lambda", "grid", "post"):
        tasks = tasks_of(stage)
        if not tasks:
            print(f"[{stage}] no configs yet")
            continue
        per_fam: dict[str, list[int]] = {}
        secs: dict[str, list[float]] = {}
        left: dict[str, int] = {}
        for st, s, cfg in tasks:
            stt = seed_state(st, s, cfg)
            fam = family(st)
            f = per_fam.setdefault(fam, [0, 0])
            done_folds = stt["folds"] if stt["done"] else stt["folds_done"]
            f[0] += done_folds
            f[1] += stt["folds"]
            left[fam] = left.get(fam, 0) + stt["folds"] - done_folds
            secs.setdefault(fam, []).extend(stt["fit_seconds"])
        # ETA per family from that family's own measured fit time; a family with no finished
        # fit yet borrows the slowest measured neural family (LightGBM is far faster).
        means = {k: sum(v) / len(v) for k, v in secs.items() if v}
        net_means = [m for k, m in means.items() if k != "lgbm"]
        fallback = max(net_means) if net_means else float("nan")
        core_s = sum(n * means.get(k, fallback) for k, n in left.items() if n)
        eta_h = core_s / jobs / 3600
        alive = "RUNNING" if _alive(stage) else "not running"
        fams = ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(per_fam.items()))
        per_fit = ", ".join(f"{k} {m:.0f}" for k, m in sorted(means.items()))
        print(f"[{stage}] runner {alive}; fits done: {fams}")
        print(
            f"[{stage}] {sum(left.values())} fits left; measured s/fit: {per_fit or 'none yet'} "
            f"({jobs} parallel jobs) -> ETA {eta_h:.1f} h"
        )
    for stage in ("rank", "evaluate"):
        print(f"[{stage}] runner {'RUNNING' if _alive(stage) else 'not running'}")
    print(f"ranking JSON: {'present' if RANKING.is_file() else 'absent'}")
    return 0


def _run(cmd: list[str], log: Path, threads: int) -> int:
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def require_committed() -> None:
    """Abort unless code and configs are committed (the provenance rule)."""
    g = git_info(ROOT)
    if g["sha"] is None or g["dirty"]:
        raise SystemExit(f"uncommitted code or configs ({g}); commit before launching runs")


def train_stage(stage: str, jobs: int, threads: int) -> list[str]:
    """Train every pending (experiment, seed) of a stage; return failures."""
    py = [sys.executable, "-m"]
    todo = [(st, s) for st, s, cfg in tasks_of(stage) if not seed_state(st, s, cfg)["done"]]
    print(f"[{stage}] {len(todo)} (experiment, seed) tasks pending", flush=True)
    failed: list[str] = []

    def train(task: tuple[str, int]) -> None:
        st, s = task
        require_committed()
        rc = _run(
            [*py, "aerosentinel.train", f"experiment={st}", f"seed={s}"],
            LOGS / f"{st}_seed{s}.log",
            threads,
        )
        print(f"[{stage}] {time.strftime('%H:%M:%S')} {st} seed={s} rc={rc}", flush=True)
        if rc != 0:
            failed.append(f"train {st} seed={s} (see {LOGS / f'{st}_seed{s}.log'})")

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(train, todo))
    return failed


def lambda_summary() -> None:
    """Write the per-net lambda-sweep JSONs from the sweep runs' validation-unit RMSE."""
    for net in NETS:
        rows = []
        for st in stems(f"ncmapss-ds02_{net}_multi-full-res-cap48-ds10-lam*"):
            cfg = compose_cfg(st)
            meta = json.loads((run_dir(get_paths(), st, 0) / "train_meta.json").read_text())
            val = [float(f["best_val_rmse"]) for f in meta["folds"]]
            rows.append(
                {
                    "experiment": st,
                    "lambda": float(cfg.model.multitask.lambda_hs),
                    "val_unit_per_cycle_rmse_mean": sum(val) / len(val),
                    "val_unit_per_cycle_rmse_folds": val,
                    "epochs_run": [int(f["epochs_run"]) for f in meta["folds"]],
                    "train_git": meta["git"],
                }
            )
        if not rows:
            continue
        best = min(rows, key=lambda r: r["val_unit_per_cycle_rmse_mean"])
        shas = {r["train_git"]["sha"] for r in rows}
        if len(shas) != 1 or any(r["train_git"]["dirty"] for r in rows):
            raise RuntimeError(f"{net}: lambda-sweep runs come from several or dirty commits")
        doc = {
            "experiment": f"ncmapss-ds02_{net}_lambda-sweep-cap48-ds10",
            "dataset": "ncmapss-ds02",
            "model": net,
            "setting": "lambda-sweep-cap48-ds10",
            "written_by": "scripts/run_ncmapss_grid.py --stage lambda",
            "rule": "lambda_hs = lambda_theta = lambda; seed 0, multi-task, full flight; pick "
            "the lambda with the lowest mean per-cycle RMSE on the folds' validation "
            "(early-stopping) units. Calib-unit OOF and test units are not used.",
            "candidates": rows,
            "chosen_lambda": best["lambda"],
            "train_commit": {"sha": shas.pop(), "dirty": False},
        }
        out = RESULTS / f"{doc['experiment']}.json"
        out.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"[lambda] {net}: chose lambda = {best['lambda']:g} -> {out}")


def ranking_committed() -> bool:
    """True if the ranking JSON is tracked and unchanged since the last commit."""
    rel = RANKING.relative_to(ROOT).as_posix()
    tracked = (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True
        ).returncode
        == 0
    )
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return tracked and clean


def evaluate_stage(threads: int, pattern: str) -> list[str]:
    """Evaluate every fully trained matching experiment, then rebuild the README tables."""
    if not ranking_committed():
        raise SystemExit("commit the ranking JSON before any Phase 3 test evaluation")
    failed = []
    for st in stems(pattern):
        cfg = compose_cfg(st)
        if "-lam" in st:
            continue  # sweep runs: validation only
        if not all(seed_state(st, int(s), cfg)["done"] for s in cfg.seeds):
            print(f"[evaluate] skip {st}: not fully trained")
            continue
        rc = _run(
            [sys.executable, "-m", "aerosentinel.evaluate", f"experiment={st}"],
            LOGS / f"{st}_eval.log",
            threads,
        )
        print(f"[evaluate] {st} rc={rc}", flush=True)
        if rc != 0:
            failed.append(f"evaluate {st}")
    return failed


def main(argv: list[str] | None = None) -> int:
    """Run one stage, or print the status."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    if args.status:
        return status(args.jobs)
    if args.stage is None:
        ap.error("--stage or --status is required")
    LOGS.mkdir(parents=True, exist_ok=True)
    _pid_file(args.stage).write_text(str(os.getpid()))
    print(f"[{args.stage}] start {time.strftime('%Y-%m-%d %H:%M:%S')} git {git_info(ROOT)}")
    failed: list[str] = []
    if args.stage in ("lambda", "grid", "post"):
        failed = train_stage(args.stage, args.jobs, args.threads)
    if args.stage == "lambda" and not failed:
        lambda_summary()
    if args.stage == "rank":
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "rank_models.py")], cwd=ROOT)
        failed = [] if rc.returncode == 0 else ["rank_models"]
    if args.stage == "evaluate":
        failed = evaluate_stage(args.threads * args.jobs, "ncmapss-ds02_*")
    if args.stage == "post" and not failed:
        failed = evaluate_stage(args.threads * args.jobs, "ncmapss-ds0[23]_*_*-cap[34][46]-ds10")
    if args.stage in ("evaluate", "post"):
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tables.py")], cwd=ROOT)
        if rc.returncode != 0:
            failed.append("make_tables")
    print(f"[{args.stage}] end {time.strftime('%Y-%m-%d %H:%M:%S')}")
    if failed:
        print("\n".join(["FAILED:", *failed]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
