"""Run bookkeeping shared by train and evaluate: run directories, config hash, git info."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from aerosentinel.data.prepare import DevData, prepare_dev
from aerosentinel.utils import Paths, get_paths

CONFIG_DIR = get_paths().configs


def cfg_dict(cfg: DictConfig) -> dict[str, Any]:
    """Resolved config as a plain dict, without the ``hydra`` node."""
    d = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(d, dict)
    d.pop("hydra", None)
    return {str(k): v for k, v in d.items()}


def config_hash(cfg: DictConfig) -> str:
    """Hash of everything that defines the experiment (all keys except ``seed``).

    ``allow_dirty`` is excluded too: it changes provenance checks, not results.
    """
    d = cfg_dict(cfg)
    d.pop("seed", None)
    d.pop("allow_dirty", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def run_dir(paths: Paths, name: str, seed: int) -> Path:
    """Directory holding one trained seed of an experiment (gitignored ``outputs/``)."""
    return paths.root / "outputs" / "runs" / name / f"seed_{seed}"


def raw_dir(cfg: DictConfig, paths: Paths | None = None) -> Path:
    """Raw-data directory of the configured dataset family."""
    return (paths or get_paths()).data_raw / str(cfg.data.family)


def prepare_dev_from_cfg(cfg: DictConfig) -> DevData:
    """Run :func:`aerosentinel.data.prepare.prepare_dev` with the config's data settings."""
    d = cfg.data
    return prepare_dev(
        raw_dir(cfg),
        str(d.subset),
        cap=None if d.cap is None else int(d.cap),
        window=int(d.window),
        stride=int(d.stride),
        val_frac=float(d.val_frac),
        split_seed=int(cfg.split_seed),
        n_regimes=int(d.n_regimes),
        var_threshold=float(d.var_threshold),
        max_distinct=int(d.max_distinct),
    )


#: Paths whose content determines a trained model or a metric: the package, the Hydra configs
#: and the locked environment. Edits elsewhere (README, docs, tests, reporting scripts) do not
#: change any number, so they do not make a run dirty.
COMPUTE_PATHS: tuple[str, ...] = ("src", "configs", "pyproject.toml", "uv.lock")


class DirtyTreeError(RuntimeError):
    """A run was started from uncommitted code or configs."""


def git_info(root: Path) -> dict[str, Any]:
    """Current commit SHA and whether the code that computes results differs from it.

    ``dirty`` is True when any path in :data:`COMPUTE_PATHS` has uncommitted changes,
    including untracked files there (a new, uncommitted source or config file could change
    results). Changes elsewhere do not count. Call this at process start, before any work, so
    the record describes the code that was imported.
    """

    def _git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    sha = _git("rev-parse", "HEAD") or None
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *COMPUTE_PATHS)
    return {"sha": sha, "dirty": bool(status), "paths": list(COMPUTE_PATHS)}


def require_clean(info: dict[str, Any], allow_dirty: bool) -> None:
    """Refuse to start a run from uncommitted code unless ``allow_dirty`` (tests only).

    Raises
    ------
    DirtyTreeError
        If the tree is dirty (or not a git checkout) and ``allow_dirty`` is False.
    """
    if allow_dirty:
        return
    if info.get("sha") is None or info.get("dirty"):
        raise DirtyTreeError(
            f"refusing to train from uncommitted code ({info}); commit first, "
            "or pass allow_dirty=true (tests only; recorded in the run)"
        )
