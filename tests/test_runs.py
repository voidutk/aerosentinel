"""Run provenance: git SHA and the dirty flag."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from aerosentinel.runs import DirtyTreeError, git_info, require_clean

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def test_dirty_counts_only_compute_paths(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "reports" / "results").mkdir(parents=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "t.py").write_text("y = 1\n")
    (tmp_path / "README.md").write_text("# r\n")
    (tmp_path / "reports" / "results" / "a.json").write_text("{}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    info = git_info(tmp_path)
    assert info["sha"] and len(info["sha"]) == 40 and info["dirty"] is False

    (tmp_path / "scratch.log").write_text("untracked\n")
    (tmp_path / "reports" / "results" / "a.json").write_text('{"new": 1}\n')
    (tmp_path / "README.md").write_text("# regenerated tables\n")
    (tmp_path / "tests" / "t.py").write_text("y = 2\n")  # tests compute no result
    assert git_info(tmp_path)["dirty"] is False

    (tmp_path / "configs" / "new.yaml").write_text("a: 1\n")  # untracked config counts
    assert git_info(tmp_path)["dirty"] is True
    (tmp_path / "configs" / "new.yaml").unlink()
    (tmp_path / "src" / "code.py").write_text("x = 2\n")
    assert git_info(tmp_path)["dirty"] is True


def test_require_clean() -> None:
    require_clean({"sha": "a" * 40, "dirty": False}, allow_dirty=False)
    require_clean({"sha": "a" * 40, "dirty": True}, allow_dirty=True)
    for bad in ({"sha": "a" * 40, "dirty": True}, {"sha": None, "dirty": False}):
        with pytest.raises(DirtyTreeError):
            require_clean(bad, allow_dirty=False)


def test_no_repo_gives_no_sha(tmp_path: Path) -> None:
    assert git_info(tmp_path)["sha"] is None
