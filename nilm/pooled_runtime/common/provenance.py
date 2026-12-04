"""Best-effort source provenance. This module has no dependency on other pipelines."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def git_info(root=None):
    # Use the source location, never the caller's current directory or ambient
    # GIT_DIR/GIT_WORK_TREE (which may point at an unrelated checkout).
    root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
    result = {"status": "unavailable", "commit": None, "branch": None,
              "dirty": None, "reason": None}
    if not (root / ".git").exists():
        result["reason"] = "source_repository_not_found"
        return result
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(key, None)
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", env=env, timeout=10)
    try:
        commit = git("rev-parse", "--verify", "HEAD^{commit}")
        if commit.returncode != 0:
            result["reason"] = "git_commit_unavailable"
            return result
        result["commit"] = commit.stdout.strip()
        branch = git("symbolic-ref", "--quiet", "--short", "HEAD")
        result["branch"] = branch.stdout.strip() if branch.returncode == 0 else None
        status = git("status", "--porcelain=v1", "--untracked-files=normal")
        if status.returncode != 0:
            result.update(status="partial", reason="git_worktree_status_unavailable")
            return result
        result.update(status="ok", dirty=bool(status.stdout.strip()))
    except (OSError, subprocess.TimeoutExpired):
        result["status"] = "partial" if result["commit"] else "unavailable"
        result["reason"] = "git_command_unavailable_or_timeout"
    return result


def provenance(model_version, package_version, stage, models=None):
    return {"schema": "nilm_provenance/1", "model_version": model_version,
            "package_version": package_version, "stage": stage,
            "models": list(models or []), "git": git_info()}
