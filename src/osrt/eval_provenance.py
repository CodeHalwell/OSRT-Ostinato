"""Shared provenance helper for every OSRT evaluation script.

Every saved evaluation JSON stamps git revision, checkpoint head hash,
evaluator version, UTC timestamp, and run settings so results can never be
misattributed after evaluator or checkpoint updates.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_HEAD_BYTES = 1_048_576
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), *args],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        return out.decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        return None


def resolve_git_sha(repo_root: str | Path | None = None) -> str:
    """Return full 40-char HEAD SHA, env fallback, or `'unknown'`."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    sha = _run_git(["rev-parse", "HEAD"], root)
    if sha:
        return sha
    env_sha = os.environ.get("OSRT_GIT_SHA", "").strip()
    return env_sha or "unknown"


def resolve_git_dirty(repo_root: str | Path | None = None) -> bool | None:
    """Return whether tracked/untracked edits exist, or None outside git."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    out = _run_git(["status", "--porcelain"], root)
    if out is None:
        return None
    return bool(out)


def sha256_file_head(
    path: str | Path | None,
    head_bytes: int = DEFAULT_HEAD_BYTES,
) -> tuple[str | None, int | None]:
    """Hash the first `head_bytes` of `path` and return `(hex_digest, size_bytes)`."""
    if not path:
        return None, None
    p = Path(path)
    if not p.is_file():
        return None, None
    try:
        size = p.stat().st_size
        hasher = hashlib.sha256()
        remaining = max(0, int(head_bytes))
        with p.open("rb") as fh:
            while remaining > 0:
                chunk = fh.read(min(65_536, remaining))
                if not chunk:
                    break
                hasher.update(chunk)
                remaining -= len(chunk)
        return hasher.hexdigest(), int(size)
    except OSError:
        return None, None


def collect_eval_provenance(
    ckpt_path: str | Path | None,
    eval_name: str,
    eval_version: str,
    settings: dict[str, Any] | None = None,
    *,
    repo_root: str | Path | None = None,
    head_bytes: int = DEFAULT_HEAD_BYTES,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Collect a uniform provenance block for an evaluation JSON report."""
    ckpt_str = str(ckpt_path) if ckpt_path else None
    digest, size_bytes = sha256_file_head(ckpt_path, head_bytes=head_bytes)
    resolved_sha = (git_sha or "").strip() or resolve_git_sha(repo_root)
    dirty = resolve_git_dirty(repo_root) if not (git_sha or "").strip() else None
    return {
        "eval_name": str(eval_name),
        "eval_version": str(eval_version),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": resolved_sha,
        "git_dirty": dirty,
        "ckpt_path": ckpt_str,
        "ckpt_sha256_head": digest,
        "ckpt_size_bytes": size_bytes,
        "settings": dict(settings) if settings is not None else {},
    }
