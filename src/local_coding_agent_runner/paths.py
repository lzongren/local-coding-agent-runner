"""Filesystem locations used by the CLI."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("HOME", str(Path.home()))).expanduser()


def state_dir() -> Path:
    override = os.environ.get("LOCAL_CODING_AGENT_RUNNER_STATE_DIR") or os.environ.get("LOCAL_CODING_AGENT_TOOLKIT_STATE_DIR")
    if override:
        path = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        if xdg:
            path = Path(xdg).expanduser() / "local-coding-agent-runner"
        else:
            path = home() / ".local" / "state" / "local-coding-agent-runner"
    return _ensure_dir(path, "state")


def log_dir() -> Path:
    override = os.environ.get("LOCAL_CODING_AGENT_RUNNER_LOG_DIR") or os.environ.get("LOCAL_CODING_AGENT_TOOLKIT_LOG_DIR")
    if override:
        path = Path(override).expanduser()
    else:
        path = state_dir() / "logs"
    return _ensure_dir(path, "logs")


def default_rapid_mlx_bin() -> Path:
    override = os.environ.get("RAPID_MLX_BIN")
    if override:
        return Path(override).expanduser()
    found = shutil.which("rapid-mlx")
    if found:
        return Path(found)
    legacy = home() / ".rapid-mlx-venv" / "bin" / "rapid-mlx"
    if legacy.exists():
        return legacy
    return Path("rapid-mlx")


def default_rapid_log() -> Path:
    return Path(os.environ.get("RAPID_MLX_LOG", str(log_dir() / "rapid-mlx.log"))).expanduser()


def legacy_rapid_log() -> Path:
    return home() / ".rapid-mlx.log"


def state_file() -> Path:
    return state_dir() / "state.json"


def _ensure_dir(path: Path, name: str) -> Path:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        fallback = Path(os.environ.get("TMPDIR", "/tmp")) / f"local-coding-agent-runner-{name}-{os.getuid()}"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
