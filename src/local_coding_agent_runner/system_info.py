"""Environment metadata for reproducible experiment output."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Dict, Optional

from .backends import LiteLLMBackend, LMStudioBackend, RapidMLXBackend
from .proc import command_exists, run_command


def snapshot() -> Dict[str, object]:
    rapid = RapidMLXBackend()
    litellm = LiteLLMBackend()
    lmstudio = LMStudioBackend()
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": _memory_bytes(),
        "rapid_mlx_version": rapid.version(),
        "codex_version": _version(["codex", "--version"]) if command_exists("codex") else None,
        "claude_version": _version(["claude", "--version"]) if command_exists("claude") else None,
        "lms_version": _version(["lms", "--version"]) if command_exists("lms") else None,
        "litellm_base_url": litellm.base_url,
        "cwd": str(Path.cwd()),
    }
    try:
        info["lmstudio_status"] = lmstudio.server_status_text()
    except Exception as exc:
        info["lmstudio_status"] = str(exc)
    return info


def _version(args: list) -> Optional[str]:
    result = run_command(args, timeout=15.0)
    text = (result.stdout or result.stderr).strip()
    if not text:
        return None
    text = " ".join(text.split())
    if result.returncode != 0:
        text = f"error ({result.returncode}): {text}"
    if len(text) > 500:
        return text[:497] + "..."
    return text


def _memory_bytes() -> Optional[int]:
    if platform.system() == "Darwin":
        result = run_command(["sysctl", "-n", "hw.memsize"], timeout=5.0)
        if result.ok:
            try:
                return int(result.stdout.strip())
            except ValueError:
                return None
    return None


def pid_rss_bytes(pid: Optional[int]) -> Optional[int]:
    if pid is None:
        return None
    result = run_command(["ps", "-o", "rss=", "-p", str(pid)], timeout=5.0)
    if not result.ok:
        return None
    try:
        return int(result.stdout.strip()) * 1024
    except ValueError:
        return None
