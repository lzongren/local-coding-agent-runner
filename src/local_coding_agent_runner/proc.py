"""Subprocess and process-table helpers."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


@dataclass
class CommandResult:
    args: Sequence[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def command_exists(name: str) -> bool:
    return subprocess.run(
        ["sh", "-c", "command -v \"$1\" >/dev/null 2>&1", "sh", name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def run_command(
    args: Sequence[str],
    timeout: Optional[float] = None,
    env: Optional[dict] = None,
    cwd: Optional[Path] = None,
) -> CommandResult:
    try:
        completed = subprocess.run(
            list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(cwd) if cwd else None,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        stderr = (stderr + f"\ncommand timed out after {timeout}s").strip()
        return CommandResult(args=args, returncode=124, stdout=str(stdout), stderr=stderr)
    except OSError as exc:
        return CommandResult(args=args, returncode=127, stdout="", stderr=str(exc))
    return CommandResult(args=args, returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_pid(pid: int, timeout: float = 15.0) -> str:
    if not pid_alive(pid):
        return "not-running"
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return "not-running"

    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pid_alive(pid):
            return "stopped"
        time.sleep(0.25)

    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return "stopped"
    return "force-stopped"


def listening_pids(port: int) -> List[int]:
    """Return listener PIDs for a TCP port when the platform has lsof."""
    if not command_exists("lsof"):
        return []
    result = run_command(["lsof", "-nP", "-ti", f"TCP:{port}", "-sTCP:LISTEN"], timeout=5.0)
    if not result.ok:
        return []
    pids: List[int] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid = int(line)
        except ValueError:
            continue
        if pid not in pids:
            pids.append(pid)
    return pids


def tail_file(path: Path, lines: int = 80) -> str:
    if not path.exists():
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            block = 4096
            data = b""
            while size > 0 and data.count(b"\n") <= lines:
                read_size = min(block, size)
                size -= read_size
                handle.seek(size)
                data = handle.read(read_size) + data
            return b"\n".join(data.splitlines()[-lines:]).decode("utf-8", errors="replace")
    except OSError:
        return ""


def quote_command(args: Iterable[str]) -> str:
    return " ".join(_quote_arg(arg) for arg in args)


def _quote_arg(arg: str) -> str:
    if not arg:
        return "''"
    safe = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-=.,/:@%")
    if all(ch in safe for ch in arg):
        return arg
    return "'" + arg.replace("'", "'\"'\"'") + "'"
