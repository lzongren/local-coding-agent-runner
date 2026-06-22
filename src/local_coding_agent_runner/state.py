"""Persistent state for managed local servers."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .paths import state_file


@dataclass
class ManagedServer:
    backend: str
    pid: int
    model: str
    host: str
    port: int
    base_url: str
    log_file: str
    started_at: float
    command: list

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.time() - self.started_at)


class StateStore:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or state_file()

    def read_raw(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {"servers": {}}
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {"servers": {}}
        if not isinstance(data, dict):
            return {"servers": {}}
        data.setdefault("servers", {})
        return data

    def write_raw(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        tmp.replace(self.path)

    def get_server(self, backend: str) -> Optional[ManagedServer]:
        raw = self.read_raw().get("servers", {}).get(backend)
        if not isinstance(raw, dict):
            return None
        try:
            return ManagedServer(
                backend=str(raw["backend"]),
                pid=int(raw["pid"]),
                model=str(raw["model"]),
                host=str(raw["host"]),
                port=int(raw["port"]),
                base_url=str(raw["base_url"]),
                log_file=str(raw["log_file"]),
                started_at=float(raw["started_at"]),
                command=list(raw.get("command", [])),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def set_server(self, server: ManagedServer) -> None:
        data = self.read_raw()
        servers = data.setdefault("servers", {})
        servers[server.backend] = asdict(server)
        self.write_raw(data)

    def clear_server(self, backend: str) -> None:
        data = self.read_raw()
        servers = data.setdefault("servers", {})
        if backend in servers:
            del servers[backend]
            self.write_raw(data)
