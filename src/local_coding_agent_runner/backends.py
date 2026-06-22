"""Backend adapters for Rapid-MLX, LiteLLM, and LM Studio."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .http_client import get_json, post_json
from .paths import default_rapid_log, default_rapid_mlx_bin, legacy_rapid_log
from .proc import CommandResult, command_exists, listening_pids, pid_alive, quote_command, run_command, terminate_pid
from .state import ManagedServer, StateStore


@dataclass
class BackendStatus:
    backend: str
    running: bool
    healthy: bool
    model: Optional[str]
    pid: Optional[int]
    base_url: str
    message: str
    log_file: Optional[str] = None


@dataclass
class StartResult:
    ok: bool
    backend: str
    model: str
    base_url: str
    load_s: Optional[float]
    message: str


class RapidMLXBackend:
    name = "rapid-mlx"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        default_model: Optional[str] = None,
        rapid_mlx_bin: Optional[Path] = None,
        log_file: Optional[Path] = None,
        state: Optional[StateStore] = None,
    ) -> None:
        self.host = host
        self.port = int(port or os.environ.get("LLM_PORT", "8000"))
        self.default_model = default_model or os.environ.get("LLM_DEFAULT_MODEL", "qwen3-coder-30b")
        self.rapid_mlx_bin = rapid_mlx_bin or default_rapid_mlx_bin()
        self.log_file = log_file or default_rapid_log()
        self.state = state or StateStore()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_base_url(self) -> str:
        return f"{self.base_url}/v1"

    def ensure_available(self) -> None:
        if not self.rapid_mlx_bin.exists() or not os.access(str(self.rapid_mlx_bin), os.X_OK):
            raise RuntimeError(
                "rapid-mlx is not available. Install rapid-mlx on PATH or set "
                f"RAPID_MLX_BIN to the executable path. Resolved path: {self.rapid_mlx_bin}"
            )

    def health(self) -> Optional[Dict]:
        result = get_json(f"{self.base_url}/health", timeout=2.0)
        if not result.ok:
            return None
        try:
            return result.json()
        except json.JSONDecodeError:
            return None

    def is_healthy(self) -> bool:
        health = self.health()
        return bool(health and health.get("ready") is True)

    def current_model(self) -> Optional[str]:
        health = self.health()
        if not health:
            return None
        model = health.get("model_name") or health.get("model")
        return str(model) if model else None

    def status(self) -> BackendStatus:
        state = self.state.get_server(self.name)
        pid = state.pid if state else None
        if pid is not None and not pid_alive(pid):
            self.state.clear_server(self.name)
            pid = None
        health = self.health()
        healthy = bool(health and health.get("ready") is True)
        model = None
        if state and state.model:
            model = state.model
        if health:
            model = str(health.get("model_name") or model or "")
        if pid is None and not healthy:
            return BackendStatus(self.name, False, False, None, None, self.base_url, "not running", str(self.log_file))
        if not healthy:
            return BackendStatus(self.name, True, False, model, pid, self.base_url, "process alive but health check failed", str(self.log_file))
        return BackendStatus(self.name, True, True, model, pid, self.base_url, "ready", str(self.log_file))

    def start(self, model: Optional[str] = None, timeout_s: float = 300.0) -> StartResult:
        self.ensure_available()
        model_name = model or self.default_model
        status = self.status()
        if status.running and status.healthy:
            return StartResult(True, self.name, status.model or model_name, self.base_url, 0.0, "already running")

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = self.log_file.open("ab")
        command = [str(self.rapid_mlx_bin), "serve", model_name, "--host", self.host, "--port", str(self.port)]
        started = time.perf_counter()
        proc = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.state.set_server(
            ManagedServer(
                backend=self.name,
                pid=int(proc.pid),
                model=model_name,
                host=self.host,
                port=self.port,
                base_url=self.base_url,
                log_file=str(self.log_file),
                started_at=time.time(),
                command=command,
            )
        )

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.is_healthy():
                return StartResult(True, self.name, model_name, self.base_url, time.perf_counter() - started, "ready")
            if proc.poll() is not None:
                return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, f"process exited with {proc.returncode}")
            time.sleep(2.0)
        return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, "readiness timeout")

    def stop(self, timeout_s: float = 15.0) -> str:
        state = self.state.get_server(self.name)
        if not state:
            status = self.status()
            if not status.running:
                return "not running"
            if status.healthy:
                pids = listening_pids(self.port)
                if not pids:
                    return "unmanaged-running"
                outcomes = [terminate_pid(pid, timeout_s) for pid in pids]
                if all(outcome == "not-running" for outcome in outcomes):
                    return "not running"
                if any(outcome == "force-stopped" for outcome in outcomes):
                    return "force-stopped"
                return "stopped"
            return "unmanaged-running"
        outcome = terminate_pid(state.pid, timeout_s)
        self.state.clear_server(self.name)
        if outcome == "not-running":
            return "not running"
        return outcome

    def models(self, args: Optional[Sequence[str]] = None) -> CommandResult:
        self.ensure_available()
        return run_command([str(self.rapid_mlx_bin), "models"] + list(args or []), timeout=60.0)

    def version(self) -> Optional[str]:
        if not self.rapid_mlx_bin.exists():
            return None
        result = run_command([str(self.rapid_mlx_bin), "version"], timeout=10.0)
        text = (result.stdout or result.stderr).strip()
        return text or None

    def launch_claude(self, args: Sequence[str]) -> int:
        if not command_exists("claude"):
            raise RuntimeError("claude CLI is not installed or not in PATH")
        status = self.status()
        if not status.healthy:
            started = self.start()
            if not started.ok:
                raise RuntimeError(f"failed to start rapid-mlx: {started.message}")
        state = self.state.get_server(self.name)
        model = state.model if state else self.default_model
        env = os.environ.copy()
        env.update(
            {
                "ANTHROPIC_BASE_URL": self.base_url,
                "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN", "not-needed"),
                "ANTHROPIC_MODEL": model,
                "API_TIMEOUT_MS": os.environ.get("API_TIMEOUT_MS", "1800000"),
            }
        )
        return subprocess.call(["claude"] + list(args), env=env)


class LMStudioBackend:
    name = "lmstudio"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        default_model: Optional[str] = None,
        default_context: Optional[int] = None,
    ) -> None:
        self.host = host
        self.port = int(port or os.environ.get("LMSTUDIO_PORT", "1234"))
        self.default_model = default_model or os.environ.get("LLM_CODEX_MODEL", "qwen3-coder-30b-a3b-instruct")
        self.default_context = int(default_context or os.environ.get("LLM_CODEX_CONTEXT", "32768"))

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_base_url(self) -> str:
        return f"{self.base_url}/v1"

    def ensure_available(self) -> None:
        if not command_exists("lms"):
            raise RuntimeError("LM Studio CLI 'lms' is not installed or not in PATH")

    def server_status_text(self) -> str:
        self.ensure_available()
        result = run_command(["lms", "server", "status"], timeout=20.0)
        return (result.stdout + result.stderr).strip()

    def server_running(self) -> bool:
        text = self.server_status_text().lower()
        return "running on port" in text or f":{self.port}" in text

    def start_server(self) -> CommandResult:
        self.ensure_available()
        return run_command(["lms", "server", "start"], timeout=60.0)

    def stop_server(self) -> CommandResult:
        self.ensure_available()
        return run_command(["lms", "server", "stop"], timeout=60.0)

    def unload_all(self) -> CommandResult:
        self.ensure_available()
        return run_command(["lms", "unload", "--all"], timeout=120.0)

    def loaded_models(self) -> str:
        result = run_command(["lms", "ps"], timeout=60.0)
        return result.stdout + result.stderr

    def model_loaded(self, model: str) -> bool:
        return model in self.loaded_models()

    def load_model(self, model: str, context: int) -> CommandResult:
        return run_command(["lms", "load", model, "--context-length", str(context), "--gpu", "max"], timeout=600.0)

    def wait_for_models_endpoint(self, timeout_s: float = 60.0) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            result = get_json(f"{self.api_base_url}/models", timeout=5.0)
            if result.ok:
                return True
            time.sleep(1.0)
        return False

    def responses_smoke(self, model: str) -> CommandResult:
        payload = {
            "model": model,
            "input": "Reply with exactly: ok",
            "max_output_tokens": 4,
            "stream": False,
        }
        result = post_json(
            f"{self.api_base_url}/responses",
            payload,
            headers={"Authorization": f"Bearer {os.environ.get('LMSTUDIO_API_KEY', 'not-needed')}"},
            timeout=60.0,
        )
        stdout = result.body
        stderr = result.error or ""
        return CommandResult(["POST", f"{self.api_base_url}/responses"], 0 if result.ok else 1, stdout, stderr)

    def status(self) -> BackendStatus:
        try:
            running = self.server_running()
        except (RuntimeError, OSError) as exc:
            return BackendStatus(self.name, False, False, None, None, self.base_url, str(exc))
        if not running:
            return BackendStatus(self.name, False, False, None, None, self.base_url, "not running")
        models_ok = get_json(f"{self.api_base_url}/models", timeout=5.0).ok
        return BackendStatus(self.name, True, models_ok, None, None, self.base_url, "ready" if models_ok else "server running but API not ready")

    def start(self, model: Optional[str] = None, context: Optional[int] = None, timeout_s: float = 120.0) -> StartResult:
        self.ensure_available()
        model_name = model or self.default_model
        context_length = int(context or self.default_context)
        started = time.perf_counter()

        if not self.server_running():
            server_result = self.start_server()
            if not server_result.ok:
                return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, _summarize_result(server_result))

        if not self.wait_for_models_endpoint(timeout_s=timeout_s):
            return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, "LM Studio API readiness timeout")

        if not self.model_loaded(model_name):
            load_result = self.load_model(model_name, context_length)
            if not load_result.ok:
                return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, _summarize_result(load_result))

        smoke = self.responses_smoke(model_name)
        if not smoke.ok:
            return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, "responses smoke failed: " + _summarize_result(smoke))

        return StartResult(True, self.name, model_name, self.base_url, time.perf_counter() - started, "ready")

    def stop(self) -> str:
        self.ensure_available()
        unload = self.unload_all()
        stop = self.stop_server()
        if stop.ok:
            return "stopped"
        return "unload: " + _summarize_result(unload) + "; stop: " + _summarize_result(stop)

    def launch_codex(self, args: Sequence[str], profile: str = "lmstudio") -> int:
        if not command_exists("codex"):
            raise RuntimeError("codex CLI is not installed or not in PATH")
        started = self.start()
        if not started.ok:
            raise RuntimeError(f"failed to prepare LM Studio: {started.message}")
        env = os.environ.copy()
        env["LMSTUDIO_API_KEY"] = os.environ.get("LMSTUDIO_API_KEY", "not-needed")
        return subprocess.call(["codex", "-p", profile] + list(args), env=env)


class LiteLLMBackend:
    name = "litellm"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
    ) -> None:
        self.host = host
        self.port = int(port or os.environ.get("LITELLM_PORT", "4000"))
        self._base_url = (base_url or os.environ.get("LITELLM_BASE_URL") or os.environ.get("LLM_CODEX_BASE_URL") or "").rstrip("/")
        self.default_model = default_model or os.environ.get("LLM_CODEX_MODEL", os.environ.get("LITELLM_MODEL", "qwen3-coder-30b"))

    @property
    def base_url(self) -> str:
        return self._base_url or f"http://{self.host}:{self.port}"

    @property
    def api_base_url(self) -> str:
        return f"{self.base_url}/v1"

    def status(self) -> BackendStatus:
        models = get_json(f"{self.api_base_url}/models", timeout=5.0)
        if not models.ok:
            return BackendStatus(self.name, False, False, None, None, self.base_url, "LiteLLM endpoint not ready")
        return BackendStatus(self.name, True, True, None, None, self.base_url, "ready")

    def start(self, model: Optional[str] = None, timeout_s: float = 60.0) -> StartResult:
        model_name = model or self.default_model
        started = time.perf_counter()
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.status().healthy:
                return StartResult(True, self.name, model_name, self.base_url, time.perf_counter() - started, "ready")
            time.sleep(1.0)
        return StartResult(False, self.name, model_name, self.base_url, time.perf_counter() - started, "LiteLLM API readiness timeout")

    def stop(self) -> str:
        return "not managed"

    def launch_codex(self, args: Sequence[str], profile: str = "litellm") -> int:
        if not command_exists("codex"):
            raise RuntimeError("codex CLI is not installed or not in PATH")
        started = self.start()
        if not started.ok:
            raise RuntimeError(f"failed to prepare LiteLLM: {started.message}")
        env = os.environ.copy()
        api_key = os.environ.get("LITELLM_API_KEY", os.environ.get("OPENAI_API_KEY", "not-needed"))
        env["OPENAI_API_KEY"] = api_key
        env["LITELLM_API_KEY"] = api_key
        return subprocess.call(["codex", "-p", profile] + list(args), env=env)


def _summarize_result(result: CommandResult, limit: int = 800) -> str:
    text = (result.stdout + "\n" + result.stderr).strip()
    if not text:
        text = f"{quote_command(result.args)} exited {result.returncode}"
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def rapid_log_candidates() -> List[Path]:
    candidates = [default_rapid_log(), legacy_rapid_log()]
    unique: List[Path] = []
    for path in candidates:
        if path not in unique:
            unique.append(path)
    return unique
