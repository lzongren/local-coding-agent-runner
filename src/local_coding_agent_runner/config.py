"""JSON experiment configuration loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


BENCHMARK_PROTOCOLS_BY_BACKEND = {
    "rapid-mlx": {"anthropic_messages", "openai_responses"},
    "lmstudio": {"openai_chat", "openai_responses"},
    "litellm": {"openai_chat", "openai_responses"},
}
AGENT_BACKENDS_BY_AGENT = {
    "command": {None, "rapid-mlx", "lmstudio", "litellm"},
    "claude_code": {None, "rapid-mlx"},
    "codex_cli": {None, "lmstudio", "litellm"},
}
OPERATING_CONDITIONS = {"unspecified", "controlled-idle", "developer-realistic"}


@dataclass
class PromptSpec:
    name: str
    prompt: str
    max_tokens: int = 128


@dataclass
class RunSpec:
    name: str
    backend: str
    protocol: str
    model: str
    start: bool = False
    stop_after: bool = False
    context_length: Optional[int] = None
    timeout_s: float = 300.0
    repetitions: int = 1
    prompts: List[PromptSpec] = field(default_factory=list)
    operating_condition: Optional[str] = None


@dataclass
class BenchmarkSuite:
    suite: str
    description: str
    hardware: Dict[str, Any]
    runs: List[RunSpec]
    operating_condition: str = "unspecified"


@dataclass
class AgentTask:
    name: str
    repo: str
    prompt: str
    command: List[str] = field(default_factory=list)
    tests: List[List[str]] = field(default_factory=list)
    timeout_s: float = 1800.0


@dataclass
class AgentRun:
    name: str
    agent: str
    backend: Optional[str] = None
    model: Optional[str] = None
    context_length: Optional[int] = None
    profile: str = "lmstudio"
    command: List[str] = field(default_factory=list)
    args: List[str] = field(default_factory=list)
    start_backend: bool = True
    stop_after: bool = False
    timeout_s: Optional[float] = None
    operating_condition: Optional[str] = None


@dataclass
class AgentTaskSuite:
    suite: str
    description: str
    tasks: List[AgentTask]
    runs: List[AgentRun] = field(default_factory=list)
    operating_condition: str = "unspecified"


def load_benchmark_suite(path: Path) -> BenchmarkSuite:
    data = _load_json(path)
    runs = [_parse_run(run) for run in _required_list(data, "runs")]
    suite = BenchmarkSuite(
        suite=str(data.get("suite") or path.stem),
        description=str(data.get("description") or ""),
        hardware=dict(data.get("hardware") or {}),
        runs=runs,
        operating_condition=str(data.get("operating_condition") or "unspecified"),
    )
    _validate_benchmark_suite(suite)
    return suite


def load_agent_task_suite(path: Path) -> AgentTaskSuite:
    data = _load_json(path)
    runs = [_parse_agent_run(raw) for raw in data.get("runs", [])]
    tasks = []
    for raw in _required_list(data, "tasks"):
        if not isinstance(raw, dict):
            raise ValueError("each task must be an object")
        tasks.append(
            AgentTask(
                name=str(_required(raw, "name")),
                repo=str(_required(raw, "repo")),
                prompt=str(_required(raw, "prompt")),
                command=[str(item) for item in raw.get("command", [])],
                tests=[[str(item) for item in cmd] for cmd in raw.get("tests", [])],
                timeout_s=float(raw.get("timeout_s", 1800.0)),
            )
        )
    suite = AgentTaskSuite(
        str(data.get("suite") or path.stem),
        str(data.get("description") or ""),
        tasks,
        runs,
        str(data.get("operating_condition") or "unspecified"),
    )
    _validate_agent_task_suite(suite)
    return suite


def _parse_agent_run(raw: Any) -> AgentRun:
    if not isinstance(raw, dict):
        raise ValueError("each agent run must be an object")
    return AgentRun(
        name=str(_required(raw, "name")),
        agent=str(_required(raw, "agent")),
        backend=str(raw["backend"]) if raw.get("backend") is not None else None,
        model=str(raw["model"]) if raw.get("model") is not None else None,
        context_length=int(raw["context_length"]) if raw.get("context_length") is not None else None,
        profile=str(raw.get("profile") or _default_profile(str(raw.get("agent", "")), str(raw["backend"]) if raw.get("backend") is not None else None)),
        command=[str(item) for item in raw.get("command", [])],
        args=[str(item) for item in raw.get("args", [])],
        start_backend=bool(raw.get("start_backend", True)),
        stop_after=bool(raw.get("stop_after", False)),
        timeout_s=float(raw["timeout_s"]) if raw.get("timeout_s") is not None else None,
        operating_condition=str(raw["operating_condition"]) if raw.get("operating_condition") is not None else None,
    )


def _parse_run(raw: Any) -> RunSpec:
    if not isinstance(raw, dict):
        raise ValueError("each run must be an object")
    prompts = []
    for prompt in _required_list(raw, "prompts"):
        if not isinstance(prompt, dict):
            raise ValueError("each prompt must be an object")
        prompts.append(
            PromptSpec(
                name=str(_required(prompt, "name")),
                prompt=str(_required(prompt, "prompt")),
                max_tokens=int(prompt.get("max_tokens", raw.get("max_tokens", 128))),
            )
        )
    return RunSpec(
        name=str(_required(raw, "name")),
        backend=str(_required(raw, "backend")),
        protocol=str(_required(raw, "protocol")),
        model=str(_required(raw, "model")),
        start=bool(raw.get("start", False)),
        stop_after=bool(raw.get("stop_after", False)),
        context_length=int(raw["context_length"]) if raw.get("context_length") is not None else None,
        timeout_s=float(raw.get("timeout_s", 300.0)),
        repetitions=int(raw.get("repetitions", 1)),
        prompts=prompts,
        operating_condition=str(raw["operating_condition"]) if raw.get("operating_condition") is not None else None,
    )


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _validate_benchmark_suite(suite: BenchmarkSuite) -> None:
    _validate_operating_condition(suite.operating_condition)
    if not suite.runs:
        raise ValueError("experiment suite must contain at least one run")
    for run in suite.runs:
        allowed = BENCHMARK_PROTOCOLS_BY_BACKEND.get(run.backend)
        if allowed is None:
            raise ValueError(f"run {run.name}: unsupported experiment backend {run.backend}")
        if run.protocol not in allowed:
            choices = ", ".join(sorted(allowed))
            raise ValueError(f"run {run.name}: protocol {run.protocol} is not supported by backend {run.backend}; expected one of {choices}")
        if run.repetitions < 1:
            raise ValueError(f"run {run.name}: repetitions must be at least 1")
        if not run.prompts:
            raise ValueError(f"run {run.name}: prompts must contain at least one prompt")
        _validate_operating_condition(run.operating_condition)
        for prompt in run.prompts:
            if not prompt.prompt.strip():
                raise ValueError(f"run {run.name} prompt {prompt.name}: prompt must not be empty")
            if prompt.max_tokens < 1:
                raise ValueError(f"run {run.name} prompt {prompt.name}: max_tokens must be at least 1")


def _validate_agent_task_suite(suite: AgentTaskSuite) -> None:
    _validate_operating_condition(suite.operating_condition)
    if not suite.tasks:
        raise ValueError("agent task suite must contain at least one task")
    uses_task_command = not suite.runs or any(run.agent == "command" and not run.command for run in suite.runs)
    for run in suite.runs:
        allowed = AGENT_BACKENDS_BY_AGENT.get(run.agent)
        if allowed is None:
            raise ValueError(f"run {run.name}: unsupported agent {run.agent}")
        if run.backend not in allowed:
            choices = ", ".join(sorted(item for item in allowed if item is not None))
            raise ValueError(f"run {run.name}: backend {run.backend} is not supported by agent {run.agent}; expected one of {choices}")
        if run.start_backend and run.backend is None:
            raise ValueError(f"run {run.name}: start_backend requires a backend")
        _validate_operating_condition(run.operating_condition)
    for task in suite.tasks:
        if not task.prompt.strip():
            raise ValueError(f"task {task.name}: prompt must not be empty")
        if task.timeout_s <= 0:
            raise ValueError(f"task {task.name}: timeout_s must be positive")
        if uses_task_command and not task.command:
            raise ValueError(f"task {task.name}: command is required when the suite has no runs or a command run has no command")


def _validate_operating_condition(value: Optional[str]) -> None:
    if value is None:
        return
    if value not in OPERATING_CONDITIONS:
        choices = ", ".join(sorted(OPERATING_CONDITIONS))
        raise ValueError(f"unsupported operating_condition {value}; expected one of {choices}")


def _default_profile(agent: str, backend: Optional[str]) -> str:
    if agent == "codex_cli" and backend:
        return backend
    return "lmstudio"


def _required(data: Dict[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"missing required key: {key}")
    return data[key]


def _required_list(data: Dict[str, Any], key: str) -> List[Any]:
    value = _required(data, key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return value
