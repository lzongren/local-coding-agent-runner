"""Optional coding-agent task harness."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .backends import LiteLLMBackend, LMStudioBackend, RapidMLXBackend
from .config import AgentRun
from .config import AgentTask, AgentTaskSuite
from .experience import annotate_record
from .proc import command_exists, run_command
from .results import write_jsonl, timestamp


def run_task_suite(suite: AgentTaskSuite, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict] = [
        {
            "type": "metadata",
            "suite": suite.suite,
            "description": suite.description,
            "operating_condition": suite.operating_condition,
            "created_at": time.time(),
        }
    ]
    workspace_root = out_dir / f"{suite.suite}-work-{timestamp()}"
    workspace_root.mkdir(parents=True, exist_ok=True)
    for task in suite.tasks:
        runs = suite.runs or [_legacy_run_for_task(task)]
        for run in runs:
            records.append(run_task(task, workspace_root, run, suite.operating_condition))
    path = out_dir / f"{suite.suite}-{timestamp()}.jsonl"
    write_jsonl(records, path)
    return path


def run_task(task: AgentTask, workspace_root: Path, run: AgentRun, suite_operating_condition: str = "unspecified") -> Dict:
    source = Path(task.repo).expanduser()
    task_dir = workspace_root / _safe_name(f"{run.name}-{task.name}")
    started = time.perf_counter()
    record: Dict = {
        "type": "agent_task",
        "run": run.name,
        "agent": run.agent,
        "backend": run.backend,
        "model": run.model,
        "task": task.name,
        "source_repo": str(source),
        "workspace": str(task_dir),
        "operating_condition": run.operating_condition or suite_operating_condition,
        "ok": False,
        "created_at": time.time(),
    }
    if not source.exists():
        record["error"] = f"repo does not exist: {source}"
        record["duration_s"] = time.perf_counter() - started
        return annotate_record(record)

    shutil.copytree(str(source), str(task_dir), ignore=shutil.ignore_patterns(".git", ".venv", "node_modules", "__pycache__"))
    _init_git_baseline(task_dir)
    before = _snapshot_files(task_dir)
    env = os.environ.copy()
    env["LOCAL_CODING_AGENT_RUNNER_TASK_PROMPT"] = task.prompt
    env["LOCAL_CODING_AGENT_RUNNER_TASK_REPO"] = str(task_dir)
    # Compatibility for pre-release configs that used the old project name.
    env["LOCAL_LLM_TASK_PROMPT"] = task.prompt
    env["LOCAL_LLM_TASK_REPO"] = str(task_dir)
    timeout_s = run.timeout_s or task.timeout_s
    backend_started = None
    try:
        record["agent_runtime"] = _agent_runtime(run)
        backend_started = _prepare_backend(run)
        if backend_started:
            record["backend_start"] = backend_started
            if not backend_started.get("ok"):
                record["error"] = backend_started.get("message")
        if not record.get("error"):
            log_cursor = _backend_log_cursor(run)
            command, env = _agent_command(run, task, task_dir, env)
            agent = run_command(command, timeout=timeout_s, env=env, cwd=task_dir)
            record["agent_command"] = command
            record["agent_returncode"] = agent.returncode
            record["agent_stdout"] = _truncate(agent.stdout)
            record["agent_stderr"] = _truncate(agent.stderr)
            record["tests"] = []
            tests_ok = True
            for test_cmd in task.tests:
                formatted = [_format_arg(arg, task, task_dir) for arg in test_cmd]
                result = run_command(formatted, timeout=timeout_s, env=env, cwd=task_dir)
                tests_ok = tests_ok and result.ok
                record["tests"].append(
                    {
                        "command": formatted,
                        "returncode": result.returncode,
                        "stdout": _truncate(result.stdout),
                        "stderr": _truncate(result.stderr),
                    }
                )
            record["ok"] = agent.ok and tests_ok
            backend_metrics = _backend_log_metrics(run, log_cursor)
            if backend_metrics:
                record["backend_request_metrics"] = backend_metrics
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        record["error"] = str(exc)
    finally:
        after = _snapshot_files(task_dir)
        record["changed_files"] = _changed_files(before, after)
        record["git_status"] = _git_status(task_dir)
        record["git_diff_stat"] = _git_diff_stat(task_dir)
        record["duration_s"] = time.perf_counter() - started
        if run.stop_after and backend_started:
            record["backend_stop"] = _stop_backend(run)
    return annotate_record(record)


def _format_arg(arg: str, task: AgentTask, repo: Path) -> str:
    return arg.format(prompt=task.prompt, repo=str(repo), task=task.name)


def _legacy_run_for_task(task: AgentTask) -> AgentRun:
    if not task.command:
        raise ValueError(f"task {task.name} has no command and suite has no runs")
    return AgentRun(name="command", agent="command", command=task.command, start_backend=False)


def _prepare_backend(run: AgentRun) -> Optional[Dict]:
    if not run.start_backend or not run.backend:
        return None
    if run.backend == "rapid-mlx":
        backend = RapidMLXBackend()
        result = backend.start(model=run.model, timeout_s=run.timeout_s or 300.0)
        return {
            "backend": run.backend,
            "ok": result.ok,
            "model": result.model,
            "base_url": result.base_url,
            "load_s": result.load_s,
            "message": result.message,
        }
    if run.backend == "lmstudio":
        backend = LMStudioBackend()
        result = backend.start(model=run.model, context=run.context_length, timeout_s=run.timeout_s or 300.0)
        return {
            "backend": run.backend,
            "ok": result.ok,
            "model": result.model,
            "base_url": result.base_url,
            "load_s": result.load_s,
            "message": result.message,
        }
    if run.backend == "litellm":
        backend = LiteLLMBackend()
        result = backend.start(model=run.model, timeout_s=run.timeout_s or 60.0)
        return {
            "backend": run.backend,
            "ok": result.ok,
            "model": result.model,
            "base_url": result.base_url,
            "load_s": result.load_s,
            "message": result.message,
        }
    raise ValueError(f"unknown backend for agent run {run.name}: {run.backend}")


def _stop_backend(run: AgentRun) -> Dict:
    if run.backend == "rapid-mlx":
        return {"backend": run.backend, "message": RapidMLXBackend().stop()}
    if run.backend == "lmstudio":
        return {"backend": run.backend, "message": LMStudioBackend().stop()}
    if run.backend == "litellm":
        return {"backend": run.backend, "message": LiteLLMBackend().stop()}
    return {"backend": run.backend, "message": "no backend"}


def _agent_runtime(run: AgentRun) -> Dict:
    if run.agent == "claude_code":
        model = run.model or os.environ.get("LLM_DEFAULT_MODEL", "qwen3-coder-30b")
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or RapidMLXBackend().base_url
        return {"agent": run.agent, "backend": run.backend, "model": model, "base_url": base_url}
    if run.agent == "codex_cli":
        if run.backend == "litellm":
            base_url = LiteLLMBackend().base_url
        elif run.backend == "lmstudio":
            base_url = LMStudioBackend().base_url
        else:
            base_url = None
        return {"agent": run.agent, "backend": run.backend, "model": run.model, "profile": run.profile, "base_url": base_url}
    return {"agent": run.agent, "backend": run.backend, "model": run.model}


def _agent_command(run: AgentRun, task: AgentTask, repo: Path, env: Dict[str, str]) -> Tuple[List[str], Dict[str, str]]:
    if run.agent == "command":
        command = run.command or task.command
        if not command:
            raise ValueError(f"command agent run {run.name} has no command")
        return ([_format_arg(arg, task, repo) for arg in command], env)

    if run.agent == "claude_code":
        model = run.model or os.environ.get("LLM_DEFAULT_MODEL", "qwen3-coder-30b")
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or RapidMLXBackend().base_url
        env = env.copy()
        env.update(
            {
                "ANTHROPIC_BASE_URL": base_url,
                "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN", "not-needed"),
                "ANTHROPIC_MODEL": model,
                "API_TIMEOUT_MS": os.environ.get("API_TIMEOUT_MS", "1800000"),
            }
        )
        if run.command:
            return ([_format_arg(arg, task, repo) for arg in run.command], env)
        args = [_format_arg(arg, task, repo) for arg in run.args]
        command = ["claude", "-p", task.prompt] + args
        return (command, env)

    if run.agent == "codex_cli":
        env = env.copy()
        if run.backend == "litellm":
            api_key = os.environ.get("LITELLM_API_KEY", os.environ.get("OPENAI_API_KEY", "not-needed"))
            env["OPENAI_API_KEY"] = api_key
            env["LITELLM_API_KEY"] = api_key
        else:
            env["LMSTUDIO_API_KEY"] = os.environ.get("LMSTUDIO_API_KEY", "not-needed")
        if run.command:
            return ([_format_arg(arg, task, repo) for arg in run.command], env)
        args = [_format_arg(arg, task, repo) for arg in run.args]
        command = ["codex", "-p", run.profile, "exec", task.prompt] + args
        return (command, env)

    raise ValueError(f"unknown agent: {run.agent}")


def _safe_name(name: str) -> str:
    chars = []
    for ch in name:
        if ch.isalnum() or ch in ("-", "_", "."):
            chars.append(ch)
        else:
            chars.append("-")
    return "".join(chars).strip("-") or "task"


def _git_status(repo: Path) -> str:
    if not (repo / ".git").exists():
        return ""
    result = run_command(["git", "status", "--short"], timeout=30.0, cwd=repo)
    return result.stdout if result.ok else result.stderr


def _git_diff_stat(repo: Path) -> str:
    if not (repo / ".git").exists():
        return ""
    result = run_command(["git", "diff", "--stat"], timeout=30.0, cwd=repo)
    return result.stdout if result.ok else result.stderr


def _snapshot_files(repo: Path) -> Dict[str, str]:
    snapshot: Dict[str, str] = {}
    for path in repo.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(repo)
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel.parts):
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        snapshot[str(rel)] = digest
    return snapshot


def _init_git_baseline(repo: Path) -> None:
    if not command_exists("git"):
        return
    init = run_command(["git", "init"], timeout=30.0, cwd=repo)
    if not init.ok:
        return
    run_command(["git", "add", "."], timeout=60.0, cwd=repo)
    run_command(
        [
            "git",
            "-c",
            "user.email=local-coding-agent-runner@example.invalid",
            "-c",
            "user.name=Local Coding Agent Runner",
            "commit",
            "-m",
            "baseline",
        ],
        timeout=60.0,
        cwd=repo,
    )


def _changed_files(before: Dict[str, str], after: Dict[str, str]) -> List[str]:
    changed = []
    for path in sorted(set(before) | set(after)):
        if before.get(path) != after.get(path):
            changed.append(path)
    return changed


def _backend_log_cursor(run: AgentRun) -> Optional[Tuple[Path, int]]:
    if run.backend != "rapid-mlx":
        return None
    path = RapidMLXBackend().log_file
    try:
        return path, path.stat().st_size if path.exists() else 0
    except OSError:
        return None


def _backend_log_metrics(run: AgentRun, cursor: Optional[Tuple[Path, int]]) -> Optional[Dict]:
    if run.backend != "rapid-mlx" or cursor is None:
        return None
    path, offset = cursor
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            handle.seek(offset)
            text = handle.read()
    except OSError:
        return None
    if not text:
        return None
    return _parse_rapid_mlx_log(text)


def _parse_rapid_mlx_log(text: str) -> Dict:
    requests = []
    first_tokens = []
    cache_fetches = []
    request_shapes = []
    for line in text.splitlines():
        request_shape = _parse_request_shape(line)
        if request_shape:
            request_shapes.append(request_shape)
        cache_fetch = _parse_cache_fetch(line)
        if cache_fetch:
            cache_fetches.append(cache_fetch)
        first_token = _parse_first_token(line)
        if first_token is not None:
            first_tokens.append(first_token)
        summary = _parse_anthropic_summary(line)
        if summary:
            requests.append(summary)

    metrics: Dict = {
        "source": "rapid-mlx-log",
        "request_count": len(requests),
        "request_shapes": request_shapes[:20],
        "requests": requests[:20],
        "cache_fetches": cache_fetches[:20],
        "first_token_after_s_values": first_tokens[:20],
        "raw_excerpt": _truncate(text, limit=20000),
    }
    if requests:
        total_s = sum(float(item["total_s"]) for item in requests)
        completion_tokens = sum(int(item["completion_tokens"]) for item in requests)
        metrics.update(
            {
                "first_request_total_s": requests[0]["total_s"],
                "first_request_prompt_tokens": requests[0]["prompt_tokens"],
                "max_prompt_tokens": max(int(item["prompt_tokens"]) for item in requests),
                "total_completion_tokens": completion_tokens,
                "aggregate_total_s": total_s,
                "aggregate_output_tokens_per_second": completion_tokens / total_s if total_s > 0 else None,
            }
        )
    if first_tokens:
        metrics["first_token_after_s"] = first_tokens[0]
        metrics["max_first_token_after_s"] = max(first_tokens)
    if cache_fetches:
        metrics["cache_fetch_count"] = len(cache_fetches)
        metrics["max_cached_tokens"] = max(int(item["cached_tokens"]) for item in cache_fetches)
        metrics["max_remaining_prefill_tokens"] = max(int(item["remaining_prefill_tokens"]) for item in cache_fetches)
    return metrics


def _parse_request_shape(line: str) -> Optional[Dict]:
    match = re.search(r"model='([^']+)'.*max_tokens=(\d+).*msgs=(\d+).*total_chars=(\d+).*tools=(\d+)", line)
    if not match:
        return None
    return {
        "model": match.group(1),
        "max_tokens": int(match.group(2)),
        "messages": int(match.group(3)),
        "total_chars": int(match.group(4)),
        "tools": int(match.group(5)),
    }


def _parse_cache_fetch(line: str) -> Optional[Dict]:
    match = re.search(r"\[cache_fetch\].*request=([^\s]+)\s+(HIT|MISS).*prompt_tokens=(\d+).*cached=(\d+).*remaining=(\d+).*time=([0-9.]+)s", line)
    if not match:
        return None
    return {
        "request_id": match.group(1),
        "hit": match.group(2) == "HIT",
        "prompt_tokens": int(match.group(3)),
        "cached_tokens": int(match.group(4)),
        "remaining_prefill_tokens": int(match.group(5)),
        "lookup_s": float(match.group(6)),
    }


def _parse_first_token(line: str) -> Optional[float]:
    match = re.search(r"first token after ([0-9.]+)s", line)
    if not match:
        return None
    return float(match.group(1))


def _parse_anthropic_summary(line: str) -> Optional[Dict]:
    match = re.search(
        r"Anthropic messages \(stream\): prompt=(\d+) \+ completion=(\d+) tokens in ([0-9.]+)s \(([0-9.]+) tok/s\)",
        line,
    )
    if not match:
        return None
    return {
        "prompt_tokens": int(match.group(1)),
        "completion_tokens": int(match.group(2)),
        "total_s": float(match.group(3)),
        "output_tokens_per_second": float(match.group(4)),
    }


def _truncate(text: str, limit: int = 20000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 100] + "\n...[truncated]...\n" + text[-100:]
