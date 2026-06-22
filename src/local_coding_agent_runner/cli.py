"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from .agent_tasks import run_task_suite
from .backends import LiteLLMBackend, LMStudioBackend, RapidMLXBackend, rapid_log_candidates
from .benchmark import run_suite
from .config import load_agent_task_suite, load_benchmark_suite
from .inventory import collect_inventory, rapid_models_text
from .proc import command_exists, tail_file
from .swebench import run_swebench_evaluation, validate_predictions
from .system_info import snapshot
from .visualize import write_html_report


TOP_LEVEL_COMMANDS = {
    "up",
    "down",
    "stop",
    "down-all",
    "stop-all",
    "status",
    "ps",
    "logs",
    "log",
    "switch",
    "claude",
    "codex",
    "models",
    "inventory",
    "doctor",
    "bench",
    "help",
}


def main(argv: Optional[List[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or raw_args[0] in {"help", "--help", "-h"}:
        print(_legacy_help_text())
        return 0
    if raw_args[0] not in TOP_LEVEL_COMMANDS and not raw_args[0].startswith("-"):
        print(f"unknown subcommand: {raw_args[0]}", file=sys.stderr)
        print(_legacy_help_text())
        return 2
    parser = build_parser()
    args, unknown = parser.parse_known_args(raw_args)
    if unknown:
        if getattr(args, "command", None) in {"claude", "codex", "models"}:
            args.args.extend(unknown)
        else:
            parser.error("unrecognized arguments: " + " ".join(unknown))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-agent",
        description="Run Claude Code and Codex against local open-weight models on Apple Silicon.",
    )
    sub = parser.add_subparsers(dest="command")
    parser.set_defaults(func=cmd_help)

    up = sub.add_parser("up", help="start Rapid-MLX")
    up.add_argument("model", nargs="?", help="Rapid-MLX model alias")
    up.add_argument("--timeout", type=float, default=300.0)
    up.set_defaults(func=cmd_up)

    down = sub.add_parser("down", aliases=["stop"], help="stop managed Rapid-MLX")
    down.add_argument("--all", action="store_true", help="also stop LM Studio; same as down-all")
    down.set_defaults(func=cmd_down)

    down_all = sub.add_parser("down-all", aliases=["stop-all"], help="stop Rapid-MLX and LM Studio")
    down_all.set_defaults(func=cmd_down_all)

    status = sub.add_parser("status", aliases=["ps"], help="show backend status")
    status.add_argument("--json", action="store_true")
    status.add_argument("--all", action="store_true", help="include LiteLLM and LM Studio status")
    status.set_defaults(func=cmd_status)

    logs = sub.add_parser("logs", aliases=["log"], help="show Rapid-MLX logs")
    logs.add_argument("-n", "--lines", type=int, default=80)
    logs.add_argument("-f", "--follow", action="store_true", default=True)
    logs.add_argument("--no-follow", dest="follow", action="store_false")
    logs.set_defaults(func=cmd_logs)

    switch = sub.add_parser("switch", help="restart Rapid-MLX with a new model")
    switch.add_argument("model")
    switch.add_argument("--timeout", type=float, default=300.0)
    switch.set_defaults(func=cmd_switch)

    claude = sub.add_parser("claude", help="launch Claude Code against Rapid-MLX", add_help=False)
    claude.add_argument("args", nargs=argparse.REMAINDER)
    claude.set_defaults(func=cmd_claude)

    codex = sub.add_parser("codex", help="launch Codex CLI against a local backend", add_help=False)
    codex.add_argument("--backend", choices=["litellm", "lmstudio"], default=os.environ.get("LLM_CODEX_BACKEND", "litellm"))
    codex.add_argument("--profile", default=None, help="Codex CLI profile name; defaults to the backend name")
    codex.add_argument("args", nargs=argparse.REMAINDER)
    codex.set_defaults(func=cmd_codex)

    models = sub.add_parser("models", help="list Rapid-MLX models", add_help=False)
    models.add_argument("args", nargs=argparse.REMAINDER)
    models.set_defaults(func=cmd_models)

    inventory = sub.add_parser("inventory", help="list model files from local caches")
    inventory.add_argument("--json", action="store_true")
    inventory.set_defaults(func=cmd_inventory)

    doctor = sub.add_parser("doctor", help="print environment and integration status")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=cmd_doctor)

    bench = sub.add_parser("bench", help="secondary experiment commands")
    bench_sub = bench.add_subparsers(dest="bench_command")
    bench.set_defaults(func=cmd_bench_help)

    bench_run = bench_sub.add_parser("run", help="run an API compatibility experiment")
    bench_run.add_argument("--config", required=True, type=Path)
    bench_run.add_argument("--out-dir", default=Path("results"), type=Path)
    bench_run.set_defaults(func=cmd_bench_run)

    bench_tasks = bench_sub.add_parser("tasks", help="run coding-agent task suite")
    bench_tasks.add_argument("--config", required=True, type=Path)
    bench_tasks.add_argument("--out-dir", default=Path("results"), type=Path)
    bench_tasks.set_defaults(func=cmd_bench_tasks)

    bench_swe = bench_sub.add_parser("swebench", help="run official SWE-bench evaluator against predictions JSONL")
    bench_swe.add_argument("--predictions", required=True, type=Path)
    bench_swe.add_argument("--dataset-name", default="princeton-nlp/SWE-bench_Lite")
    bench_swe.add_argument("--run-id", default="local-coding-agent-runner")
    bench_swe.add_argument("--max-workers", type=int, default=1)
    bench_swe.add_argument("--instance-ids", nargs="*", default=None)
    bench_swe.add_argument("--namespace", default=None, help="pass '' on macOS arm64 to build images locally")
    bench_swe.add_argument("--cache-level", default=None)
    bench_swe.add_argument("--clean", choices=["true", "false"], default=None)
    bench_swe.add_argument("--modal", action="store_true")
    bench_swe.add_argument("--timeout", type=float, default=None)
    bench_swe.add_argument("--out-dir", default=Path("results"), type=Path)
    bench_swe.add_argument("--validate-only", action="store_true")
    bench_swe.set_defaults(func=cmd_bench_swebench)

    bench_smoke = bench_sub.add_parser("smoke", help="run a one-prompt API smoke experiment from a suite config")
    bench_smoke.add_argument("--config", required=True, type=Path)
    bench_smoke.add_argument("--out-dir", default=Path("results"), type=Path)
    bench_smoke.set_defaults(func=cmd_bench_smoke)

    bench_viz = bench_sub.add_parser("visualize", help="render experiment JSONL files as a self-contained HTML report")
    bench_viz.add_argument("inputs", nargs="+", type=Path, help="experiment JSONL result file(s)")
    bench_viz.add_argument("--out", default=Path("results/benchmark-report.html"), type=Path)
    bench_viz.add_argument("--title", default="Local coding-agent experiment report")
    bench_viz.set_defaults(func=cmd_bench_visualize)

    help_parser = sub.add_parser("help", help="show help")
    help_parser.set_defaults(func=cmd_help)
    return parser


def cmd_help(args: argparse.Namespace) -> int:
    print(_legacy_help_text())
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    backend = RapidMLXBackend()
    status = backend.status()
    model = args.model or backend.default_model
    if status.running and status.healthy:
        pid = f"pid {status.pid}, " if status.pid is not None else ""
        print(f"already running ({pid}model {status.model or model})")
        print("use 'local-agent switch <alias>' to change model, or 'local-agent down' first")
        return 0
    print(f"-> starting rapid-mlx ({model}) on {backend.host}:{backend.port}")
    print("-> waiting for readiness", flush=True)
    result = backend.start(model=args.model, timeout_s=args.timeout)
    if result.ok:
        refreshed = backend.status()
        pid = f" (pid {refreshed.pid})" if refreshed.pid is not None else ""
        print(f"-> ready{pid}")
        print(f"  model:    {result.model}")
        print(f"  endpoint: {result.base_url}")
        if result.load_s is not None:
            print(f"  load_s:   {result.load_s:.3f}")
    else:
        print(f"x server did not become ready: {result.message}")
        print(f"  tail -f {backend.log_file}  for details")
    return 0 if result.ok else 1


def cmd_down(args: argparse.Namespace) -> int:
    if getattr(args, "all", False):
        return _cmd_down_all()
    return _cmd_down_rapid()


def _cmd_down_rapid() -> int:
    backend = RapidMLXBackend()
    status = backend.status()
    outcome = backend.stop()
    if outcome == "not running":
        print("not running")
    elif outcome == "stopped":
        suffix = f" (pid {status.pid})" if status.pid is not None else ""
        print(f"-> stopped{suffix}")
    elif outcome == "force-stopped":
        suffix = f" (pid {status.pid})" if status.pid is not None else ""
        print(f"-> force-stopped{suffix}")
    else:
        print(f"rapid-mlx: {outcome}")
    return 0


def cmd_down_all(args: argparse.Namespace) -> int:
    return _cmd_down_all()


def _cmd_down_all() -> int:
    _cmd_down_rapid()
    try:
        lm_outcome = LMStudioBackend().stop()
    except Exception as exc:
        lm_outcome = f"{exc}; skipping"
    if lm_outcome == "stopped":
        print("-> stopped lmstudio")
    else:
        print(f"lmstudio: {lm_outcome}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    rapid_backend = RapidMLXBackend()
    rapid = rapid_backend.status()
    lmstudio = LMStudioBackend().status() if args.all or args.json else None
    litellm = LiteLLMBackend().status() if args.all or args.json else None
    if args.json:
        lmstudio_data = lmstudio.__dict__ if lmstudio else None
        litellm_data = litellm.__dict__ if litellm else None
        print(json.dumps({"rapid_mlx": rapid.__dict__, "litellm": litellm_data, "lmstudio": lmstudio_data}, indent=2, sort_keys=True))
    else:
        _print_rapid_status(rapid_backend, rapid)
        if args.all and litellm:
            _print_status(litellm)
        if args.all and lmstudio:
            _print_status(lmstudio)
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    for path in rapid_log_candidates():
        if path.exists():
            if args.follow:
                return subprocess.call(["tail", "-F", str(path)])
            text = tail_file(path, lines=args.lines)
            print(text, end="" if text.endswith("\n") else "\n")
            return 0
    print("no Rapid-MLX log found", file=sys.stderr)
    return 1


def cmd_switch(args: argparse.Namespace) -> int:
    backend = RapidMLXBackend()
    if backend.status().running:
        print("-> stopping current...")
        cmd_down(args)
    return cmd_up(args)


def cmd_claude(args: argparse.Namespace) -> int:
    if _wants_passthrough_help(args.args):
        if not command_exists("claude"):
            raise RuntimeError("claude CLI is not installed or not in PATH")
        return subprocess.call(["claude"] + list(args.args))
    backend = RapidMLXBackend()
    status = backend.status()
    if not status.healthy:
        print("rapid-mlx is not running - starting it first...")
        started = backend.start()
        if not started.ok:
            raise RuntimeError(f"failed to start rapid-mlx: {started.message}")
        status = backend.status()
        print(f"-> ready (model={status.model or started.model})")
        print(f"  endpoint: {backend.base_url}")
    print(f"-> launching claude against {backend.base_url} (model={status.model or backend.default_model})")
    return backend.launch_claude(args.args)


def cmd_codex(args: argparse.Namespace) -> int:
    if not command_exists("codex"):
        raise RuntimeError("codex CLI is not installed. Run: npm install -g @openai/codex@latest")
    if _wants_passthrough_help(args.args):
        return subprocess.call(["codex"] + list(args.args))
    if args.backend == "litellm":
        return _cmd_codex_litellm(args)
    if args.backend == "lmstudio":
        return _cmd_codex_lmstudio(args)
    raise RuntimeError(f"unsupported Codex backend: {args.backend}")


def _cmd_codex_lmstudio(args: argparse.Namespace) -> int:
    backend = LMStudioBackend()
    status = backend.status()
    if not status.running:
        print(f"-> starting LMStudio server on :{backend.port}")
    elif not status.healthy:
        print("-> LMStudio server is running; waiting for API readiness")
    model_loaded = False
    try:
        model_loaded = backend.model_loaded(backend.default_model)
    except Exception:
        model_loaded = False
    if model_loaded:
        print(f"-> LMStudio model already loaded: {backend.default_model}")
    else:
        print(f"-> loading LMStudio model {backend.default_model} (context={backend.default_context})")
    started = backend.start()
    if not started.ok:
        raise RuntimeError(f"failed to prepare LM Studio: {started.message}")
    profile = args.profile or "lmstudio"
    print(f"-> launching codex with profile '{profile}' (endpoint={backend.base_url})")
    env = os.environ.copy()
    env["LMSTUDIO_API_KEY"] = os.environ.get("LMSTUDIO_API_KEY", "not-needed")
    return subprocess.call(["codex", "-p", profile] + list(args.args), env=env)


def _cmd_codex_litellm(args: argparse.Namespace) -> int:
    backend = LiteLLMBackend()
    status = backend.status()
    if status.healthy:
        print(f"-> LiteLLM endpoint ready: {backend.base_url}")
    else:
        if not os.environ.get("LITELLM_BASE_URL") and not command_exists("litellm"):
            raise RuntimeError(_litellm_not_ready_message(backend, "the litellm CLI is not installed"))
        print(f"-> waiting for LiteLLM endpoint at {backend.base_url}")
    ready_timeout = float(os.environ.get("LITELLM_READY_TIMEOUT", "5"))
    started = backend.start(timeout_s=ready_timeout)
    if not started.ok:
        raise RuntimeError(_litellm_not_ready_message(backend, started.message))
    profile = args.profile or "litellm"
    print(f"-> launching codex with profile '{profile}' (endpoint={backend.base_url})")
    env = os.environ.copy()
    api_key = os.environ.get("LITELLM_API_KEY", os.environ.get("OPENAI_API_KEY", "not-needed"))
    env["OPENAI_API_KEY"] = api_key
    env["LITELLM_API_KEY"] = api_key
    return subprocess.call(["codex", "-p", profile] + list(args.args), env=env)


def _litellm_not_ready_message(backend: LiteLLMBackend, reason: str) -> str:
    rapid = RapidMLXBackend()
    return (
        f"LiteLLM endpoint is not ready at {backend.base_url}: {reason}. "
        "LiteLLM is an external proxy in this runner; it is not started by "
        "`local-agent codex`. Install it with `uv tool install 'litellm[proxy]'`, "
        f"start Rapid-MLX with `local-agent up {rapid.default_model}`, then start "
        "a LiteLLM proxy such as "
        f"`litellm --model openai/{backend.default_model} --api_base {rapid.api_base_url} --api_key not-needed`. "
        "Use `local-agent codex --backend lmstudio` only when you intentionally want the managed LM Studio fallback."
    )


def cmd_models(args: argparse.Namespace) -> int:
    print(rapid_models_text(args.args), end="")
    return 0


def cmd_inventory(args: argparse.Namespace) -> int:
    items = collect_inventory()
    if args.json:
        print(json.dumps([item.__dict__ for item in items], indent=2, sort_keys=True))
        return 0
    print("Source       Size GiB   Name")
    print("-----------  ---------  ----")
    for item in items:
        size = "" if item.size_bytes is None else f"{item.size_bytes / (1024 ** 3):.1f}"
        suffix = f" -> {item.target}" if item.target else ""
        print(f"{item.source:<11}  {size:>9}  {item.name}{suffix}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    data = snapshot()
    data["rapid_mlx_status"] = RapidMLXBackend().status().__dict__
    data["litellm_status_detail"] = LiteLLMBackend().status().__dict__
    data["lmstudio_status_detail"] = LMStudioBackend().status().__dict__
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        for key, value in data.items():
            print(f"{key}: {value}")
    return 0


def cmd_bench_help(args: argparse.Namespace) -> int:
    print("usage: local-agent bench {run,tasks,swebench,smoke,visualize} ...")
    return 2


def cmd_bench_run(args: argparse.Namespace) -> int:
    suite = load_benchmark_suite(args.config)
    records = run_suite(suite, args.out_dir)
    measurements = [record for record in records if record.get("type") == "measurement"]
    ok = sum(1 for record in measurements if record.get("ok"))
    print(f"API experiment complete: {ok}/{len(measurements)} measurements ok")
    print(f"results dir: {args.out_dir}")
    return 0 if measurements and ok == len(measurements) else 1


def cmd_bench_tasks(args: argparse.Namespace) -> int:
    suite = load_agent_task_suite(args.config)
    path = run_task_suite(suite, args.out_dir)
    print(f"task results: {path}")
    records = _read_jsonl_records(path)
    tasks = [record for record in records if record.get("type") == "agent_task"]
    ok = sum(1 for record in tasks if record.get("ok"))
    print(f"task complete: {ok}/{len(tasks)} tasks ok")
    return 0 if tasks and ok == len(tasks) else 1


def cmd_bench_swebench(args: argparse.Namespace) -> int:
    errors = validate_predictions(args.predictions)
    if errors:
        for error in errors:
            print(f"prediction error: {error}", file=sys.stderr)
        return 2
    if args.validate_only:
        print(f"predictions valid: {args.predictions}")
        return 0
    clean = None if args.clean is None else args.clean == "true"
    path = run_swebench_evaluation(
        predictions_path=args.predictions,
        out_dir=args.out_dir,
        dataset_name=args.dataset_name,
        run_id=args.run_id,
        max_workers=args.max_workers,
        instance_ids=args.instance_ids,
        namespace=args.namespace,
        cache_level=args.cache_level,
        clean=clean,
        modal=args.modal,
        timeout_s=args.timeout,
    )
    print(f"swebench wrapper result: {path}")
    records = _read_jsonl_records(path)
    evaluations = [record for record in records if record.get("type") == "swebench_evaluation"]
    ok = sum(1 for record in evaluations if record.get("ok"))
    print(f"swebench complete: {ok}/{len(evaluations)} evaluator runs ok")
    return 0 if evaluations and ok == len(evaluations) else 1


def cmd_bench_smoke(args: argparse.Namespace) -> int:
    suite = load_benchmark_suite(args.config)
    for run in suite.runs:
        run.repetitions = 1
        run.prompts = run.prompts[:1]
    records = run_suite(suite, args.out_dir)
    measurements = [record for record in records if record.get("type") == "measurement"]
    ok = sum(1 for record in measurements if record.get("ok"))
    print(f"smoke complete: {ok}/{len(measurements)} measurements ok")
    return 0 if measurements and ok == len(measurements) else 1


def cmd_bench_visualize(args: argparse.Namespace) -> int:
    path = write_html_report(args.inputs, args.out, title=args.title)
    print(f"experiment report: {path}")
    return 0


def _legacy_help_text() -> str:
    rapid = RapidMLXBackend()
    lmstudio = LMStudioBackend()
    litellm = LiteLLMBackend()
    return f"""local-agent — run Claude Code and Codex against local open-weight models

Usage:
  local-agent up [alias]         start the rapid-mlx server (default: {rapid.default_model})
  local-agent down [--all]       stop rapid-mlx; with --all also stop LMStudio
  local-agent down-all           stop rapid-mlx AND LMStudio (frees all model RAM)
  local-agent status             show pid, uptime, model, endpoint
  local-agent logs               tail the server log (Ctrl-C to exit)
  local-agent switch <alias>     stop current and start with new model
  local-agent claude [args...]   launch Claude Code against the local server,
                                 starting it first if needed
  local-agent codex [--backend litellm|lmstudio] [args...]
                                 launch Codex CLI through a local backend.
                                 Default: LiteLLM external proxy. LM Studio is
                                 an explicit managed fallback.
  local-agent models             list available model aliases
  local-agent help               this message

Experiment commands (secondary):
  local-agent bench run          run API compatibility and latency experiments
  local-agent bench smoke        run the first prompt from an experiment suite
  local-agent bench tasks        run repo-level coding-agent tasks
  local-agent bench swebench     invoke official SWE-bench scoring for predictions
  local-agent bench visualize    render JSONL results as an HTML report

Other utilities:
  local-agent status --all       include LiteLLM and LMStudio status
  local-agent logs --no-follow   print recent Rapid-MLX logs and exit
  local-agent inventory          list local model files across known caches
  local-agent doctor             print environment and integration diagnostics

Environment overrides:
  RAPID_MLX_BIN         rapid-mlx executable path (default: search PATH)
  LLM_PORT              rapid-mlx listening port (default: {rapid.port})
  LLM_DEFAULT_MODEL     rapid-mlx default model alias (default: {rapid.default_model})
  RAPID_MLX_LOG         rapid-mlx log path
  LLM_CODEX_BACKEND     codex backend: litellm or lmstudio (default: litellm)
  LITELLM_BASE_URL      LiteLLM proxy endpoint (default: {litellm.base_url})
  LITELLM_READY_TIMEOUT seconds to wait for LiteLLM readiness (default: 5)
  LLM_CODEX_MODEL       Codex backend model id
                        (default: {lmstudio.default_model})
  LLM_CODEX_CONTEXT     LMStudio context length for 'local-agent codex' (default: {lmstudio.default_context})
  LOCAL_CODING_AGENT_RUNNER_STATE_DIR
                        managed process state directory
  LOCAL_CODING_AGENT_RUNNER_LOG_DIR
                        managed log directory

Short alias:
  alias lca=local-agent    personal convenience alias
  alias llm=local-agent    only if you do not use another llm command"""


def _wants_passthrough_help(args: List[str]) -> bool:
    return any(arg in {"--help", "-h"} for arg in args)


def _read_jsonl_records(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _print_rapid_status(backend: RapidMLXBackend, status: object) -> None:
    if not status.running:  # type: ignore[attr-defined]
        print("rapid-mlx: not running")
        return
    if not status.healthy:  # type: ignore[attr-defined]
        print(f"rapid-mlx: process alive (pid {status.pid}) but not responding to /health")  # type: ignore[attr-defined]
        if status.log_file:  # type: ignore[attr-defined]
            print(f"  tail -f {status.log_file}  for details")  # type: ignore[attr-defined]
        return
    state = backend.state.get_server(backend.name)
    uptime = _format_uptime(time.time() - state.started_at) if state else ""
    print("rapid-mlx: running")
    if status.pid is not None:  # type: ignore[attr-defined]
        print(f"  pid:      {status.pid}")  # type: ignore[attr-defined]
    if uptime:
        print(f"  uptime:   {uptime}")
    if status.model:  # type: ignore[attr-defined]
        print(f"  model:    {status.model}")  # type: ignore[attr-defined]
    print(f"  endpoint: {status.base_url}")  # type: ignore[attr-defined]
    if status.log_file:  # type: ignore[attr-defined]
        print(f"  log:      {status.log_file}")  # type: ignore[attr-defined]


def _format_uptime(seconds: float) -> str:
    seconds_i = max(0, int(seconds))
    days, rem = divmod(seconds_i, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d{hours:02d}h{minutes:02d}m"
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def _print_status(status: object) -> None:
    print(f"{status.backend}: {status.message}")  # type: ignore[attr-defined]
    print(f"  endpoint: {status.base_url}")  # type: ignore[attr-defined]
    if status.pid is not None:  # type: ignore[attr-defined]
        print(f"  pid: {status.pid}")  # type: ignore[attr-defined]
    if status.model:  # type: ignore[attr-defined]
        print(f"  model: {status.model}")  # type: ignore[attr-defined]
    if status.log_file:  # type: ignore[attr-defined]
        print(f"  log: {status.log_file}")  # type: ignore[attr-defined]


if __name__ == "__main__":
    raise SystemExit(main())
