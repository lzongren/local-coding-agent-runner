"""Wrapper for the official SWE-bench evaluation harness."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from .proc import command_exists, run_command
from .results import write_jsonl


def run_swebench_evaluation(
    predictions_path: Path,
    out_dir: Path,
    dataset_name: str = "princeton-nlp/SWE-bench_Lite",
    run_id: str = "local-coding-agent-runner",
    max_workers: int = 1,
    instance_ids: Optional[List[str]] = None,
    namespace: Optional[str] = None,
    cache_level: Optional[str] = None,
    clean: Optional[bool] = None,
    modal: bool = False,
    timeout_s: Optional[float] = None,
) -> Path:
    """Run the official evaluator against an existing predictions JSONL file.

    This deliberately starts at the SWE-bench prediction boundary. Producing
    patches is model/agent-specific; official scoring starts once predictions
    are available in SWE-bench JSONL format.
    """
    if not predictions_path.exists():
        raise FileNotFoundError(f"predictions file not found: {predictions_path}")
    if not command_exists("python3"):
        raise RuntimeError("python3 is required")

    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "python3",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
    ]
    if instance_ids:
        command.extend(["--instance_ids"] + instance_ids)
    if namespace is not None:
        command.extend(["--namespace", namespace])
    if cache_level:
        command.extend(["--cache_level", cache_level])
    if clean is not None:
        command.extend(["--clean", str(clean)])
    if modal:
        command.extend(["--modal", "true"])

    started = time.perf_counter()
    result = run_command(command, timeout=timeout_s)
    record: Dict = {
        "type": "swebench_evaluation",
        "predictions_path": str(predictions_path),
        "dataset_name": dataset_name,
        "run_id": run_id,
        "max_workers": max_workers,
        "instance_ids": instance_ids or [],
        "command": command,
        "returncode": result.returncode,
        "ok": result.ok,
        "duration_s": time.perf_counter() - started,
        "stdout": _truncate(result.stdout),
        "stderr": _truncate(result.stderr),
        "created_at": time.time(),
    }
    output = out_dir / f"swebench-{run_id}.jsonl"
    write_jsonl([record], output)
    return output


def validate_predictions(path: Path) -> List[str]:
    """Return validation errors for SWE-bench prediction JSONL format."""
    errors: List[str] = []
    if not path.exists():
        return [f"file does not exist: {path}"]
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc}")
                continue
            for key in ("instance_id", "model_name_or_path", "model_patch"):
                if key not in row:
                    errors.append(f"line {line_number}: missing {key}")
                elif not isinstance(row[key], str):
                    errors.append(f"line {line_number}: {key} must be a string")
    return errors


def _truncate(text: str, limit: int = 40000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 100] + "\n...[truncated]...\n" + text[-100:]
