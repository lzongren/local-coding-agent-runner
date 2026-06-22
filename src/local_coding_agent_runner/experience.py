"""Evidence-axis usability assessment for experiment records."""

from __future__ import annotations

import re

from typing import Dict, List, Optional


RUBRIC_VERSION = "local-coding-agent-runner/developer-usability-v3"


def annotate_record(record: Dict) -> Dict:
    """Attach reproducible usability evidence when applicable."""

    record_type = record.get("type")
    if record_type == "measurement":
        record["inference_efficiency"] = inference_efficiency(record)
    elif record_type == "agent_task":
        record["task_efficacy"] = task_efficacy(record)
        record["agent_system_reliability"] = agent_system_reliability(record)
    else:
        return record

    existing = record.get("developer_experience")
    if isinstance(existing, dict) and existing.get("rubric") == RUBRIC_VERSION:
        return record
    record["developer_experience"] = assess_record(record)
    return record


def assess_record(record: Dict) -> Dict:
    if record.get("type") == "agent_task":
        axes = {
            "efficacy": task_efficacy(record),
            "responsiveness": agent_responsiveness(record),
            "reliability": agent_system_reliability(record),
            "footprint": footprint(record),
        }
        verdict = agent_verdict(axes)
        scope = "end_to_end_agent_task"
        claim = "developer-laptop usability classification"
    elif record.get("type") == "measurement":
        axes = {
            "inference_efficiency": inference_efficiency(record),
            "responsiveness": measurement_responsiveness(record),
            "reliability": measurement_reliability(record),
            "footprint": footprint(record),
        }
        verdict = "supporting signal"
        scope = "api_backend_probe"
        claim = "inference-efficiency evidence only"
    else:
        axes = {}
        verdict = "not scored"
        scope = "unscored"
        claim = "none"

    return {
        "rubric": RUBRIC_VERSION,
        "scope": scope,
        "claim": claim,
        "verdict": verdict,
        "evidence_axes": axes,
        "reasons": _top_reasons(axes, verdict),
    }


def score_record(record: Dict) -> Dict:
    """Compatibility alias for older callers; returns the v3 assessment."""

    return assess_record(record)


def task_efficacy(record: Dict) -> Dict:
    tests = record.get("tests") if isinstance(record.get("tests"), list) else []
    test_total = len(tests)
    test_ok = sum(1 for test in tests if isinstance(test, dict) and test.get("returncode") == 0)
    tests_passed = test_total > 0 and test_ok == test_total
    changed_files = record.get("changed_files") if isinstance(record.get("changed_files"), list) else []
    agent_attempted = record.get("agent_returncode") is not None or bool(record.get("agent_command"))
    resolved = bool(record.get("ok") and tests_passed)

    reasons: List[str] = []
    if resolved:
        status = "resolved"
        reasons.append("task completed and verification passed")
    elif test_total and not tests_passed:
        status = "failed"
        reasons.append(f"verification failed ({test_ok}/{test_total} tests passed)")
    elif not agent_attempted:
        status = "not attempted"
        reasons.append("agent command did not run")
    elif not changed_files:
        status = "unresolved"
        reasons.append("no patch or changed files were produced")
    else:
        status = "unverified"
        reasons.append("patch was produced without passing verification")

    if changed_files:
        reasons.append(f"{len(changed_files)} changed file(s)")
    if test_total == 0:
        reasons.append("no verification command was run")

    return {
        "status": status,
        "metrics": {
            "task_attempted": agent_attempted,
            "patch_produced": bool(changed_files),
            "patch_applied": bool(changed_files),
            "tests_executed": test_total,
            "tests_passed": test_ok,
            "grader_completed": test_total > 0,
            "resolved": resolved,
            "changed_files": len(changed_files),
            "lines_changed": _line_changes(record.get("git_diff_stat")),
        },
        "reasons": reasons,
    }


def agent_system_reliability(record: Dict) -> Dict:
    backend_metrics = record.get("backend_request_metrics")
    if not isinstance(backend_metrics, dict):
        backend_metrics = {}
    request_shapes = backend_metrics.get("request_shapes") if isinstance(backend_metrics.get("request_shapes"), list) else []
    raw_excerpt = str(backend_metrics.get("raw_excerpt") or "")
    stderr = str(record.get("agent_stderr") or record.get("error") or "")
    returncode = record.get("agent_returncode")
    backend_start = record.get("backend_start") if isinstance(record.get("backend_start"), dict) else {}

    backend_errors = _count_error_lines(raw_excerpt)
    agent_errors = 1 if stderr.strip() or (isinstance(returncode, int) and returncode != 0) else 0
    timeout = _looks_like_timeout(stderr, returncode)
    context_exhaustion = _looks_like_context_exhaustion(stderr + "\n" + raw_excerpt)
    tool_definitions = [shape.get("tools") for shape in request_shapes if isinstance(shape, dict) and isinstance(shape.get("tools"), int)]

    reasons: List[str] = []
    if isinstance(backend_start, dict) and backend_start and not backend_start.get("ok", False):
        status = "failed"
        reasons.append("backend did not start")
    elif isinstance(returncode, int) and returncode != 0:
        status = "failed"
        reasons.append(f"agent exited with code {returncode}")
    elif backend_errors or agent_errors or timeout or context_exhaustion:
        status = "warning"
        if backend_errors:
            reasons.append(f"{backend_errors} backend error line(s)")
        if agent_errors:
            reasons.append("agent stderr or error output was present")
        if timeout:
            reasons.append("timeout detected")
        if context_exhaustion:
            reasons.append("context exhaustion detected")
    elif backend_metrics:
        status = "clean"
        reasons.append("agent and backend completed without parsed reliability errors")
    else:
        status = "unknown"
        reasons.append("no backend request trace was available")

    if tool_definitions:
        reasons.append(f"up to {max(tool_definitions)} tool definitions were sent to the backend")

    return {
        "status": status,
        "metrics": {
            "request_count": backend_metrics.get("request_count"),
            "turn_count": backend_metrics.get("request_count"),
            "tool_definitions_sent_max": max(tool_definitions) if tool_definitions else None,
            "tool_calls_attempted": None,
            "successful_tool_calls": None,
            "malformed_tool_calls": None,
            "failed_tool_calls": None,
            "backend_errors": backend_errors,
            "agent_errors": agent_errors,
            "timeouts": 1 if timeout else 0,
            "context_exhaustion": context_exhaustion,
            "completion_without_harness_error": bool(record.get("ok")) and not agent_errors,
        },
        "reasons": reasons,
        "limitations": [
            "tool call outcome counts require raw agent tool-event traces; null means not observed, not zero",
        ],
    }


def inference_efficiency(record: Dict) -> Dict:
    ttft = _number(record.get("ttft_s"))
    total_s = _number(record.get("total_s"))
    tokens_per_second = _number(record.get("tokens_per_second"))
    event_count = _number(record.get("event_count"))
    load_s = _number(record.get("load_s"))

    reasons: List[str] = []
    if not record.get("ok"):
        status = "failed"
        reasons.append("API request failed")
        if record.get("error"):
            reasons.append(_short(record.get("error"), 140))
    elif ttft is not None and tokens_per_second is not None:
        if ttft <= 1.0 and tokens_per_second >= 30.0 and (total_s is None or total_s <= 15.0):
            status = "strong"
            reasons.append("backend probe has immediate first token and fast decode")
        elif ttft <= 5.0 and tokens_per_second >= 8.0 and (total_s is None or total_s <= 45.0):
            status = "acceptable"
            reasons.append("backend probe is usable as an inference path")
        else:
            status = "weak"
            reasons.append("backend probe is slow enough to require agent-level validation")
    else:
        status = "unknown"
        reasons.append("missing TTFT or throughput")

    if load_s is not None and load_s > 300.0:
        reasons.append("cold model load was over five minutes")
    if event_count is not None and event_count <= 0:
        reasons.append("stream produced no events")

    return {
        "status": status,
        "metrics": {
            "cold_model_load_s": load_s,
            "ttft_s": ttft,
            "total_s": total_s,
            "decode_tokens_per_second": tokens_per_second,
            "event_count": event_count,
            "input_chars": record.get("prompt_chars"),
            "max_output_tokens": record.get("max_tokens"),
        },
        "reasons": reasons,
    }


def measurement_responsiveness(record: Dict) -> Dict:
    ttft = _number(record.get("ttft_s"))
    total_s = _number(record.get("total_s"))
    reasons: List[str] = []
    if not record.get("ok"):
        status = "failed"
        reasons.append("request failed")
    elif ttft is None or total_s is None:
        status = "unknown"
        reasons.append("missing first-token or total duration")
    elif ttft <= 1.0 and total_s <= 15.0:
        status = "flow-friendly"
        reasons.append("short backend request returns quickly")
    elif ttft <= 5.0 and total_s <= 45.0:
        status = "acceptable"
        reasons.append("backend request latency is acceptable")
    else:
        status = "slow"
        reasons.append("backend request latency would interrupt frequent turns")
    return {"status": status, "metrics": {"ttft_s": ttft, "total_s": total_s}, "reasons": reasons}


def measurement_reliability(record: Dict) -> Dict:
    if not record.get("ok"):
        reasons = ["request did not complete successfully"]
        if record.get("status"):
            reasons.append(f"HTTP status {record.get('status')}")
        return {"status": "failed", "metrics": {"http_status": record.get("status")}, "reasons": reasons}
    event_count = _number(record.get("event_count"))
    status = "clean" if event_count is None or event_count > 0 else "warning"
    reasons = ["stream completed"] if status == "clean" else ["stream completed without parsed events"]
    return {"status": status, "metrics": {"http_status": record.get("status"), "event_count": event_count}, "reasons": reasons}


def agent_responsiveness(record: Dict) -> Dict:
    duration_s = _number(record.get("duration_s"))
    backend_metrics = record.get("backend_request_metrics")
    if not isinstance(backend_metrics, dict):
        backend_metrics = {}
    first_request_total = _number(backend_metrics.get("first_request_total_s"))
    first_token_after = _number(backend_metrics.get("first_token_after_s"))
    max_prompt_tokens = _number(backend_metrics.get("max_prompt_tokens"))

    reasons: List[str] = []
    if duration_s is None:
        status = "unknown"
        reasons.append("missing task duration")
    elif duration_s <= 60.0:
        status = "flow-friendly"
        reasons.append("task finished inside a tight coding loop")
    elif duration_s <= 180.0:
        status = "acceptable"
        reasons.append("task duration is plausible for routine local use")
    elif duration_s <= 300.0:
        status = "slow"
        reasons.append("task took several minutes")
    else:
        status = "blocked"
        reasons.append("task duration breaks the interactive coding loop")

    if first_request_total is not None:
        if first_request_total > 180.0:
            status = "blocked"
            reasons.append("first model request took over three minutes")
        elif first_request_total > 60.0 and status not in {"blocked"}:
            status = "slow"
            reasons.append("first model request took over one minute")
        elif first_request_total > 20.0 and status == "flow-friendly":
            status = "acceptable"
            reasons.append("first model request was noticeable")
    if first_token_after is not None and first_token_after > 30.0:
        if status != "blocked":
            status = "slow"
        reasons.append("first token from the backend took over 30 seconds")
    if max_prompt_tokens is not None and max_prompt_tokens > 16000:
        reasons.append("agent sent a large prompt/context payload")

    return {
        "status": status,
        "metrics": {
            "task_duration_s": duration_s,
            "first_request_total_s": first_request_total,
            "first_token_after_s": first_token_after,
            "max_prompt_tokens": max_prompt_tokens,
        },
        "reasons": reasons,
    }


def footprint(record: Dict) -> Dict:
    rss_delta = _rss_delta_gib(record)
    backend_start = record.get("backend_start") if isinstance(record.get("backend_start"), dict) else {}
    load_s = _number(backend_start.get("load_s")) if backend_start else _number(record.get("load_s"))
    operating_condition = str(record.get("operating_condition") or "")
    if operating_condition == "unspecified":
        operating_condition = ""
    reasons: List[str] = []

    if rss_delta is None:
        status = "unknown"
        reasons.append("no memory measurement was recorded")
    elif rss_delta is not None and rss_delta > 8.0:
        status = "heavy"
        reasons.append("memory growth was over 8 GiB")
    elif rss_delta is not None and rss_delta > 4.0:
        status = "moderate"
        reasons.append("memory growth was over 4 GiB")
    else:
        status = "light"
        reasons.append("no high memory growth was observed")

    if operating_condition:
        reasons.append(f"operating condition: {operating_condition}")
    if load_s is not None and load_s > 300.0:
        status = "moderate" if status == "light" else status
        reasons.append("cold model load was over five minutes")

    return {
        "status": status,
        "metrics": {
            "rss_delta_gib": rss_delta,
            "cold_model_load_s": load_s,
            "operating_condition": operating_condition or None,
        },
        "reasons": reasons,
    }


def agent_verdict(axes: Dict[str, Dict]) -> str:
    efficacy = axes.get("efficacy", {}).get("status")
    responsiveness = axes.get("responsiveness", {}).get("status")
    reliability = axes.get("reliability", {}).get("status")
    footprint_status = axes.get("footprint", {}).get("status")

    if efficacy in {"failed", "not attempted"} or reliability == "failed" or responsiveness == "blocked":
        return "not viable"
    if efficacy != "resolved":
        return "experimental"
    if responsiveness in {"slow", "unknown"} or reliability in {"warning", "unknown"}:
        return "constrained"
    if footprint_status == "heavy":
        return "constrained"
    if responsiveness in {"flow-friendly", "acceptable"} and reliability == "clean":
        return "practical"
    return "experimental"


def verdict_for_record(record: Dict) -> str:
    experience = record.get("developer_experience")
    if isinstance(experience, dict):
        verdict = experience.get("verdict")
        if isinstance(verdict, str) and verdict:
            return verdict
        label = experience.get("label")
        if isinstance(label, str) and label:
            return _legacy_label_to_verdict(label)
    return ""


def axis_status(record: Dict, axis: str) -> str:
    experience = record.get("developer_experience")
    if not isinstance(experience, dict):
        return ""
    axes = experience.get("evidence_axes")
    if not isinstance(axes, dict):
        return ""
    detail = axes.get(axis)
    if not isinstance(detail, dict):
        return ""
    return str(detail.get("status") or "")


def _top_reasons(axes: Dict[str, Dict], verdict: str) -> List[str]:
    reasons = [f"verdict: {verdict}"]
    axis_order = (
        ("responsiveness", "efficacy", "reliability", "footprint")
        if "efficacy" in axes
        else ("inference_efficiency", "responsiveness", "reliability", "footprint")
    )
    for axis_name in axis_order:
        axis = axes.get(axis_name)
        if not isinstance(axis, dict):
            continue
        axis_reasons = axis.get("reasons")
        if isinstance(axis_reasons, list):
            for reason in axis_reasons[:2]:
                reasons.append(f"{axis_name}: {reason}")
    return reasons[:6]


def _legacy_label_to_verdict(label: str) -> str:
    mapping = {
        "fabulous": "practical",
        "good enough": "practical",
        "usable": "constrained",
        "not usable": "not viable",
    }
    return mapping.get(label, label)


def _line_changes(value: object) -> Optional[int]:
    if not isinstance(value, str) or not value:
        return None
    insertions = sum(int(match) for match in re.findall(r"(\d+)\s+insertion", value.replace(",", "")))
    deletions = sum(int(match) for match in re.findall(r"(\d+)\s+deletion", value.replace(",", "")))
    total = insertions + deletions
    return total if total else None


def _count_error_lines(text: str) -> int:
    count = 0
    for line in text.splitlines():
        lowered = line.lower()
        if "error" in lowered or "traceback" in lowered or "exception" in lowered:
            count += 1
    return count


def _looks_like_timeout(stderr: str, returncode: object) -> bool:
    if returncode == 124:
        return True
    lowered = stderr.lower()
    return "timed out" in lowered or "timeout" in lowered


def _looks_like_context_exhaustion(text: str) -> bool:
    lowered = text.lower()
    markers = ("context length", "context window", "maximum context", "too many tokens", "context exhausted")
    return any(marker in lowered for marker in markers)


def _number(value: object) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _rss_delta_gib(record: Dict) -> Optional[float]:
    before = _number(record.get("rss_before_bytes"))
    after = _number(record.get("rss_after_bytes"))
    if before is None or after is None:
        return None
    return (after - before) / (1024**3)


def _short(value: object, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "..."
