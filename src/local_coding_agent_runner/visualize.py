"""HTML visualization for experiment JSONL results."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .experience import annotate_record, axis_status, verdict_for_record


def load_result_files(paths: Sequence[Path]) -> List[Dict]:
    records: List[Dict] = []
    for path in paths:
        current_suite = path.stem
        current_operating_condition = "unspecified"
        if not path.exists():
            raise FileNotFoundError(f"result file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{line_number}: expected JSON object")
                if record.get("type") == "metadata" and record.get("suite"):
                    current_suite = str(record["suite"])
                    current_operating_condition = str(record.get("operating_condition") or "unspecified")
                record.setdefault("suite", current_suite)
                record.setdefault("operating_condition", current_operating_condition)
                record["_source_file"] = str(path)
                annotate_record(record)
                records.append(record)
    return records


def write_html_report(paths: Sequence[Path], out_path: Path, title: str = "Local coding-agent experiment report") -> Path:
    records = load_result_files(paths)
    html = render_html(records, title=title)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def render_html(records: List[Dict], title: str = "Local coding-agent experiment report") -> str:
    metadata = [record for record in records if record.get("type") == "metadata"]
    measurements = [record for record in records if record.get("type") == "measurement"]
    tasks = [record for record in records if record.get("type") == "agent_task"]
    backend_starts = [record for record in records if record.get("type") == "backend_start"]
    swebench = [record for record in records if record.get("type") == "swebench_evaluation"]
    suites = sorted({str(record.get("suite", "")) for record in records if record.get("suite")})

    measurement_ok = sum(1 for record in measurements if record.get("ok"))
    task_ok = sum(1 for record in tasks if record.get("ok"))
    dx_label, dx_note = _overall_verdict(measurements + tasks)
    sections = [
        _html_head(title),
        "<body>",
        f"<main><header><p class=\"eyebrow\">Local Coding Agent Runner</p><h1>{_h(title)}</h1><p class=\"subtle\">{len(records)} records from {len(suites)} suite(s).</p></header>",
        _cards(
            [
                ("Suites", str(len(suites)), ", ".join(suites) or "none"),
                ("API Measurements", f"{measurement_ok}/{len(measurements)}", "successful requests"),
                ("Agent Tasks", f"{task_ok}/{len(tasks)}", "tasks passed"),
                ("Usability Verdict", dx_label, dx_note),
                ("SWE-bench Runs", str(len(swebench)), "official evaluator wrapper records"),
            ]
        ),
        _section("API Throughput", _metric_charts(measurements)),
        _section("Usability Verdict", _experience_summary(measurements + tasks)),
        _section("Evidence Axes", _evidence_axes_table(measurements + tasks)),
        _section("Agent Task Outcomes", _task_summary(tasks)),
        _section("Task Efficacy", _task_efficacy_table(tasks)),
        _section("Agent Reliability", _agent_reliability_table(tasks)),
        _section("Agent Backend Metrics", _agent_backend_metrics(tasks)),
        _section("Agent Backend Request Details", _agent_backend_request_details(tasks)),
        _section("API Measurements", _measurement_table(measurements)),
        _section("Agent Tasks", _task_table(tasks)),
        _section("Agent Run Details", _agent_run_details(tasks)),
        _section("Backend Starts", _backend_table(backend_starts)),
        _section("SWE-bench Evaluations", _swebench_table(swebench)),
        _section("Metadata", _metadata_table(metadata)),
        "</main></body></html>",
    ]
    return "\n".join(part for part in sections if part)


def _html_head(title: str) -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f7f4;
      --panel: #ffffff;
      --ink: #1e2424;
      --muted: #65706b;
      --line: #d9ddd7;
      --accent: #246b5a;
      --accent-2: #9a4f24;
      --bad: #a83232;
      --good: #2f7d4e;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 32px 20px 56px; }}
    header {{ margin-bottom: 22px; }}
    h1 {{ margin: 0; font-size: 28px; letter-spacing: 0; }}
    h2 {{ margin: 0 0 12px; font-size: 18px; letter-spacing: 0; }}
    .eyebrow {{ margin: 0 0 4px; color: var(--accent); font-weight: 700; text-transform: uppercase; font-size: 12px; }}
    .subtle {{ color: var(--muted); margin: 6px 0 0; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 18px 0 22px; }}
    .card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; }}
    .card .label {{ color: var(--muted); font-size: 12px; }}
    .card .value {{ font-size: 26px; font-weight: 750; margin-top: 4px; }}
    section {{ margin-top: 22px; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 16px; overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-top: 1px solid var(--line); padding: 8px 7px; vertical-align: top; text-align: left; }}
    th {{ color: var(--muted); font-size: 12px; font-weight: 650; background: #fbfbf8; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .ok {{ color: var(--good); font-weight: 700; }}
    .fail {{ color: var(--bad); font-weight: 700; }}
    .badge {{ display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: 2px 8px; font-size: 12px; font-weight: 700; white-space: nowrap; }}
    .dx-practical {{ color: #175f39; background: #e8f5ed; border-color: #b6dec7; }}
    .dx-constrained {{ color: #775a16; background: #faf0d0; border-color: #ead28b; }}
    .dx-experimental {{ color: #245f74; background: #e7f3f6; border-color: #b9dce6; }}
    .dx-not-viable {{ color: #8d2e2e; background: #f7e6e6; border-color: #e2b4b4; }}
    .dx-supporting-signal {{ color: #4d5d5a; background: #eef1ee; border-color: #cbd3cc; }}
    .dx-mixed {{ color: #4f3d75; background: #efeaf6; border-color: #d5c9e8; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
    .chart {{ border: 1px solid var(--line); border-radius: 8px; padding: 12px; background: #fbfbf8; }}
    .chart h3 {{ margin: 0 0 8px; font-size: 14px; }}
    svg {{ max-width: 100%; height: auto; display: block; }}
    .empty {{ color: var(--muted); padding: 10px 0; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
    .truncate {{ max-width: 360px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    details {{ border-top: 1px solid var(--line); padding: 10px 0; }}
    details:first-child {{ border-top: 0; }}
    summary {{ cursor: pointer; font-weight: 700; }}
    pre {{ white-space: pre-wrap; overflow-x: auto; margin: 10px 0 0; padding: 10px; border: 1px solid var(--line); border-radius: 6px; background: #fbfbf8; }}
  </style>
</head>""".format(title=_h(title))


def _cards(items: List[tuple]) -> str:
    body = []
    for label, value, note in items:
        body.append(
            "<div class=\"card\"><div class=\"label\">{}</div><div class=\"value\">{}</div><p class=\"subtle\">{}</p></div>".format(
                _h(label),
                _h(value),
                _h(note),
            )
        )
    return "<div class=\"cards\">{}</div>".format("".join(body))


def _section(title: str, body: str) -> str:
    if not body:
        return ""
    return "<section><h2>{}</h2>{}</section>".format(_h(title), body)


def _metric_charts(measurements: List[Dict]) -> str:
    if not measurements:
        return "<p class=\"empty\">No API measurement records found.</p>"
    charts = [
        _bar_chart("Tokens per second", measurements, "tokens_per_second", suffix=" tok/s", lower_is_better=False),
        _bar_chart("Time to first token", measurements, "ttft_s", suffix=" s", lower_is_better=True),
        _bar_chart("Total generation time", measurements, "total_s", suffix=" s", lower_is_better=True),
    ]
    return "<div class=\"grid\">{}</div>".format("".join(charts))


def _bar_chart(title: str, records: List[Dict], key: str, suffix: str, lower_is_better: bool) -> str:
    rows = []
    for record in records:
        value = record.get(key)
        if isinstance(value, (int, float)):
            label = "{} / {}".format(record.get("run", ""), record.get("prompt", ""))
            rows.append((label, float(value), bool(record.get("ok"))))
    if not rows:
        return "<div class=\"chart\"><h3>{}</h3><p class=\"empty\">No numeric data.</p></div>".format(_h(title))
    rows = sorted(rows, key=lambda item: item[1], reverse=not lower_is_better)[:12]
    max_value = max(value for _, value, _ in rows) or 1.0
    width = 620
    row_h = 28
    label_w = 250
    chart_w = width - label_w - 88
    height = 34 + row_h * len(rows)
    pieces = [
        "<div class=\"chart\"><h3>{}</h3>".format(_h(title)),
        f"<svg viewBox=\"0 0 {width} {height}\" role=\"img\" aria-label=\"{_h(title)}\">",
    ]
    for idx, (label, value, ok) in enumerate(rows):
        y = 26 + idx * row_h
        bar_w = max(1, int((value / max_value) * chart_w))
        color = "#2f7d4e" if ok else "#a83232"
        pieces.append(f"<text x=\"0\" y=\"{y + 14}\" font-size=\"12\" fill=\"#1e2424\">{_h(_short(label, 34))}</text>")
        pieces.append(f"<rect x=\"{label_w}\" y=\"{y}\" width=\"{bar_w}\" height=\"16\" rx=\"3\" fill=\"{color}\"></rect>")
        pieces.append(f"<text x=\"{label_w + bar_w + 8}\" y=\"{y + 13}\" font-size=\"12\" fill=\"#65706b\">{_fmt(value)}{_h(suffix)}</text>")
    pieces.append("</svg></div>")
    return "".join(pieces)


def _task_summary(tasks: List[Dict]) -> str:
    if not tasks:
        return "<p class=\"empty\">No agent task records found.</p>"
    by_run: Dict[str, List[Dict]] = defaultdict(list)
    for task in tasks:
        by_run[str(task.get("run", "unknown"))].append(task)
    rows = []
    for run, items in sorted(by_run.items()):
        ok = sum(1 for item in items if item.get("ok"))
        verdicts = _verdict_counts(items)
        rows.append(
            "<tr><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td><td class=\"num\">{:.1f}%</td><td>{}</td><td>{}</td></tr>".format(
                _h(run),
                ok,
                len(items),
                (ok / len(items)) * 100 if items else 0.0,
                _experience_badge(_aggregate_verdict(items)),
                _h(verdicts),
            )
        )
    return "<table><thead><tr><th>Run</th><th>Passed</th><th>Total</th><th>Pass Rate</th><th>Verdict</th><th>Verdict Mix</th></tr></thead><tbody>{}</tbody></table>".format("".join(rows))


def _experience_summary(records: List[Dict]) -> str:
    scored = [record for record in records if isinstance(record.get("developer_experience"), dict)]
    if not scored:
        return "<p class=\"empty\">No developer-experience assessment found.</p>"
    by_run: Dict[str, List[Dict]] = defaultdict(list)
    for record in scored:
        key = "{} / {}".format(record.get("run", "unknown"), record.get("model", ""))
        by_run[key].append(record)
    rows = []
    for run, items in sorted(by_run.items()):
        verdict = _aggregate_verdict(items)
        verdicts = _verdict_counts(items)
        sample = _experience_reasons(items[0])
        rows.append(
            "<tr><td>{run}</td><td>{scope}</td><td>{verdict}</td><td>{mix}</td><td>{claim}</td><td class=\"truncate\">{reasons}</td></tr>".format(
                run=_h(run),
                scope=_h(_experience_scope(items[0])),
                verdict=_experience_badge(verdict),
                mix=_h(verdicts),
                claim=_h(_experience_claim(items[0])),
                reasons=_h(sample),
            )
        )
    header = "<tr><th>Run / Model</th><th>Scope</th><th>Verdict</th><th>Verdict Mix</th><th>Claim Boundary</th><th>Example Reason</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _evidence_axes_table(records: List[Dict]) -> str:
    assessed = [record for record in records if isinstance(record.get("developer_experience"), dict)]
    if not assessed:
        return "<p class=\"empty\">No evidence-axis assessment found.</p>"
    rows = []
    for record in assessed:
        inference = axis_status(record, "inference_efficiency")
        efficacy = axis_status(record, "efficacy")
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{type}</td><td>{model}</td><td>{verdict}</td><td>{efficacy}</td><td>{inference}</td><td>{resp}</td><td>{rel}</td><td>{foot}</td><td>{condition}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                type=_h(record.get("type", "")),
                model=_h(record.get("model", "")),
                verdict=_developer_experience_badge(record),
                efficacy=_h(efficacy),
                inference=_h(inference),
                resp=_h(axis_status(record, "responsiveness")),
                rel=_h(axis_status(record, "reliability")),
                foot=_h(axis_status(record, "footprint")),
                condition=_h(record.get("operating_condition", "")),
            )
        )
    header = "<tr><th>Suite</th><th>Run</th><th>Type</th><th>Model</th><th>Verdict</th><th>Efficacy</th><th>Inference</th><th>Responsiveness</th><th>Reliability</th><th>Footprint</th><th>Operating Condition</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _task_efficacy_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No agent task records found.</p>"
    rows = []
    for record in records:
        efficacy = record.get("task_efficacy") if isinstance(record.get("task_efficacy"), dict) else {}
        metrics = efficacy.get("metrics") if isinstance(efficacy.get("metrics"), dict) else {}
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{task}</td><td>{status}</td><td>{attempted}</td><td>{patch}</td><td>{applied}</td><td class=\"num\">{tests}</td><td class=\"num\">{passed}</td><td>{grader}</td><td>{resolved}</td><td class=\"num\">{changed}</td><td class=\"num\">{lines}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                task=_h(record.get("task", "")),
                status=_h(efficacy.get("status", "")),
                attempted=_yes_no(metrics.get("task_attempted")),
                patch=_yes_no(metrics.get("patch_produced")),
                applied=_yes_no(metrics.get("patch_applied")),
                tests=_fmt(metrics.get("tests_executed")),
                passed=_fmt(metrics.get("tests_passed")),
                grader=_yes_no(metrics.get("grader_completed")),
                resolved=_yes_no(metrics.get("resolved")),
                changed=_fmt(metrics.get("changed_files")),
                lines=_fmt(metrics.get("lines_changed")),
            )
        )
    header = "<tr><th>Suite</th><th>Run</th><th>Task</th><th>Status</th><th>Attempted</th><th>Patch Produced</th><th>Patch Applied</th><th>Tests</th><th>Tests Passed</th><th>Grader Completed</th><th>Resolved</th><th>Changed Files</th><th>Lines Changed</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _agent_reliability_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No agent task records found.</p>"
    rows = []
    for record in records:
        reliability = record.get("agent_system_reliability") if isinstance(record.get("agent_system_reliability"), dict) else {}
        metrics = reliability.get("metrics") if isinstance(reliability.get("metrics"), dict) else {}
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{agent}</td><td>{status}</td><td class=\"num\">{requests}</td><td class=\"num\">{turns}</td><td class=\"num\">{tools}</td><td class=\"num\">{attempted}</td><td class=\"num\">{successful}</td><td class=\"num\">{malformed}</td><td class=\"num\">{failed_tools}</td><td class=\"num\">{backend_errors}</td><td class=\"num\">{agent_errors}</td><td class=\"num\">{timeouts}</td><td>{context}</td><td>{complete}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                agent=_h(record.get("agent", "")),
                status=_h(reliability.get("status", "")),
                requests=_fmt(metrics.get("request_count")),
                turns=_fmt(metrics.get("turn_count")),
                tools=_fmt(metrics.get("tool_definitions_sent_max")),
                attempted=_fmt(metrics.get("tool_calls_attempted")),
                successful=_fmt(metrics.get("successful_tool_calls")),
                malformed=_fmt(metrics.get("malformed_tool_calls")),
                failed_tools=_fmt(metrics.get("failed_tool_calls")),
                backend_errors=_fmt(metrics.get("backend_errors")),
                agent_errors=_fmt(metrics.get("agent_errors")),
                timeouts=_fmt(metrics.get("timeouts")),
                context=_yes_no(metrics.get("context_exhaustion")),
                complete=_yes_no(metrics.get("completion_without_harness_error")),
            )
        )
    header = "<tr><th>Suite</th><th>Run</th><th>Agent</th><th>Status</th><th>Backend Reqs</th><th>Turns</th><th>Tool Definitions</th><th>Tool Calls Attempted</th><th>Successful Tool Calls</th><th>Malformed Tool Calls</th><th>Failed Tool Calls</th><th>Backend Errors</th><th>Agent Errors</th><th>Timeouts</th><th>Context Exhaustion</th><th>Completed</th></tr>"
    note = "<p class=\"subtle\">Null tool-call counts mean the agent trace did not expose raw tool events; they are not interpreted as zero.</p>"
    return note + "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _measurement_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No API measurement records found.</p>"
    rows = []
    for record in records:
        rss_mb = _rss_delta_mb(record)
        rss_before = _bytes_to_mb(record.get("rss_before_bytes"))
        rss_after = _bytes_to_mb(record.get("rss_after_bytes"))
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{backend}</td><td>{protocol}</td><td>{model}</td><td>{prompt}</td><td>{condition}</td><td>{scope}</td><td>{dx}</td><td>{ok}</td><td class=\"num\">{status}</td><td class=\"num\">{rep}</td><td class=\"num\">{prompt_chars}</td><td class=\"num\">{max_tokens}</td><td class=\"num\">{load}</td><td class=\"num\">{ttft}</td><td class=\"num\">{total}</td><td class=\"num\">{tps}</td><td class=\"num\">{events}</td><td class=\"num\">{est_chars}</td><td class=\"num\">{usage_tokens}</td><td class=\"num\">{rss_before}</td><td class=\"num\">{rss_after}</td><td class=\"num\">{rss}</td><td class=\"truncate\">{error}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                backend=_h(record.get("backend", "")),
                protocol=_h(record.get("protocol", "")),
                model=_h(record.get("model", "")),
                prompt=_h(record.get("prompt", "")),
                condition=_h(record.get("operating_condition", "")),
                scope=_h(_experience_scope(record)),
                dx=_developer_experience_badge(record),
                ok=_ok(record.get("ok")),
                status=_h(record.get("status", "")),
                rep=_h(record.get("repetition", "")),
                prompt_chars=_h(record.get("prompt_chars", "")),
                max_tokens=_h(record.get("max_tokens", "")),
                load=_fmt(record.get("load_s")),
                ttft=_fmt(record.get("ttft_s")),
                total=_fmt(record.get("total_s")),
                tps=_fmt(record.get("tokens_per_second")),
                events=_fmt(record.get("event_count")),
                est_chars=_fmt(record.get("estimated_output_chars")),
                usage_tokens=_fmt(record.get("usage_output_tokens")),
                rss_before=_fmt(rss_before),
                rss_after=_fmt(rss_after),
                rss=_fmt(rss_mb),
                error=_h(record.get("error") or ""),
            )
        )
    header = "<tr><th>Suite</th><th>Run</th><th>Backend</th><th>Protocol</th><th>Model</th><th>Prompt</th><th>Operating Condition</th><th>Scope</th><th>Verdict</th><th>OK</th><th>Status</th><th>Rep</th><th>Prompt Chars</th><th>Max Tokens</th><th>Load s</th><th>TTFT s</th><th>Total s</th><th>Tok/s</th><th>Events</th><th>Est Chars</th><th>Usage Out Tokens</th><th>RSS Before MiB</th><th>RSS After MiB</th><th>RSS Delta MiB</th><th>Error</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _agent_backend_metrics(records: List[Dict]) -> str:
    rows = []
    for record in records:
        metrics = record.get("backend_request_metrics")
        if not isinstance(metrics, dict):
            continue
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{agent}</td><td>{model}</td><td class=\"num\">{requests}</td><td class=\"num\">{first_prompt}</td><td class=\"num\">{max_prompt}</td><td class=\"num\">{first_token}</td><td class=\"num\">{first_total}</td><td class=\"num\">{cached}</td><td class=\"num\">{remaining}</td><td class=\"num\">{backend_total}</td><td class=\"num\">{backend_tps}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                agent=_h(record.get("agent", "")),
                model=_h(record.get("model", "")),
                requests=_fmt(metrics.get("request_count")),
                first_prompt=_fmt(metrics.get("first_request_prompt_tokens")),
                max_prompt=_fmt(metrics.get("max_prompt_tokens")),
                first_token=_fmt(metrics.get("first_token_after_s")),
                first_total=_fmt(metrics.get("first_request_total_s")),
                cached=_fmt(metrics.get("max_cached_tokens")),
                remaining=_fmt(metrics.get("max_remaining_prefill_tokens")),
                backend_total=_fmt(metrics.get("aggregate_total_s")),
                backend_tps=_fmt(metrics.get("aggregate_output_tokens_per_second")),
            )
        )
    if not rows:
        return "<p class=\"empty\">No parsed agent backend metrics found.</p>"
    header = "<tr><th>Suite</th><th>Run</th><th>Agent</th><th>Model</th><th>Backend Reqs</th><th>First Prompt Tokens</th><th>Max Prompt Tokens</th><th>First Token s</th><th>First Request s</th><th>Max Cached Tokens</th><th>Max Remaining Prefill</th><th>Backend Total s</th><th>Backend Tok/s</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _agent_backend_request_details(records: List[Dict]) -> str:
    details = []
    for record in records:
        metrics = record.get("backend_request_metrics")
        if not isinstance(metrics, dict):
            continue
        detail = {
            "request_shapes": metrics.get("request_shapes") or [],
            "requests": metrics.get("requests") or [],
            "cache_fetches": metrics.get("cache_fetches") or [],
            "first_token_after_s_values": metrics.get("first_token_after_s_values") or [],
            "raw_excerpt": metrics.get("raw_excerpt") or "",
        }
        details.append(
            _details(
                "{} / {} / {}".format(record.get("suite", ""), record.get("run", ""), record.get("task", "")),
                detail,
            )
        )
    if not details:
        return "<p class=\"empty\">No parsed agent backend request details found.</p>"
    return "".join(details)


def _task_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No agent task records found.</p>"
    rows = []
    for record in records:
        test_total = len(record.get("tests") or [])
        test_ok = sum(1 for test in record.get("tests") or [] if test.get("returncode") == 0)
        changed = ", ".join(record.get("changed_files") or [])
        stderr = record.get("agent_stderr") or record.get("error") or ""
        backend_metrics = record.get("backend_request_metrics") if isinstance(record.get("backend_request_metrics"), dict) else {}
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{agent}</td><td>{backend}</td><td>{model}</td><td>{task}</td><td>{condition}</td><td>{scope}</td><td>{dx}</td><td>{ok}</td><td class=\"num\">{tests}</td><td>{changed}</td><td class=\"num\">{duration}</td><td class=\"num\">{first_prompt}</td><td class=\"num\">{first_token}</td><td class=\"num\">{first_request}</td><td class=\"truncate\">{stderr}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                agent=_h(record.get("agent", "")),
                backend=_h(record.get("backend", "")),
                model=_h(record.get("model", "")),
                task=_h(record.get("task", "")),
                condition=_h(record.get("operating_condition", "")),
                scope=_h(_experience_scope(record)),
                dx=_developer_experience_badge(record),
                ok=_ok(record.get("ok")),
                tests=f"{test_ok}/{test_total}",
                changed=_h(changed),
                duration=_fmt(record.get("duration_s")),
                first_prompt=_fmt(backend_metrics.get("first_request_prompt_tokens")),
                first_token=_fmt(backend_metrics.get("first_token_after_s")),
                first_request=_fmt(backend_metrics.get("first_request_total_s")),
                stderr=_h(_short(stderr, 160)),
            )
        )
    header = "<tr><th>Suite</th><th>Run</th><th>Agent</th><th>Backend</th><th>Model</th><th>Task</th><th>Operating Condition</th><th>Scope</th><th>Verdict</th><th>OK</th><th>Tests</th><th>Changed Files</th><th>Duration s</th><th>First Prompt Tokens</th><th>First Token s</th><th>First Request s</th><th>Failure</th></tr>"
    return "<table><thead>{}</thead><tbody>{}</tbody></table>".format(header, "".join(rows))


def _agent_run_details(records: List[Dict]) -> str:
    details = []
    for record in records:
        detail = {
            "agent_command": record.get("agent_command") or [],
            "agent_returncode": record.get("agent_returncode"),
            "agent_stdout": record.get("agent_stdout") or "",
            "agent_stderr": record.get("agent_stderr") or "",
            "tests": record.get("tests") or [],
            "changed_files": record.get("changed_files") or [],
            "git_status": record.get("git_status") or "",
            "git_diff_stat": record.get("git_diff_stat") or "",
            "backend_start": record.get("backend_start") or {},
            "backend_stop": record.get("backend_stop") or {},
            "task_efficacy": record.get("task_efficacy") or {},
            "agent_system_reliability": record.get("agent_system_reliability") or {},
            "developer_experience": record.get("developer_experience") or {},
            "workspace": record.get("workspace") or "",
            "source_repo": record.get("source_repo") or "",
        }
        details.append(
            _details(
                "{} / {} / {}".format(record.get("suite", ""), record.get("run", ""), record.get("task", "")),
                detail,
            )
        )
    if not details:
        return "<p class=\"empty\">No agent task records found.</p>"
    return "".join(details)


def _backend_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No backend start records found.</p>"
    rows = []
    for record in records:
        rows.append(
            "<tr><td>{suite}</td><td>{run}</td><td>{backend}</td><td>{model}</td><td>{ok}</td><td class=\"num\">{load}</td><td>{message}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                run=_h(record.get("run", "")),
                backend=_h(record.get("backend", "")),
                model=_h(record.get("model", "")),
                ok=_ok(record.get("ok")),
                load=_fmt(record.get("load_s")),
                message=_h(record.get("message", "")),
            )
        )
    return "<table><thead><tr><th>Suite</th><th>Run</th><th>Backend</th><th>Model</th><th>OK</th><th>Load s</th><th>Message</th></tr></thead><tbody>{}</tbody></table>".format("".join(rows))


def _swebench_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No SWE-bench evaluator records found.</p>"
    rows = []
    for record in records:
        rows.append(
            "<tr><td>{dataset}</td><td>{run_id}</td><td>{ok}</td><td class=\"num\">{duration}</td><td class=\"num\">{returncode}</td><td class=\"truncate\">{stderr}</td></tr>".format(
                dataset=_h(record.get("dataset_name", "")),
                run_id=_h(record.get("run_id", "")),
                ok=_ok(record.get("ok")),
                duration=_fmt(record.get("duration_s")),
                returncode=_h(record.get("returncode", "")),
                stderr=_h(_short(record.get("stderr", ""), 160)),
            )
        )
    return "<table><thead><tr><th>Dataset</th><th>Run ID</th><th>OK</th><th>Duration s</th><th>Exit</th><th>Failure</th></tr></thead><tbody>{}</tbody></table>".format("".join(rows))


def _metadata_table(records: List[Dict]) -> str:
    if not records:
        return "<p class=\"empty\">No metadata records found.</p>"
    rows = []
    for record in records:
        env = record.get("environment") if isinstance(record.get("environment"), dict) else {}
        rows.append(
            "<tr><td>{suite}</td><td>{desc}</td><td>{condition}</td><td>{platform}</td><td>{rapid}</td><td>{source}</td></tr>".format(
                suite=_h(record.get("suite", "")),
                desc=_h(_short(record.get("description", ""), 120)),
                condition=_h(record.get("operating_condition", "")),
                platform=_h(env.get("platform", "")),
                rapid=_h(env.get("rapid_mlx_version", "")),
                source=_h(record.get("_source_file", "")),
            )
        )
    return "<table><thead><tr><th>Suite</th><th>Description</th><th>Operating Condition</th><th>Platform</th><th>Rapid-MLX</th><th>Source</th></tr></thead><tbody>{}</tbody></table>".format("".join(rows))


def _rss_delta_mb(record: Dict) -> Optional[float]:
    before = record.get("rss_before_bytes")
    after = record.get("rss_after_bytes")
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        return (after - before) / (1024 * 1024)
    return None


def _bytes_to_mb(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        return value / (1024 * 1024)
    return None


def _overall_verdict(records: List[Dict]) -> tuple:
    agent_records = [record for record in records if record.get("type") == "agent_task" and verdict_for_record(record)]
    if agent_records:
        verdict = _aggregate_verdict(agent_records)
        return (verdict, f"{_verdict_counts(agent_records)} across {len(agent_records)} agent task(s)")
    supporting = [record for record in records if verdict_for_record(record)]
    if supporting:
        return ("supporting signal", "API probes only; no end-to-end agent-task verdict")
    return ("n/a", "no assessed records")


def _experience_scope(record: Dict) -> str:
    experience = record.get("developer_experience")
    if not isinstance(experience, dict):
        return ""
    return str(experience.get("scope") or "")


def _experience_claim(record: Dict) -> str:
    experience = record.get("developer_experience")
    if not isinstance(experience, dict):
        return ""
    return str(experience.get("claim") or "")


def _developer_experience_badge(record: Dict) -> str:
    verdict = verdict_for_record(record)
    return _experience_badge(verdict) if verdict else ""


def _experience_badge(label: str) -> str:
    return "<span class=\"badge dx-{class_name}\">{label}</span>".format(
        class_name=_h(label.replace(" ", "-")),
        label=_h(label),
    )


def _aggregate_verdict(records: List[Dict]) -> str:
    verdicts = [verdict_for_record(record) for record in records if verdict_for_record(record)]
    if not verdicts:
        return "n/a"
    unique = sorted(set(verdicts))
    if len(unique) == 1:
        return unique[0]
    agent_verdicts = [verdict for verdict in verdicts if verdict != "supporting signal"]
    if not agent_verdicts:
        return "supporting signal"
    return "mixed"


def _verdict_counts(records: List[Dict]) -> str:
    counts: Dict[str, int] = defaultdict(int)
    for record in records:
        verdict = verdict_for_record(record)
        if verdict:
            counts[verdict] += 1
    return ", ".join(f"{verdict}: {count}" for verdict, count in sorted(counts.items())) or ""


def _experience_reasons(record: Dict) -> str:
    experience = record.get("developer_experience")
    if not isinstance(experience, dict):
        return ""
    reasons = experience.get("reasons")
    if not isinstance(reasons, list):
        return ""
    return "; ".join(str(reason) for reason in reasons[:3])


def _ok(value: object) -> str:
    if value:
        return "<span class=\"ok\">yes</span>"
    return "<span class=\"fail\">no</span>"


def _yes_no(value: object) -> str:
    if value is True:
        return "<span class=\"ok\">yes</span>"
    if value is False:
        return "<span class=\"fail\">no</span>"
    return ""


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        return str(value)
    return ""


def _details(title: str, value: object) -> str:
    return "<details><summary>{}</summary><pre>{}</pre></details>".format(
        _h(title),
        _h(json.dumps(value, indent=2, sort_keys=True)),
    )


def _short(value: object, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _h(value: object) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
