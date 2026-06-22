"""Experiment result serialization."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .experience import annotate_record, axis_status, verdict_for_record


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def write_outputs(suite: str, records: List[Dict], out_dir: Path) -> Tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [annotate_record(dict(record)) for record in records]
    base = out_dir / f"{suite}-{timestamp()}"
    jsonl = base.with_suffix(".jsonl")
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    write_jsonl(records, jsonl)
    write_csv(records, csv_path)
    write_markdown(suite, records, md_path)
    return jsonl, csv_path, md_path


def write_jsonl(records: Iterable[Dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True))
            handle.write("\n")


def write_csv(records: List[Dict], path: Path) -> None:
    fields = [
        "type",
        "suite",
        "run",
        "backend",
        "protocol",
        "model",
        "prompt",
        "prompt_chars",
        "max_tokens",
        "operating_condition",
        "repetition",
        "ok",
        "status",
        "load_s",
        "ttft_s",
        "total_s",
        "tokens_per_second",
        "developer_experience_verdict",
        "developer_experience_scope",
        "developer_experience_claim",
        "inference_efficiency_status",
        "efficacy_status",
        "responsiveness_status",
        "reliability_status",
        "footprint_status",
        "event_count",
        "estimated_output_chars",
        "usage_output_tokens",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            if record.get("type") == "measurement":
                writer.writerow(_flatten_experience(record))


def write_markdown(suite: str, records: List[Dict], path: Path) -> None:
    measurements = [record for record in records if record.get("type") == "measurement"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {suite} result summary\n\n")
        handle.write("| Run | Prompt | Scope | Verdict | Inference | Responsiveness | Reliability | Footprint | OK | TTFT s | Total s | Tok/s | Error |\n")
        handle.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |\n")
        for record in measurements:
            handle.write(
                "| {run} | {prompt} | {scope} | {verdict} | {inference} | {response} | {reliability} | {footprint} | {ok} | {ttft} | {total} | {tps} | {error} |\n".format(
                    run=_cell(record.get("run")),
                    prompt=_cell(record.get("prompt")),
                    scope=_cell(_experience_value(record, "scope")),
                    verdict=_cell(verdict_for_record(record)),
                    inference=_cell(axis_status(record, "inference_efficiency")),
                    response=_cell(axis_status(record, "responsiveness")),
                    reliability=_cell(axis_status(record, "reliability")),
                    footprint=_cell(axis_status(record, "footprint")),
                    ok="yes" if record.get("ok") else "no",
                    ttft=_num(record.get("ttft_s")),
                    total=_num(record.get("total_s")),
                    tps=_num(record.get("tokens_per_second")),
                    error=_cell(record.get("error") or ""),
                )
            )


def _flatten_experience(record: Dict) -> Dict:
    row = dict(record)
    row["developer_experience_verdict"] = verdict_for_record(record)
    row["developer_experience_scope"] = _experience_value(record, "scope")
    row["developer_experience_claim"] = _experience_value(record, "claim")
    row["inference_efficiency_status"] = axis_status(record, "inference_efficiency")
    row["efficacy_status"] = axis_status(record, "efficacy")
    row["responsiveness_status"] = axis_status(record, "responsiveness")
    row["reliability_status"] = axis_status(record, "reliability")
    row["footprint_status"] = axis_status(record, "footprint")
    return row


def _experience_value(record: Dict, key: str) -> object:
    experience = record.get("developer_experience")
    if isinstance(experience, dict):
        return experience.get(key, "")
    return ""


def _num(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return ""


def _cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")
