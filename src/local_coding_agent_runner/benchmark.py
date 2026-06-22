"""API-level compatibility experiments for local coding-agent backends."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from .backends import LiteLLMBackend, LMStudioBackend, RapidMLXBackend, StartResult
from .config import BenchmarkSuite, PromptSpec, RunSpec
from .experience import annotate_record
from .http_client import StreamResult, post_sse
from .results import write_outputs
from .system_info import pid_rss_bytes, snapshot


class BenchmarkRunner:
    def __init__(self, suite: BenchmarkSuite, out_dir: Path) -> None:
        self.suite = suite
        self.out_dir = out_dir
        self.records: List[Dict] = []

    def run(self) -> List[Dict]:
        self.records.append(
            {
                "type": "metadata",
                "suite": self.suite.suite,
                "description": self.suite.description,
                "hardware": self.suite.hardware,
                "operating_condition": self.suite.operating_condition,
                "environment": snapshot(),
                "created_at": time.time(),
            }
        )
        for run_spec in self.suite.runs:
            self._run_one(run_spec)
        write_outputs(self.suite.suite, self.records, self.out_dir)
        return self.records

    def _run_one(self, run_spec: RunSpec) -> None:
        backend = _backend_for(run_spec.backend)
        start_result: Optional[StartResult] = None
        if run_spec.start:
            start_result = backend.start(
                model=run_spec.model,
                context=run_spec.context_length,
                timeout_s=run_spec.timeout_s,
            ) if isinstance(backend, LMStudioBackend) else backend.start(
                model=run_spec.model,
                timeout_s=run_spec.timeout_s,
            )
            self.records.append(
                {
                    "type": "backend_start",
                    "suite": self.suite.suite,
                    "run": run_spec.name,
                    "backend": run_spec.backend,
                    "model": run_spec.model,
                    "operating_condition": run_spec.operating_condition or self.suite.operating_condition,
                    "ok": start_result.ok,
                    "load_s": start_result.load_s,
                    "message": start_result.message,
                    "base_url": start_result.base_url,
                    "created_at": time.time(),
                }
            )
            if not start_result.ok:
                self._record_skipped(run_spec, start_result.message)
                return

        try:
            status = backend.status()
            for prompt in run_spec.prompts:
                for repetition in range(1, run_spec.repetitions + 1):
                    self._measure(run_spec, prompt, repetition, backend, start_result.load_s if start_result else None, status.pid)
        finally:
            if run_spec.stop_after:
                outcome = backend.stop()
                self.records.append(
                    {
                        "type": "backend_stop",
                        "suite": self.suite.suite,
                        "run": run_spec.name,
                        "backend": run_spec.backend,
                        "model": run_spec.model,
                        "ok": outcome in ("stopped", "force-stopped", "not running"),
                        "message": outcome,
                        "created_at": time.time(),
                    }
                )

    def _measure(
        self,
        run_spec: RunSpec,
        prompt: PromptSpec,
        repetition: int,
        backend: object,
        load_s: Optional[float],
        pid: Optional[int],
    ) -> None:
        base_url = backend.base_url  # type: ignore[attr-defined]
        url, payload, headers = build_request(base_url, run_spec.protocol, run_spec.model, prompt.prompt, prompt.max_tokens)
        before_rss = pid_rss_bytes(pid)
        result = post_sse(url, payload, headers=headers, timeout=run_spec.timeout_s)
        after_rss = pid_rss_bytes(pid)
        operating_condition = run_spec.operating_condition or self.suite.operating_condition
        self.records.append(
            _measurement_record(
                self.suite.suite,
                run_spec,
                prompt,
                repetition,
                result,
                load_s,
                before_rss,
                after_rss,
                operating_condition,
            )
        )

    def _record_skipped(self, run_spec: RunSpec, reason: str) -> None:
        for prompt in run_spec.prompts:
            self.records.append(
                annotate_record(
                    {
                        "type": "measurement",
                        "suite": self.suite.suite,
                        "run": run_spec.name,
                        "backend": run_spec.backend,
                        "protocol": run_spec.protocol,
                        "model": run_spec.model,
                        "prompt": prompt.name,
                        "prompt_chars": len(prompt.prompt),
                        "max_tokens": prompt.max_tokens,
                        "operating_condition": run_spec.operating_condition or self.suite.operating_condition,
                        "repetition": 0,
                        "ok": False,
                        "status": 0,
                        "error": reason,
                        "created_at": time.time(),
                    }
                )
            )


def run_suite(suite: BenchmarkSuite, out_dir: Path) -> List[Dict]:
    return BenchmarkRunner(suite, out_dir).run()


def build_request(base_url: str, protocol: str, model: str, prompt: str, max_tokens: int) -> tuple:
    if protocol == "anthropic_messages":
        return (
            f"{base_url}/v1/messages",
            {
                "model": model,
                "max_tokens": max_tokens,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
            {
                "x-api-key": os.environ.get("ANTHROPIC_AUTH_TOKEN", "not-needed"),
                "anthropic-version": "2023-06-01",
            },
        )
    if protocol == "openai_chat":
        return (
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "max_tokens": max_tokens,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            },
            {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', os.environ.get('LMSTUDIO_API_KEY', 'not-needed'))}"},
        )
    if protocol == "openai_responses":
        return (
            f"{base_url}/v1/responses",
            {
                "model": model,
                "input": prompt,
                "max_output_tokens": max_tokens,
                "stream": True,
            },
            {"Authorization": f"Bearer {os.environ.get('LMSTUDIO_API_KEY', 'not-needed')}"},
        )
    raise ValueError(f"unknown protocol: {protocol}")


def _backend_for(name: str) -> object:
    if name == "rapid-mlx":
        return RapidMLXBackend()
    if name == "lmstudio":
        return LMStudioBackend()
    if name == "litellm":
        return LiteLLMBackend()
    raise ValueError(f"unknown backend: {name}")


def _measurement_record(
    suite: str,
    run_spec: RunSpec,
    prompt: PromptSpec,
    repetition: int,
    result: StreamResult,
    load_s: Optional[float],
    before_rss: Optional[int],
    after_rss: Optional[int],
    operating_condition: str,
) -> Dict:
    return annotate_record(
        {
        "type": "measurement",
        "suite": suite,
        "run": run_spec.name,
        "backend": run_spec.backend,
        "protocol": run_spec.protocol,
        "model": run_spec.model,
        "prompt": prompt.name,
        "prompt_chars": len(prompt.prompt),
        "max_tokens": prompt.max_tokens,
        "operating_condition": operating_condition,
        "repetition": repetition,
        "ok": result.ok,
        "status": result.status,
        "load_s": load_s,
        "ttft_s": result.ttft_s,
        "total_s": result.total_s,
        "tokens_per_second": result.tokens_per_second,
        "event_count": result.event_count,
        "estimated_output_chars": result.estimated_output_chars,
        "usage_output_tokens": result.usage_output_tokens,
        "rss_before_bytes": before_rss,
        "rss_after_bytes": after_rss,
        "error": result.error,
        "created_at": time.time(),
        }
    )
