"""Tiny HTTP and SSE client helpers built on the standard library."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional


@dataclass
class HttpResult:
    ok: bool
    status: int
    body: str
    elapsed_s: float
    error: Optional[str] = None

    def json(self) -> Dict[str, Any]:
        return json.loads(self.body)


@dataclass
class StreamResult:
    ok: bool
    status: int
    ttft_s: Optional[float]
    total_s: float
    event_count: int
    estimated_output_chars: int
    usage_output_tokens: Optional[int]
    error: Optional[str] = None

    @property
    def output_tokens_estimate(self) -> Optional[float]:
        if self.usage_output_tokens is not None:
            return float(self.usage_output_tokens)
        if self.estimated_output_chars:
            return max(1.0, self.estimated_output_chars / 4.0)
        return None

    @property
    def tokens_per_second(self) -> Optional[float]:
        tokens = self.output_tokens_estimate
        if not tokens or self.total_s <= 0:
            return None
        return tokens / self.total_s


def get_json(url: str, timeout: float = 5.0) -> HttpResult:
    started = time.perf_counter()
    try:
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            return HttpResult(True, int(response.status), body, time.perf_counter() - started)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return HttpResult(False, int(exc.code), body, time.perf_counter() - started, str(exc))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HttpResult(False, 0, "", time.perf_counter() - started, str(exc))


def post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 30.0) -> HttpResult:
    started = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    try:
        request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            return HttpResult(200 <= int(response.status) < 300, int(response.status), body, time.perf_counter() - started)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return HttpResult(False, int(exc.code), body, time.perf_counter() - started, str(exc))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return HttpResult(False, 0, "", time.perf_counter() - started, str(exc))


def post_sse(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 180.0,
) -> StreamResult:
    started = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    if headers:
        req_headers.update(headers)

    event_count = 0
    estimated_chars = 0
    usage_output_tokens: Optional[int] = None
    ttft_s: Optional[float] = None

    try:
        request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.status)
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                value = line[5:].strip()
                if not value or value == "[DONE]":
                    continue
                event_count += 1
                if ttft_s is None:
                    ttft_s = time.perf_counter() - started
                chars, output_tokens = _measure_event(value)
                estimated_chars += chars
                if output_tokens is not None:
                    usage_output_tokens = output_tokens
            ok = 200 <= status < 300 and event_count > 0
            error = None if ok else "no SSE data events received"
            return StreamResult(
                ok=ok,
                status=status,
                ttft_s=ttft_s,
                total_s=time.perf_counter() - started,
                event_count=event_count,
                estimated_output_chars=estimated_chars,
                usage_output_tokens=usage_output_tokens,
                error=error,
            )
    except urllib.error.HTTPError as exc:
        return StreamResult(False, int(exc.code), ttft_s, time.perf_counter() - started, event_count, estimated_chars, usage_output_tokens, str(exc))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return StreamResult(False, 0, ttft_s, time.perf_counter() - started, event_count, estimated_chars, usage_output_tokens, str(exc))


def _measure_event(raw_json: str) -> tuple:
    try:
        event = json.loads(raw_json)
    except json.JSONDecodeError:
        return (len(raw_json), None)

    output_tokens = _find_output_tokens(event)
    chars = 0
    for text in _text_fragments(event):
        chars += len(text)
    return (chars, output_tokens)


def _find_output_tokens(value: Any) -> Optional[int]:
    if isinstance(value, dict):
        usage = value.get("usage")
        if isinstance(usage, dict):
            for key in ("output_tokens", "completion_tokens", "generated_tokens"):
                if isinstance(usage.get(key), int):
                    return int(usage[key])
        for child in value.values():
            found = _find_output_tokens(child)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_output_tokens(child)
            if found is not None:
                return found
    return None


def _text_fragments(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key in ("text", "delta", "content"):
            item = value.get(key)
            if isinstance(item, str):
                yield item
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from _text_fragments(child)
    elif isinstance(value, list):
        for child in value:
            yield from _text_fragments(child)
