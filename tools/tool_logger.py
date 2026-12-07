"""Structured tool-call logger with secret redaction."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any, Callable

import config

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "auth",
)

_SECRET_VALUE_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{10,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{10,}"),
    re.compile(r"Bearer\s+[0-9A-Za-z\-_.]+", re.IGNORECASE),
)


def _redact_string(value: str) -> str:
    """Mask any known secret patterns or configured API keys in a string."""
    redacted = value
    for secret in (config.GEMINI_API_KEY, config.TAVILY_API_KEY):
        if secret and len(secret) >= 6 and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def sanitize_value(value: Any, key_name: str = "") -> Any:
    """Recursively sanitize inputs so secrets are never written to logs."""
    lowered_key = key_name.lower()
    if any(part in lowered_key for part in _SENSITIVE_KEY_PARTS):
        return "[REDACTED]"

    if isinstance(value, dict):
        return {str(k): sanitize_value(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _redact_string(str(value))


def _summarize_result(result: Any) -> tuple[str, str, str | None]:
    """Extract (status, result_summary, error) from a tool return value."""
    if isinstance(result, dict):
        status = str(result.get("status", "success"))
        error = result.get("error")
        if error is not None:
            error = _redact_string(str(error))

        if status == "error":
            return "error", error or "Tool returned an error", error

        if "results" in result and isinstance(result["results"], list):
            return "success", f"Returned {len(result['results'])} result(s)", None
        if "content" in result and isinstance(result["content"], str):
            return "success", f"Extracted {len(result['content'])} character(s)", None
        return "success", "Completed successfully", None

    return "success", _redact_string(str(result))[:200], None


def write_log_entry(entry: dict[str, Any], log_file: Path | None = None) -> None:
    """Append a single JSON record to the tool call log file."""
    target = log_file or config.TOOL_LOG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_tool_logs(log_file: Path | None = None) -> list[dict[str, Any]]:
    """Read all logged tool-call records from the JSONL file."""
    target = log_file or config.TOOL_LOG_FILE
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def log_tool_call(
    tool_name: str | None = None,
    log_file: Path | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that logs every tool invocation to console and logs/tool_calls.jsonl."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = tool_name or func.__name__
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            raw_inputs = dict(bound.arguments)
            agent_name = str(raw_inputs.get("agent_name", "system"))
            sanitized_inputs = sanitize_value(raw_inputs)

            start = time.perf_counter()
            timestamp_utc = datetime.now(timezone.utc).isoformat()

            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - start) * 1000, 2)
                error_msg = _redact_string(f"{type(exc).__name__}: {exc}")
                entry = {
                    "timestamp_utc": timestamp_utc,
                    "agent": agent_name,
                    "tool_name": resolved_name,
                    "inputs": sanitized_inputs,
                    "status": "error",
                    "duration_ms": duration_ms,
                    "result_summary": error_msg,
                    "error": error_msg,
                }
                write_log_entry(entry, log_file=log_file)
                print(f"[TOOL ERROR] {resolved_name} ({duration_ms} ms): {error_msg}")
                raise

            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            status, summary, error_msg = _summarize_result(result)
            entry = {
                "timestamp_utc": timestamp_utc,
                "agent": agent_name,
                "tool_name": resolved_name,
                "inputs": sanitized_inputs,
                "status": status,
                "duration_ms": duration_ms,
                "result_summary": summary,
            }
            if error_msg:
                entry["error"] = error_msg

            write_log_entry(entry, log_file=log_file)
            label = "TOOL OK" if status == "success" else "TOOL ERROR"
            print(f"[{label}] {resolved_name} ({duration_ms} ms): {summary}")
            return result

        return wrapper

    return decorator
