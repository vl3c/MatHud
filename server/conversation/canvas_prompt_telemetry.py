"""Optional log lines comparing the size of the prompt the browser sent with what the model gets."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

from server.canvas_state_formatter import CanvasFormat
from server.conversation.history_cleanup import MessageContent
from server.conversation.json_canvas_prompt import canvas_summary_mode
from server.token_estimation import estimate_tokens_from_bytes

_logger = logging.getLogger("mathud")

CANVAS_SUMMARY_TELEMETRY_ENV = "AI_CANVAS_SUMMARY_TELEMETRY"


def is_telemetry_enabled() -> bool:
    raw = os.getenv(CANVAS_SUMMARY_TELEMETRY_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def log_canvas_prompt_telemetry(
    *,
    canvas_format: CanvasFormat,
    full_prompt: str,
    normalized_prompt: str,
    normalized_prompt_json: Optional[Dict[str, Any]],
    output_content: MessageContent,
    elapsed_ms: float,
    summary_metrics: Optional[Dict[str, Any]] = None,
    prompt_kind: str,
) -> None:
    """Log one ``canvas_prompt_telemetry {...}`` JSON line for a user message."""
    full_prompt_bytes = len(full_prompt.encode("utf-8"))
    normalized_prompt_bytes = len(normalized_prompt.encode("utf-8"))
    output_payload_bytes = _content_bytes(output_content, default=normalized_prompt_bytes)
    reduction_pct = 0.0
    if full_prompt_bytes > 0:
        reduction_pct = round((1.0 - (output_payload_bytes / float(full_prompt_bytes))) * 100.0, 2)

    mode = canvas_summary_mode()
    telemetry_payload: Dict[str, Any] = {
        "canvas_format": canvas_format,
        "mode": mode,
        "prompt_kind": prompt_kind,
        "normalize_elapsed_ms": round(elapsed_ms, 2),
        "input_bytes": full_prompt_bytes,
        "normalized_prompt_bytes": normalized_prompt_bytes,
        "output_payload_bytes": output_payload_bytes,
        "input_estimated_tokens": estimate_tokens_from_bytes(full_prompt_bytes),
        "normalized_prompt_estimated_tokens": estimate_tokens_from_bytes(normalized_prompt_bytes),
        "output_payload_estimated_tokens": estimate_tokens_from_bytes(output_payload_bytes),
        "reduction_pct": reduction_pct,
        "includes_full_state": _includes_full_state(normalized_prompt_json, mode),
    }
    if summary_metrics is not None:
        telemetry_payload["summary_metrics"] = summary_metrics

    _logger.info("canvas_prompt_telemetry %s", json.dumps(telemetry_payload, sort_keys=True))


def _content_bytes(content: MessageContent, default: int) -> int:
    """The size of a message's content, ``default`` when it cannot be written as JSON."""
    if isinstance(content, str):
        return len(content.encode("utf-8"))
    try:
        return len(json.dumps(content, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return default


def _includes_full_state(prompt_json: Optional[Dict[str, Any]], mode: str) -> Optional[bool]:
    """Whether the prompt JSON holds the whole canvas state; None when that is not known."""
    if prompt_json is None:
        return None
    summary = prompt_json.get("canvas_state_summary")
    if isinstance(summary, dict):
        includes_full_state = summary.get("includes_full_state")
        return includes_full_state if isinstance(includes_full_state, bool) else None
    if mode == "hybrid" and isinstance(prompt_json.get("canvas_state"), dict):
        return True
    return None
