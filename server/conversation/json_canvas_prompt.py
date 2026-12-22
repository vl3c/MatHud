"""The json canvas format: the prompt JSON is sent as it is, with a large canvas_state replaced by its summary."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

from server.canvas_state_summarizer import compare_canvas_states
from server.conversation.prompt_json import parse_prompt_json

CANVAS_SUMMARY_MODE_ENV = "AI_CANVAS_SUMMARY_MODE"
CANVAS_HYBRID_MAX_BYTES_ENV = "AI_CANVAS_HYBRID_FULL_MAX_BYTES"
DEFAULT_CANVAS_SUMMARY_MODE = "hybrid"
DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES = 6000


def summarize_canvas_state(full_prompt: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """The prompt with its canvas_state summarized when the summary mode asks for it.

    Also returns the summary's size metrics (telemetry only, never sent).
    """
    mode = canvas_summary_mode()
    if mode == "off":
        return full_prompt, None

    prompt_json = parse_prompt_json(full_prompt)
    canvas_state = prompt_json.get("canvas_state") if prompt_json is not None else None
    if prompt_json is None or not isinstance(canvas_state, dict):
        return full_prompt, None

    # Hybrid mode keeps small full states untouched, without running the summarizer.
    if mode == "hybrid" and 0 < _canvas_state_bytes(canvas_state) <= _hybrid_full_max_bytes():
        return full_prompt, None

    comparison = compare_canvas_states(canvas_state)
    metrics = comparison.get("metrics", {})
    prompt_json["canvas_state_summary"] = {
        "mode": mode,
        "includes_full_state": False,
        "state": comparison.get("summary", {}),
    }
    del prompt_json["canvas_state"]
    return json.dumps(prompt_json), metrics if isinstance(metrics, dict) else None


def canvas_summary_mode() -> str:
    """The mode from AI_CANVAS_SUMMARY_MODE: "off", "hybrid" (summarize large states) or "summary_only"."""
    raw_mode = os.getenv(CANVAS_SUMMARY_MODE_ENV, DEFAULT_CANVAS_SUMMARY_MODE).strip().lower()
    return raw_mode if raw_mode in ("off", "hybrid", "summary_only") else DEFAULT_CANVAS_SUMMARY_MODE


def _hybrid_full_max_bytes() -> int:
    raw_limit = os.getenv(CANVAS_HYBRID_MAX_BYTES_ENV, str(DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES))
    try:
        value = int(raw_limit)
    except ValueError:
        return DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES
    return value if value > 0 else DEFAULT_CANVAS_HYBRID_FULL_MAX_BYTES


def _canvas_state_bytes(canvas_state: Dict[str, Any]) -> int:
    """The state's size as compact JSON, 0 when it cannot be written as JSON."""
    try:
        return len(json.dumps(canvas_state, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    except (TypeError, ValueError):
        return 0
