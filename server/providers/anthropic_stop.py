"""What to do with a Claude reply given the reason it stopped."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from server.replies.streamed_reply import ReplyOutcome

_logger = logging.getLogger("mathud")

# Stop reasons for a reply that ran out of room before it was finished.
TRUNCATION_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})

_PAUSE_NOTE = "The model paused before finishing its reply. Send a follow-up message to continue."


def resolve_stop(
    stop_reason: Optional[str],
    stop_details: Any,
    tool_calls: List[Dict[str, Any]],
    cut_off_tool_id: Optional[str],
    max_tokens: int,
    cut_off_known_unfinished: bool = True,
) -> ReplyOutcome:
    """Decide what to do with a reply given the API's ``stop_reason``.

    Args:
        stop_reason: The reply's stop reason, None when the stream did not report one.
        stop_details: The reply's ``stop_details`` (set on refusals).
        tool_calls: The reply's tool calls, as in server/replies/tool_calls.py.
        cut_off_tool_id: ID of the tool call in the reply's last content block, the one
            being written when a truncated reply stopped.
        max_tokens: The request's max_tokens, for the cut-off note.
        cut_off_known_unfinished: False when the reply cannot show whether the last
            tool call was finished (a non-streamed reply); the note then says it may be.
    """
    if stop_reason == "refusal":
        # A refusal can stop mid-reply, even mid tool call: run nothing and keep nothing.
        _logger.warning("[Anthropic API] Reply refused; stop_details=%s", stop_details)
        return ReplyOutcome("refusal", note=_refusal_note(stop_details), keep_text=False)
    if stop_reason == "pause_turn":
        # Only server tools pause a turn and MatHud uses none, so stop instead of resuming.
        _logger.warning("[Anthropic API] Reply paused (pause_turn); dropping %d tool call(s)", len(tool_calls))
        return ReplyOutcome("stop", note=_PAUSE_NOTE)
    if stop_reason in TRUNCATION_STOP_REASONS:
        return _resolve_truncation(stop_reason, tool_calls, cut_off_tool_id, max_tokens, cut_off_known_unfinished)
    return ReplyOutcome("tool_calls" if tool_calls else "stop", tool_calls)


def _resolve_truncation(
    stop_reason: str,
    tool_calls: List[Dict[str, Any]],
    cut_off_tool_id: Optional[str],
    max_tokens: int,
    cut_off_known_unfinished: bool = True,
) -> ReplyOutcome:
    """Keep only the tool calls the model finished before the reply was cut off.

    The call in the last content block was being written when the limit hit, so its
    arguments are incomplete (or empty) and it must not run. Finished calls still run
    and the tool loop continues; with none left, the turn ends as truncated ("length").
    """
    runnable = [call for call in tool_calls if call.get("id") != cut_off_tool_id and _has_complete_arguments(call)]
    dropped = len(tool_calls) - len(runnable)
    _logger.warning(
        "[Anthropic API] Reply cut off (%s); dropping %d unfinished tool call(s)",
        stop_reason,
        dropped,
    )
    if stop_reason == "model_context_window_exceeded":
        note = "The reply was cut off because the conversation filled the model's context window."
    else:
        note = f"The reply was cut off at the {max_tokens}-token output limit."
    if dropped and not cut_off_known_unfinished:
        note += " The last tool call may be unfinished, so it was not run."
    elif dropped == 1:
        note += " 1 unfinished tool call was not run."
    elif dropped > 1:
        note += f" {dropped} unfinished tool calls were not run."
    return ReplyOutcome("tool_calls" if runnable else "length", runnable, note)


def _has_complete_arguments(tool_call: Dict[str, Any]) -> bool:
    """Whether a tool call's arguments are a whole JSON object (empty means no arguments)."""
    function = tool_call.get("function")
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if isinstance(arguments, dict) or not arguments:
        return True
    try:
        return isinstance(json.loads(arguments), dict)
    except (TypeError, ValueError):
        return False


def _refusal_note(stop_details: Any) -> str:
    """User-facing explanation of a refusal, with its category and explanation when given."""
    category = _stop_detail(stop_details, "category")
    explanation = _stop_detail(stop_details, "explanation")
    note = "Claude declined to continue this request"
    note += f" (category: {category})." if category else "."
    return f"{note} {explanation}" if explanation else note


def _stop_detail(stop_details: Any, field: str) -> str:
    value = stop_details.get(field) if isinstance(stop_details, dict) else getattr(stop_details, field, None)
    return str(value) if value else ""
