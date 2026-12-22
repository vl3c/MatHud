"""The user message local models get: plain text, without the prompt JSON around it."""

from __future__ import annotations

from typing import Any, Dict, List

from server.conversation.prompt_json import parse_prompt_json
from server.conversation.user_message import UserMessageBuilder


class PlainTextMessageBuilder(UserMessageBuilder):
    """Builds the user's text preceded by the rendered <canvas> block.

    Local models work better with plain text than with the prompt JSON envelope.
    Images are not sent to them.
    """

    def build(self, full_prompt: str) -> str:
        """The plain text user message, or the prompt itself when it cannot be read."""
        prompt_json = parse_prompt_json(full_prompt)
        if prompt_json is None:
            return full_prompt
        if self._canvas_settings.format == "json":
            self.record_json_canvas(full_prompt)
            return _text_with_object_counts(prompt_json) or full_prompt
        return self.build_text(prompt_json) or full_prompt


def _text_with_object_counts(prompt_json: Dict[str, Any]) -> str:
    """json format: the user's text plus a "[Canvas: 3 Points, ...]" count line ("" without a text)."""
    user_message = prompt_json.get("user_message", "")
    if not user_message:
        return ""
    # Prefer server-normalized summary payload when available.
    summary = prompt_json.get("canvas_state_summary")
    counts = _object_counts(summary.get("state")) if isinstance(summary, dict) else []
    counts = counts or _object_counts(prompt_json.get("canvas_state"))
    return f"{user_message}\n[Canvas: {', '.join(counts)}]" if counts else str(user_message)


def _object_counts(state: Any) -> List[str]:
    """How many objects of each kind a canvas state lists, such as "3 Points"."""
    if not isinstance(state, dict):
        return []
    return [f"{len(items)} {key}" for key, items in state.items() if isinstance(items, list) and items]
