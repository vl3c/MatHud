"""Writing tool results into the conversation: each call's result, then what the batch changed on the canvas."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from server.canvas_state_formatter import render_state, render_update
from server.canvas_view_note import view_note
from server.conversation.canvas_settings import CanvasSettings
from server.conversation.conversation import TOOL_RESULT_PLACEHOLDER, Conversation
from server.conversation.history_cleanup import MessageDict

_logger = logging.getLogger("mathud")


class ToolResultWriter:
    """Answers the tool calls of a conversation's latest reply."""

    def __init__(self, conversation: Conversation, canvas_settings: CanvasSettings) -> None:
        self._conversation = conversation
        self._canvas_settings = canvas_settings

    def apply(self, prompt_json: Dict[str, Any]) -> None:
        """Answer the pending tool calls from a tool-results prompt, then report canvas changes."""
        self.write(prompt_json["tool_call_results"])
        self._append_canvas_changes(prompt_json.get("canvas_state"))

    def write(self, tool_call_results: str) -> None:
        """Update placeholder tool messages with actual results from the client.

        Accepts either a list of per-call entries
        (``[{"tool_call_id": ..., "result": {...}}, ...]`` in call order) or the
        legacy single dict of all results.
        """
        try:
            results = json.loads(tool_call_results)
        except (json.JSONDecodeError, TypeError):
            return

        if isinstance(results, list):
            self._write_per_call(results)
        elif isinstance(results, dict):
            self._write_combined(results)

    def write_for_call(self, tool_call_id: Optional[str], content: str) -> bool:
        """Fill the pending placeholder for one tool call id. Returns True if one was updated."""
        if not tool_call_id:
            return False
        for message in self._awaiting():
            if message.get("tool_call_id") == tool_call_id:
                message["content"] = content
                return True
        return False

    def write_at(self, position: int, call_count: int, content: str) -> bool:
        """Fill the placeholder of the call at ``position`` of the latest batch of ``call_count`` calls.

        For calls without an id: only applies when the pending tool messages line up
        one-to-one with the batch. Returns True if a placeholder was updated.
        """
        pending = self._conversation.pending_tool_messages()
        if len(pending) != call_count or not 0 <= position < call_count:
            return False
        message = pending[position]
        if message.get("content") != TOOL_RESULT_PLACEHOLDER:
            return False
        message["content"] = content
        return True

    def _awaiting(self) -> List[MessageDict]:
        """The tool messages of the latest batch that have no result yet."""
        return [m for m in self._conversation.pending_tool_messages() if m.get("content") == TOOL_RESULT_PLACEHOLDER]

    def _write_per_call(self, entries: List[Any]) -> None:
        """Write each per-call result into its own tool message, matched by id then by order.

        Only entries without an id fall back to call order; an entry whose id matches
        no awaiting call (e.g. one already answered) is ignored rather than guessed.
        """
        awaiting = self._awaiting()
        unmatched: List[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            content = self._format(entry.get("result"))
            tool_call_id = entry.get("tool_call_id")
            if not tool_call_id:
                unmatched.append(content)
                continue
            target = next((m for m in awaiting if m.get("tool_call_id") == tool_call_id), None)
            if target is None:
                _logger.warning("Ignoring a result for unknown tool call id %r", tool_call_id)
                continue
            target["content"] = content
            awaiting.remove(target)

        # Entries without a usable id fall back to call order.
        for message, content in zip(list(awaiting), unmatched):
            message["content"] = content
            awaiting.remove(message)

        for message in awaiting:
            message["content"] = "Error: no result was returned for this tool call."

    def _write_combined(self, results: Dict[str, Any]) -> None:
        """Write a legacy combined results dict into the last tool message still awaiting a result.

        Messages already answered (e.g. with a dropped-call error) keep their content.
        """
        awaiting = self._awaiting()
        if not awaiting:
            return
        awaiting[-1]["content"] = self._format(results)
        for message in awaiting[:-1]:
            message["content"] = "See the combined results in the last tool message of this turn."

    def _format(self, result: Any) -> str:
        """Return the tool message content for one result (a ``{result_key: value}`` dict).

        get_current_canvas_state values (``{"type": "canvas_state", "value": state}``)
        are rendered in the configured canvas format; a result holding only such a
        state becomes that text. The client has already applied the call's filters.
        Objects beyond the token budget are listed as omitted with a note to request
        them by name.
        """
        canvas_format = self._canvas_settings.format
        if canvas_format == "json" or not isinstance(result, dict):
            return json.dumps(result)
        budget = self._canvas_settings.tool_result_budget_tokens
        rendered = {
            key: render_state(value["value"], canvas_format, budget) if _is_canvas_state_result(value) else value
            for key, value in result.items()
        }
        if len(result) == 1 and _is_canvas_state_result(next(iter(result.values()))):
            return str(next(iter(rendered.values())))
        return json.dumps(rendered)

    def _append_canvas_changes(self, canvas_state: Any) -> None:
        """Append what the tool batch changed on the canvas to the batch's last tool message.

        Runs after every result of the batch has been written, so matching results
        to tool-call ids is unaffected. Nothing is added when the canvas did not
        change; the json canvas format gets only a view note, when there is one.
        """
        if not isinstance(canvas_state, dict):
            return
        pending = self._conversation.pending_tool_messages()
        if not pending or pending[-1].get("content") == TOOL_RESULT_PLACEHOLDER:
            return
        previous = self._conversation.last_canvas_state
        self._conversation.last_canvas_state = canvas_state
        note: Optional[str] = view_note(previous, canvas_state)
        if self._batch_brings_back_earlier_work(len(pending)):
            note = None
        canvas_format = self._canvas_settings.format
        if canvas_format == "json":
            update = note or ""
        else:
            update = render_update(previous, canvas_state, canvas_format, self._canvas_settings.budget_tokens, note)
        if update:
            pending[-1]["content"] = f"{pending[-1]['content']}\n{update}"

    def _batch_brings_back_earlier_work(self, pending_count: int) -> bool:
        """True when the batch answered by the pending tool messages drew nothing new.

        It loaded a workspace, which opens with the view the user saved, or only stepped through the history.
        """
        messages = self._conversation.messages
        index = len(messages) - pending_count - 1
        calls = messages[index].get("tool_calls") if index >= 0 else None
        if not isinstance(calls, list) or not calls:
            return False
        names = []
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
            name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
            names.append(name)
        return "load_workspace" in names or all(name in ("undo", "redo") for name in names)


def _is_canvas_state_result(value: Any) -> bool:
    """True for a get_current_canvas_state result value: ``{"type": "canvas_state", "value": {...}}``."""
    return isinstance(value, dict) and value.get("type") == "canvas_state" and isinstance(value.get("value"), dict)
