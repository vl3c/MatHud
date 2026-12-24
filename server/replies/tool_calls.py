"""The tool calls of a model's reply: collected from a stream, stored in the history, sent to the client.

In between, a call is ``{"id": ..., "function": {"name": ..., "arguments": <JSON text>}}``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from server.conversation.history_cleanup import MessageDict

_logger = logging.getLogger("mathud")

ToolCall = Dict[str, Any]


class ToolCallAccumulator:
    """Puts together tool calls that arrive in fragments, each naming the index of its call."""

    def __init__(self) -> None:
        self._calls: Dict[int, ToolCall] = {}

    def add(
        self, index: int, call_id: Optional[str] = None, name: Optional[str] = None, arguments: Optional[str] = None
    ) -> None:
        """Merge a fragment into call ``index``: arguments are appended, the other fields replaced when given."""
        call = self._calls.setdefault(index, {"id": None, "function": {"name": "", "arguments": ""}})
        if call_id:
            call["id"] = call_id
        if name:
            call["function"]["name"] = name
        if arguments:
            call["function"]["arguments"] += arguments

    def add_chat_deltas(self, deltas: Iterable[Any]) -> None:
        """Merge the ``tool_calls`` of a Chat Completions stream delta (objects or dicts, malformed ones skipped)."""
        for delta in deltas:
            function = _read(delta, "function")
            call_id = _text(_read(delta, "id"))
            if function is None and call_id is None:
                continue
            index = _read(delta, "index")
            self.add(
                index if isinstance(index, int) else 0,
                call_id=call_id,
                name=_text(_read(function, "name")),
                arguments=_text(_read(function, "arguments")),
            )

    def add_if_missing(self, index: int, call_id: Optional[str], name: Optional[str], arguments: Optional[str]) -> None:
        """Add a finished call unless fragments of call ``index`` arrived already."""
        if index not in self._calls:
            self.add(index, call_id, name, arguments)

    def discard(self, index: int) -> None:
        self._calls.pop(index, None)

    def latest_name(self) -> str:
        """The tool of the call that is being written, "" before its name has arrived."""
        return str(self._calls[max(self._calls)]["function"]["name"] or "") if self._calls else ""

    def calls(self) -> List[ToolCall]:
        """The calls so far, in order of their index."""
        return [self._calls[index] for index in sorted(self._calls)]


def tool_calls_of_message(raw_tool_calls: Optional[Iterable[Any]]) -> List[ToolCall]:
    """The tool calls of a whole (not streamed) Chat Completions message."""
    return [
        {
            "id": _read(call, "id"),
            "function": {
                "name": _read(_read(call, "function"), "name"),
                "arguments": _read(_read(call, "function"), "arguments"),
            },
        }
        for call in raw_tool_calls or []
    ]


def with_ids(tool_calls: List[ToolCall]) -> List[ToolCall]:
    """The calls with an id for each: some local servers send none, and results are matched to calls by id."""
    return [{**call, "id": call.get("id") or f"call_{index}"} for index, call in enumerate(tool_calls)]


def assistant_message(content: Optional[str], tool_calls: List[ToolCall]) -> MessageDict:
    """The history's message for a reply; null content is only valid alongside tool calls."""
    message: MessageDict = {"role": "assistant", "content": content if tool_calls else content or ""}
    if tool_calls:
        message["tool_calls"] = [
            {"id": call.get("id"), "type": "function", "function": dict(call["function"])} for call in tool_calls
        ]
    return message


def chat_choice(text: str, tool_calls: List[ToolCall], finish_reason: str) -> SimpleNamespace:
    """A whole reply in the shape of a Chat Completions choice."""
    calls = [
        SimpleNamespace(
            id=call["id"],
            function=SimpleNamespace(name=call["function"]["name"], arguments=call["function"]["arguments"]),
        )
        for call in tool_calls
    ]
    return SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=calls or None), finish_reason=finish_reason)


def tool_calls_for_client(tool_calls: List[ToolCall]) -> List[Dict[str, Any]]:
    """The calls as the client gets them, with their arguments read (unreadable ones become {})."""
    return [
        {
            "id": call.get("id"),
            "function_name": call["function"].get("name") or "",
            "arguments": _parsed_arguments(call["function"].get("arguments")),
        }
        for call in tool_calls
    ]


def _parsed_arguments(arguments: Optional[str]) -> Dict[str, Any]:
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        parsed = None
    if not isinstance(parsed, dict):
        _logger.error("Tool call arguments are not a JSON object: %.200s", arguments)
        return {}
    return parsed


def _read(source: Any, name: str) -> Any:
    return source.get(name) if isinstance(source, dict) else getattr(source, name, None)


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None
