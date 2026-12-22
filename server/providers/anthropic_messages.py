"""The history and the tools in the form Anthropic's Messages API takes them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Dict, List, Optional

from server.conversation.history_cleanup import MessageDict
from server.functions_definitions import FunctionDefinition


def anthropic_tools(tools: Sequence[FunctionDefinition]) -> List[Dict[str, Any]]:
    """Convert OpenAI-style tools to Anthropic format.

    OpenAI: {"type": "function", "function": {"name": "x", "parameters": {...}}}
    Anthropic: {"name": "x", "input_schema": {...}}
    """
    functions = [tool.get("function", {}) for tool in tools if isinstance(tool, dict)]
    return [
        {
            "name": function.get("name", ""),
            "description": function.get("description", ""),
            "input_schema": function.get("parameters", {"type": "object", "properties": {}}),
        }
        for function in functions
        if isinstance(function, dict)
    ]


def anthropic_messages(messages: Sequence[MessageDict]) -> List[Dict[str, Any]]:
    """Convert OpenAI-style messages to Anthropic format.

    - user messages → user messages
    - assistant messages with tool_calls → assistant with tool_use content blocks
    - tool messages → user messages with tool_result content blocks
    - system messages are left out: the system prompt is a request parameter

    Thinking blocks are never stored, so they are never sent back. Claude Fable 5.1
    and Opus 5.5 bind them to the model and the conversation, and MatHud edits
    history between requests (canvas blocks and images are stripped, search mode
    swaps tools), so replaying them after such edits would be rejected.

    Assistant messages with no text and no tool calls (a thinking-only reply, for
    instance) are skipped: the API rejects empty assistant content. Consecutive
    user messages (this leaves, or a turn stopped before any text left) are sent
    as one turn.
    """
    converted: List[Dict[str, Any]] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        if role == "user":
            if isinstance(content, str):
                _append_user_turn(converted, content)
            elif isinstance(content, list):
                _append_user_turn(converted, _content_blocks(content))
        elif role == "assistant":
            turn_content = _assistant_content(content, message.get("tool_calls", []))
            if turn_content:
                converted.append({"role": "assistant", "content": turn_content})
        elif role == "tool":
            _append_tool_result(converted, message.get("tool_call_id", ""), content)
    return converted


def _assistant_content(text: Any, tool_calls: List[Any]) -> Any:
    """The reply's text, or its text and tool_use blocks when it made tool calls."""
    if not tool_calls:
        return text
    blocks: List[Dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    for call in tool_calls:
        if isinstance(call, dict):
            function = call.get("function", {})
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.get("id", ""),
                    "name": function.get("name", ""),
                    "input": _tool_input(function.get("arguments", "{}")),
                }
            )
    return blocks


def _tool_input(arguments: Any) -> Any:
    if not isinstance(arguments, str):
        return arguments
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return {}


def _append_tool_result(converted: List[Dict[str, Any]], tool_call_id: Any, content: Any) -> None:
    """Append a tool result, which Anthropic expects in the user turn after the calls."""
    result = {
        "type": "tool_result",
        "tool_use_id": tool_call_id,
        "content": content if isinstance(content, str) else json.dumps(content),
    }
    _append_user_turn(converted, [result])


def _append_user_turn(converted: List[Dict[str, Any]], content: Any) -> None:
    """Append a user turn, merged into the previous one when that is a user turn too.

    User and assistant turns must alternate. A turn stopped before any text (or a
    skipped empty reply) leaves its user message without an answer, so the next
    one follows it directly; both are sent as one turn, the history keeps both.
    """
    previous = converted[-1] if converted else None
    if previous is None or previous.get("role") != "user":
        converted.append({"role": "user", "content": content})
    else:
        previous["content"] = _as_blocks(previous.get("content", [])) + _as_blocks(content)


def _as_blocks(content: Any) -> List[Dict[str, Any]]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _content_blocks(parts: List[Any]) -> List[Dict[str, Any]]:
    """Convert OpenAI content parts to Anthropic blocks (parts of other kinds are left out)."""
    blocks: List[Dict[str, Any]] = []
    for part in parts:
        part_type = part.get("type", "") if isinstance(part, dict) else ""
        if part_type == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
        elif part_type == "image_url":
            image = _image_block(part.get("image_url", {}))
            if image is not None:
                blocks.append(image)
    return blocks


def _image_block(image_url: Any) -> Optional[Dict[str, Any]]:
    """The image of a data URL as a base64 block; None for any other URL."""
    url = image_url.get("url", "") if isinstance(image_url, dict) else ""
    header, comma, data = url.partition(",")
    if not (url.startswith("data:") and comma):
        return None
    media_type = header.replace("data:", "").replace(";base64", "")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
