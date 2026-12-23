"""The history and the tools in the form the OpenAI Responses API takes them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, List, Tuple

from server.conversation.conversation import TOOL_RESULT_PLACEHOLDER
from server.conversation.history_cleanup import MessageDict
from server.functions_definitions import FunctionDefinition


def responses_tools(tools: Sequence[FunctionDefinition]) -> List[Dict[str, Any]]:
    """Convert Chat Completions tool format to Responses API format.

    Chat Completions: {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
    Responses API: {"type": "function", "name": ..., "description": ..., "parameters": ...}
    """
    converted: List[Dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "function":
            function = tool.get("function", {})
            converted.append(
                {
                    "type": "function",
                    "name": function.get("name", ""),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                }
            )
    return converted


def responses_input(messages: Sequence[MessageDict]) -> List[Dict[str, Any]]:
    """Convert chat messages to Responses API input.

    The Responses API doesn't support tool_calls in input messages, so tool calls and
    their results become a pair of assistant and user messages, after any text the
    model wrote with the calls. Calls without any result yet are left out.
    """
    converted: List[Dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role = message.get("role", "user")
        index += 1
        if role == "assistant" and message.get("tool_calls"):
            results, index = _tool_results_from(messages, index)
            if message.get("content"):
                converted.append({"role": "assistant", "content": message["content"]})
            if results:
                converted.append(_described_tool_calls(message["tool_calls"]))
                converted.append({"role": "user", "content": "Function results: " + " | ".join(results)})
        elif role == "developer":
            converted.append({"role": "system", "content": message.get("content", "")})
        elif role != "tool":  # tool messages were read with the calls they answer
            converted.append({"role": role, "content": responses_content(message.get("content", ""))})
    return converted


def _tool_results_from(messages: Sequence[MessageDict], start: int) -> Tuple[List[str], int]:
    """The results in the run of tool messages from ``start``, and the index after that run."""
    results: List[str] = []
    index = start
    while index < len(messages) and messages[index].get("role") == "tool":
        content = messages[index].get("content", "")
        if content and content != TOOL_RESULT_PLACEHOLDER:
            results.append(content)
        index += 1
    return results, index


def _described_tool_calls(tool_calls: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """An assistant message describing the tool calls made."""
    descriptions = []
    for call in tool_calls:
        function = call.get("function", {})
        descriptions.append(f"Called {function.get('name', 'unknown')} with {function.get('arguments', '{}')}")
    return {"role": "assistant", "content": "I called the following functions: " + "; ".join(descriptions)}


def responses_content(content: Any) -> Any:
    """Convert Chat Completions content format to Responses API format.

    Chat Completions uses: {"type": "text", "text": ...}, {"type": "image_url", "image_url": {...}}
    Responses API uses: {"type": "input_text", "text": ...}, {"type": "input_image", "image_url": ...}
    """
    return [_responses_part(part) for part in content] if isinstance(content, list) else content


def _responses_part(part: Any) -> Any:
    part_type = part.get("type", "") if isinstance(part, dict) else ""
    if part_type == "text":
        return {"type": "input_text", "text": part.get("text", "")}
    if part_type == "image_url":
        image_url = part.get("image_url", {})
        url = image_url.get("url", "") if isinstance(image_url, dict) else ""
        return {"type": "input_image", "image_url": url}
    return part
