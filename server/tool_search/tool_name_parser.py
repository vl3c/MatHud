"""Reads the tool names out of a model's reply to a tool search."""

from __future__ import annotations

import json
import logging
from typing import Any, List

_logger = logging.getLogger("mathud")


def parse_tool_names(content: str) -> List[str]:
    """The tool names in a reply: a JSON array, or an object with a "tools" array, alone, in a
    markdown code block, or somewhere in the text."""
    content = _code_block_content(content.strip())
    for candidate in (content, _between(content, "[", "]"), _between(content, "{", "}")):
        names = _names_in_json(candidate)
        if names:
            return names
    _logger.warning(f"Could not parse tool names from: {content[:100]}")
    return []


def _code_block_content(content: str) -> str:
    """The first JSON array or object among the markdown code blocks, or the content itself."""
    if "```" not in content:
        return content
    for part in content.split("```"):
        part = part.strip()
        if part.startswith("json"):
            part = part[4:].strip()
        if part.startswith(("[", "{")):
            return part
    return content


def _between(content: str, opening: str, closing: str) -> str:
    """The text from the first opening bracket to the last closing one ("" without both)."""
    start, end = content.find(opening), content.rfind(closing)
    return content[start : end + 1] if 0 <= start < end else ""


def _names_in_json(text: str) -> List[str]:
    """The names in a JSON text ([] when it is not JSON)."""
    try:
        return names_in(json.loads(text))
    except json.JSONDecodeError:
        return []


def names_in(parsed: Any) -> List[str]:
    """The strings of a list, or of an object's "tools" list."""
    if isinstance(parsed, dict):
        parsed = parsed.get("tools")
    return [item for item in parsed if isinstance(item, str)] if isinstance(parsed, list) else []
