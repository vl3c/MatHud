"""The tool that finds the other tools."""

from __future__ import annotations

from typing import Any, Dict, List

TOOL_SEARCH_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_tools",
            "description": "Find and load the tools for a task. When only a few tools are available (search-first mode), call this before any other tool: describe what you want to do and the most relevant tools are loaded for the rest of the conversation; the result lists their names. Calls to tools that were not loaded fail.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Description of what you want to accomplish (e.g., 'draw a triangle with vertices at specific coordinates', 'calculate the derivative of a function')",
                    },
                    "max_results": {
                        "type": ["integer", "null"],
                        "description": "Maximum number of tools to return (default: 5, max: 6)",
                    },
                },
                "required": ["query", "max_results"],
                "additionalProperties": False,
            },
        },
    },
]
