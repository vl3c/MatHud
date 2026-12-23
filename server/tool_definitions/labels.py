"""Tools for text labels."""

from __future__ import annotations

from typing import Any, Dict, List

from importlib import import_module

from server.mirror_client_modules import SERVER_CONSTANTS_MODULE, ensure_client_constants_available

ensure_client_constants_available()
_client_constants = import_module(SERVER_CONSTANTS_MODULE)

_LABEL_TEXT_MAX_LENGTH: int = _client_constants.label_text_max_length
_LABEL_LINE_WRAP_THRESHOLD: int = _client_constants.label_line_wrap_threshold

LABEL_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_label",
            "description": (
                "Creates a text label anchored at a math-space coordinate "
                f"(max {_LABEL_TEXT_MAX_LENGTH} chars, wraps every {_LABEL_LINE_WRAP_THRESHOLD} chars)"
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Math-space X coordinate for the label anchor"},
                    "y": {"type": "number", "description": "Math-space Y coordinate for the label anchor"},
                    "text": {
                        "type": "string",
                        "description": "Label text content; lines wrap after 40 characters",
                        "maxLength": 160,
                    },
                    "name": {"type": ["string", "null"], "description": "Optional label name used for later updates"},
                    "color": {"type": ["string", "null"], "description": "Optional CSS color for the label text"},
                    "font_size": {"type": ["number", "null"], "description": "Optional font size in pixels"},
                    "rotation_degrees": {
                        "type": ["number", "null"],
                        "description": "Optional angle in degrees to rotate the label text",
                    },
                },
                "required": [
                    "x",
                    "y",
                    "text",
                    "name",
                    "color",
                    "font_size",
                    "rotation_degrees",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_label",
            "description": "Deletes an existing label by name",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Name of the label to delete"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_label",
            "description": "Updates editable properties of an existing label (text, color, position, font size, rotation). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the label to edit"},
                    "new_text": {"type": ["string", "null"], "description": "Optional replacement text for the label"},
                    "new_x": {"type": ["number", "null"], "description": "Optional new x-coordinate (requires new_y)"},
                    "new_y": {"type": ["number", "null"], "description": "Optional new y-coordinate (requires new_x)"},
                    "new_color": {"type": ["string", "null"], "description": "Optional new text color"},
                    "new_font_size": {
                        "type": ["number", "null"],
                        "description": "Optional new font size in math-space units",
                    },
                    "new_rotation_degrees": {
                        "type": ["number", "null"],
                        "description": "Optional rotation angle in degrees",
                    },
                },
                "required": [
                    "name",
                    "new_text",
                    "new_x",
                    "new_y",
                    "new_color",
                    "new_font_size",
                    "new_rotation_degrees",
                ],
                "additionalProperties": False,
            },
        },
    },
]
