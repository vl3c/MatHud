"""Tools that act on the canvas as a whole: reset, clear, zoom, undo, redo, its state, and the test run."""

from __future__ import annotations

from typing import Any, Dict, List

CANVAS_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "reset_canvas",
            "description": "Resets the canvas zoom and offset to the starting view: at least -10 to 10 on both axes, centered on the origin",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_canvas",
            "description": "Clears the canvas by deleting everything drawn and all sliders. Datasets (tables of data) stay; delete them with delete_object.",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "zoom",
            "description": "Centers viewport on (center_x, center_y). The range_val specifies half-width (if range_axis='x') or half-height (if range_axis='y'); the other axis scales with canvas aspect ratio. Example: 'zoom x in range +-2, y around 10' uses center_x=0, center_y=10, range_val=2, range_axis='x'. Undo restores the previous view.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "center_x": {"type": "number", "description": "X coordinate to center on"},
                    "center_y": {"type": "number", "description": "Y coordinate to center on"},
                    "range_val": {
                        "type": "number",
                        "description": "Half-size for the specified axis (shows center +/- this value)",
                    },
                    "range_axis": {
                        "type": "string",
                        "enum": ["x", "y"],
                        "description": "Which axis range applies to; other axis scales with aspect ratio",
                    },
                },
                "required": ["center_x", "center_y", "range_val", "range_axis"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "undo",
            "description": "Undoes the last action on the canvas, including zoom, coordinate-system and grid changes",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "redo",
            "description": "Redoes the last action on the canvas",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_canvas_state",
            "description": "Returns the current canvas state (drawables, viewport, computations) without modifying the canvas, in the same format as the canvas sent with user messages but never shortened. Optional filters can narrow by drawable collections or object names, e.g. to see objects the user-message canvas listed as omitted.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "drawable_types": {
                        "type": ["array", "null"],
                        "description": "Optional drawable collection filters (e.g. ['Points','Segments','Circles']). Case-insensitive; singular or plural accepted.",
                        "items": {"type": "string"},
                    },
                    "object_names": {
                        "type": ["array", "null"],
                        "description": "Optional object-name filters across drawable collections (e.g. ['A','B','f']).",
                        "items": {"type": "string"},
                    },
                    "include_computations": {
                        "type": ["boolean", "null"],
                        "description": "Whether to include the computations list in the returned state. Defaults to true.",
                    },
                },
                "required": ["drawable_types", "object_names", "include_computations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Runs the test suite for the canvas",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
]
