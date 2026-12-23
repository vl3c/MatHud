"""Tools for points, segments and vectors."""

from __future__ import annotations

from typing import Any, Dict, List

POINT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_point",
            "description": "Creates and draws a point at the given coordinates. Point names are one capital letter with optional primes (A, B'). If a name is provided, the first available letter from that name is used; the result names the point actually created.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {
                        "type": ["number", "string"],
                        "description": "The X coordinate: a number, or an expression in parameters made with set_parameter, such as a or 2*a + 1, without quote marks (the point then follows them)",
                    },
                    "y": {
                        "type": ["number", "string"],
                        "description": "The Y coordinate: a number, or an expression in parameters, such as a^2, without quote marks",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the point"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the point. If provided, the first available letter from this name will be used.",
                    },
                },
                "required": ["x", "y", "color", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_point",
            "description": "Deletes the point with the given coordinates and the figures built on it.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "The X coordinate of the point"},
                    "y": {"type": "number", "description": "The Y coordinate of the point"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "The point's name, e.g. H. Needed when several points are at these coordinates; null otherwise.",
                    },
                },
                "required": ["x", "y", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_point",
            "description": "Updates the name, color, or position of a solitary point without recreating it. Provide at least one property to change. Objects constructed from the point follow by themselves.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "point_name": {"type": "string", "description": "Existing name of the point to edit"},
                    "new_name": {"type": ["string", "null"], "description": "Optional new name for the point"},
                    "new_x": {
                        "type": ["number", "string", "null"],
                        "description": "Optional new x-coordinate (requires new_y): a number, which makes the point free, or an expression in parameters such as a, without quote marks",
                    },
                    "new_y": {
                        "type": ["number", "string", "null"],
                        "description": "Optional new y-coordinate (requires new_x): a number, or an expression in parameters such as a^2, without quote marks",
                    },
                    "new_color": {
                        "type": ["string", "null"],
                        "description": "Optional new display color for the point",
                    },
                },
                "required": ["point_name", "new_name", "new_x", "new_y", "new_color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_segment",
            "description": "Creates and draws a segment at the given coordinates for two points. If a name is provided, the first two available letters from that name will be used to name the endpoints.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x1": {"type": "number", "description": "The X coordinate of the first point"},
                    "y1": {"type": "number", "description": "The Y coordinate of the first point"},
                    "x2": {"type": "number", "description": "The X coordinate of the second point"},
                    "y2": {"type": "number", "description": "The Y coordinate of the second point"},
                    "color": {"type": ["string", "null"], "description": "Optional color for the segment"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the segment. If provided, the first two available letters will be used to name the endpoints.",
                    },
                    "label_text": {
                        "type": ["string", "null"],
                        "description": "Optional text for the segment-owned label (default empty)",
                    },
                    "label_visible": {
                        "type": ["boolean", "null"],
                        "description": "Whether to display the segment-owned label (default false)",
                    },
                },
                "required": ["x1", "y1", "x2", "y2", "color", "name", "label_text", "label_visible"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_segment",
            "description": "Deletes the segment found at the given coordinates for two points. If only a name is given, search for appropriate point coordinates in the canvas state.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x1": {"type": "number", "description": "The X coordinate of the first point"},
                    "y1": {"type": "number", "description": "The Y coordinate of the first point"},
                    "x2": {"type": "number", "description": "The X coordinate of the second point"},
                    "y2": {"type": "number", "description": "The Y coordinate of the second point"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "The segment's name, e.g. CH. Needed when several segments are at these coordinates; null otherwise.",
                    },
                },
                "required": ["x1", "y1", "x2", "y2", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_segment",
            "description": "Updates editable properties of an existing segment (color, label text, or label visibility). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the segment to edit"},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the segment"},
                    "new_label_text": {
                        "type": ["string", "null"],
                        "description": "Optional new text for the segment-owned label",
                    },
                    "new_label_visible": {
                        "type": ["boolean", "null"],
                        "description": "Optional visibility flag for the segment-owned label",
                    },
                },
                "required": ["name", "new_color", "new_label_text", "new_label_visible"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_vector",
            "description": "Creates and draws a vector at the given coordinates for two points called origin and tip. If a name is provided, the first two available letters will be used to name the origin and tip points.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_x": {"type": "number", "description": "The X coordinate of the origin point"},
                    "origin_y": {"type": "number", "description": "The Y coordinate of the origin point"},
                    "tip_x": {"type": "number", "description": "The X coordinate of the tip point"},
                    "tip_y": {"type": "number", "description": "The Y coordinate of the tip point"},
                    "color": {"type": ["string", "null"], "description": "Optional color for the vector"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the vector. If provided, the first two available letters will be used to name the origin and tip points.",
                    },
                },
                "required": ["origin_x", "origin_y", "tip_x", "tip_y", "color", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_vector",
            "description": "Deletes the vector found at the given coordinates for two points called origin and tip. If only a name is given, search for appropriate point coordinates in the canvas state. A segment with the same endpoints is a separate object and stays.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_x": {
                        "type": "number",
                        "description": "The X coordinate of the origin point",
                    },
                    "origin_y": {
                        "type": "number",
                        "description": "The Y coordinate of the origin point",
                    },
                    "tip_x": {
                        "type": "number",
                        "description": "The X coordinate of the tip point",
                    },
                    "tip_y": {
                        "type": "number",
                        "description": "The Y coordinate of the tip point",
                    },
                },
                "required": ["origin_x", "origin_y", "tip_x", "tip_y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_vector",
            "description": "Updates editable properties of an existing vector (currently just color). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the vector to edit"},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the vector"},
                },
                "required": ["name", "new_color"],
                "additionalProperties": False,
            },
        },
    },
]
