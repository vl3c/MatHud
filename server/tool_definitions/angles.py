"""Tools for angles."""

from __future__ import annotations

from typing import Any, Dict, List

ANGLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_angle",
            "description": "Creates and draws an angle defined by three points. The first point (vx, vy) is the common vertex, and the other two points (p1x, p1y and p2x, p2y) define the angle's arms. For example, in an angle ABC, (vx, vy) would be the coordinates of point B. The angle's visual representation (arc and degree value) will be drawn. Segments forming the angle will be created if they don't exist.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "vx": {
                        "type": "number",
                        "description": "The X coordinate of the common vertex point (e.g., point B in an angle ABC).",
                    },
                    "vy": {
                        "type": "number",
                        "description": "The Y coordinate of the common vertex point (e.g., point B in an angle ABC).",
                    },
                    "p1x": {"type": "number", "description": "The X coordinate of the first arm point."},
                    "p1y": {"type": "number", "description": "The Y coordinate of the first arm point."},
                    "p2x": {"type": "number", "description": "The X coordinate of the second arm point."},
                    "p2y": {"type": "number", "description": "The Y coordinate of the second arm point."},
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the angle's arc and text. Defaults to the canvas default color.",
                    },
                    "angle_name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the angle. If not provided, a name might be generated (e.g., 'angle_ABC').",
                    },
                    "is_reflex": {
                        "type": ["boolean", "null"],
                        "description": "Optional. If true, the reflex angle will be created. Defaults to false (smallest angle).",
                    },
                },
                "required": ["vx", "vy", "p1x", "p1y", "p2x", "p2y", "color", "angle_name", "is_reflex"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_angle",
            "description": "Removes an angle by its name, with its arm segments unless another polygon, angle, graph or other object still uses them. Points stay.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the angle to remove (e.g., 'angle_ABC')."}
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_angle",
            "description": "Updates editable properties of an existing angle (currently just its color).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the angle to update."},
                    "new_color": {
                        "type": ["string", "null"],
                        "description": "The new color for the angle. Provide null to leave unchanged.",
                    },
                },
                "required": ["name", "new_color"],
                "additionalProperties": False,
            },
        },
    },
]
