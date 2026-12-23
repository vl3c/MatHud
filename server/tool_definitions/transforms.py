"""Tools that translate, rotate, reflect, scale and shear objects."""

from __future__ import annotations

from typing import Any, Dict, List

TRANSFORM_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "translate_object",
            "description": "Moves/shifts/translates an existing drawable object or function by x and y offsets (dx, dy). A plot (bar chart or distribution) cannot be moved as a whole: plot it again at the new position. Objects constructed from the points it moves follow by themselves.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The exact name of the object to translate taken from the canvas state",
                    },
                    "x_offset": {
                        "type": "number",
                        "description": "The horizontal translation distance (positive moves right, negative moves left)",
                    },
                    "y_offset": {
                        "type": "number",
                        "description": "The vertical translation distance (positive moves up, negative moves down)",
                    },
                },
                "required": ["name", "x_offset", "y_offset"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_object",
            "description": "Rotates a segment, vector, polygon, ellipse, circle or point by the specified angle. By default rotates around the object's own center (segments, vectors, polygons and ellipses). When center_x and center_y are provided, rotates around that point (also points and circles). Functions, labels, angles, arcs, colored areas, graphs and plots cannot be rotated.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the object to rotate"},
                    "angle": {
                        "type": "number",
                        "description": "The angle in degrees to rotate the object (positive for counterclockwise)",
                    },
                    "center_x": {
                        "type": ["number", "null"],
                        "description": "X-coordinate of the rotation center. Must be provided together with center_y for rotation around an arbitrary point. Omit (null) to rotate around the object's own center.",
                    },
                    "center_y": {
                        "type": ["number", "null"],
                        "description": "Y-coordinate of the rotation center. Must be provided together with center_x for rotation around an arbitrary point. Omit (null) to rotate around the object's own center.",
                    },
                },
                "required": ["name", "angle", "center_x", "center_y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reflect_object",
            "description": "Reflects (mirrors) a drawable object across an axis or line. Supports x-axis, y-axis, an arbitrary line (ax + by + c = 0), or a named segment as the reflection axis.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the object to reflect"},
                    "axis": {
                        "type": "string",
                        "enum": ["x_axis", "y_axis", "line", "segment"],
                        "description": "The reflection axis type",
                    },
                    "line_a": {
                        "type": ["number", "null"],
                        "description": "Coefficient a in ax + by + c = 0 (required when axis is 'line')",
                    },
                    "line_b": {
                        "type": ["number", "null"],
                        "description": "Coefficient b in ax + by + c = 0 (required when axis is 'line')",
                    },
                    "line_c": {
                        "type": ["number", "null"],
                        "description": "Coefficient c in ax + by + c = 0 (required when axis is 'line')",
                    },
                    "segment_name": {
                        "type": ["string", "null"],
                        "description": "Name of a segment to use as the reflection axis (required when axis is 'segment')",
                    },
                },
                "required": ["name", "axis", "line_a", "line_b", "line_c", "segment_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scale_object",
            "description": "Scales (dilates) a drawable object by the specified factors from a center point. Use equal sx and sy for uniform scaling. Circles require uniform scaling (equal sx and sy); for non-uniform scaling, convert to an ellipse first.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the object to scale"},
                    "sx": {
                        "type": "number",
                        "description": "Horizontal scale factor (e.g. 2 to double width, 0.5 to halve)",
                    },
                    "sy": {
                        "type": "number",
                        "description": "Vertical scale factor (e.g. 2 to double height, 0.5 to halve)",
                    },
                    "cx": {"type": "number", "description": "X-coordinate of the scaling center"},
                    "cy": {"type": "number", "description": "Y-coordinate of the scaling center"},
                },
                "required": ["name", "sx", "sy", "cx", "cy"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shear_object",
            "description": "Shears a drawable object along the specified axis from a center point. Not supported for circles and ellipses.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the object to shear"},
                    "axis": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                        "description": "The shear direction",
                    },
                    "factor": {
                        "type": "number",
                        "description": "The shear factor (e.g. 0.5 shifts x by 0.5*dy for horizontal shear)",
                    },
                    "cx": {"type": "number", "description": "X-coordinate of the shear center"},
                    "cy": {"type": "number", "description": "Y-coordinate of the shear center"},
                },
                "required": ["name", "axis", "factor", "cx", "cy"],
                "additionalProperties": False,
            },
        },
    },
]
