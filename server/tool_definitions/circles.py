"""Tools for circles, circle arcs and ellipses."""

from __future__ import annotations

from typing import Any, Dict, List

from importlib import import_module

from server.mirror_client_modules import SERVER_CONSTANTS_MODULE, ensure_client_constants_available

ensure_client_constants_available()
_DEFAULT_CIRCLE_ARC_COLOR: str = import_module(SERVER_CONSTANTS_MODULE).DEFAULT_CIRCLE_ARC_COLOR

CIRCLE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_circle",
            "description": "Creates and draws a circle with the specified center coordinates and radius. Circles are named after their center point and radius, e.g. 'A(3)'; use that name to reference the circle later.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "center_x": {"type": "number", "description": "The X coordinate of the circle's center"},
                    "center_y": {"type": "number", "description": "The Y coordinate of the circle's center"},
                    "radius": {
                        "type": ["number", "string"],
                        "description": "The radius: a number, or an expression in parameters made with set_parameter, written as text such as r or 2*a, without quote marks (the circle follows it; a negative value gives the same circle as its absolute value). A centre on a point that follows parameters: create that point first, then the circle at its coordinates.",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color to assign to the circle"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name. A point name such as 'A' (or capital letters such as 'AB') names the center point and the circle is named '<center>(<radius>)'; any other name of letters, digits and underscores, such as 'c1' or 'orbit', names the circle itself (its letters still name the center) and is kept through transforms. A name already in use gets a '_<n>' suffix. If a circle with this center and radius already exists, it is returned with its own name",
                    },
                },
                "required": ["center_x", "center_y", "radius", "color", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_circle",
            "description": "Deletes the circle with the given name",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the circle"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_circle",
            "description": "Updates editable properties of an existing circle (color or center position). Provide null for fields to keep them unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the circle to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the circle."},
                    "new_center_x": {
                        "type": ["number", "null"],
                        "description": "Optional new x-coordinate for the circle center (requires y value when provided).",
                    },
                    "new_center_y": {
                        "type": ["number", "null"],
                        "description": "Optional new y-coordinate for the circle center (requires x value when provided).",
                    },
                },
                "required": ["name", "new_color", "new_center_x", "new_center_y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_circle_arc",
            "description": "Creates an arc on a circle. Use this for requests like 'draw an arc with center (x,y), radius r' or 'arc on circle C between two points'. Supports standalone center/radius arcs, arcs on an existing circle, or deriving from three points with center_point_choice. Existing points are never moved: an existing endpoint that is not on the circle stays where it is, the arc uses a point at its projection onto the circle instead, and the result names that point.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "point1_x": {
                        "type": "number",
                        "description": "Reference X coordinate for the first arc point (a new point is snapped to the circle; an existing point is never moved)",
                    },
                    "point1_y": {
                        "type": "number",
                        "description": "Reference Y coordinate for the first arc point (a new point is snapped to the circle; an existing point is never moved)",
                    },
                    "point2_x": {
                        "type": "number",
                        "description": "Reference X coordinate for the second arc point (a new point is snapped to the circle; an existing point is never moved)",
                    },
                    "point2_y": {
                        "type": "number",
                        "description": "Reference Y coordinate for the second arc point (a new point is snapped to the circle; an existing point is never moved)",
                    },
                    "point1_name": {"type": ["string", "null"], "description": "Optional name for the first arc point"},
                    "point2_name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the second arc point",
                    },
                    "point3_x": {
                        "type": ["number", "null"],
                        "description": "Optional reference X coordinate for a third point when deriving the circle from three points",
                    },
                    "point3_y": {
                        "type": ["number", "null"],
                        "description": "Optional reference Y coordinate for a third point when deriving the circle from three points",
                    },
                    "point3_name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the third point (used when deriving the circle from three points)",
                    },
                    "center_point_choice": {
                        "type": ["string", "null"],
                        "description": "Optional selector ('point1', 'point2', or 'point3') indicating which provided point should be treated as the circle center",
                    },
                    "circle_name": {"type": ["string", "null"], "description": "Existing circle to attach the arc to"},
                    "center_x": {
                        "type": ["number", "null"],
                        "description": "Circle center x-coordinate when defining a standalone arc",
                    },
                    "center_y": {
                        "type": ["number", "null"],
                        "description": "Circle center y-coordinate when defining a standalone arc",
                    },
                    "radius": {
                        "type": ["number", "null"],
                        "description": "Circle radius when defining a standalone arc",
                    },
                    "use_major_arc": {
                        "type": "boolean",
                        "description": "True to draw the major arc, False for the minor arc",
                    },
                    "arc_name": {"type": ["string", "null"], "description": "Optional custom arc name"},
                    "color": {
                        "type": ["string", "null"],
                        "description": f"Optional CSS color for the arc (defaults to {_DEFAULT_CIRCLE_ARC_COLOR})",
                    },
                },
                "required": [
                    "point1_x",
                    "point1_y",
                    "point2_x",
                    "point2_y",
                    "point1_name",
                    "point2_name",
                    "point3_x",
                    "point3_y",
                    "point3_name",
                    "center_point_choice",
                    "circle_name",
                    "center_x",
                    "center_y",
                    "radius",
                    "use_major_arc",
                    "arc_name",
                    "color",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_circle_arc",
            "description": "Deletes a circle arc by name.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Name of the circle arc to delete"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_circle_arc",
            "description": "Updates editable properties of an existing circle arc (color or major/minor toggle). Provide null for fields to keep them unchanged. The endpoints cannot be moved here: delete the arc and create it again.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the arc to edit"},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the arc"},
                    "use_major_arc": {
                        "type": ["boolean", "null"],
                        "description": "Set to true for the major arc, false for the minor arc",
                    },
                },
                "required": ["name", "new_color", "use_major_arc"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ellipse",
            "description": "Creates an ellipse with the specified center point, x-radius, y-radius, and optional rotation angle",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "center_x": {"type": "number", "description": "The x-coordinate of the ellipse's center"},
                    "center_y": {"type": "number", "description": "The y-coordinate of the ellipse's center"},
                    "radius_x": {
                        "type": "number",
                        "description": "The radius of the ellipse in the x-direction (half the width)",
                    },
                    "radius_y": {
                        "type": "number",
                        "description": "The radius of the ellipse in the y-direction (half the height)",
                    },
                    "rotation_angle": {
                        "type": ["number", "null"],
                        "description": "Optional angle in degrees to rotate the ellipse around its center (default: 0)",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the ellipse"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name. A point name such as 'A' (or capital letters such as 'AB') names the center point and the ellipse is named '<center>(<radius_x>, <radius_y>)'; any other name of letters, digits and underscores, such as 'E1' or 'orbit', names the ellipse itself (its letters still name the center) and is kept through transforms. A name already in use gets a '_<n>' suffix",
                    },
                },
                "required": ["center_x", "center_y", "radius_x", "radius_y", "rotation_angle", "color", "name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_ellipse",
            "description": "Deletes the ellipse with the given name",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the ellipse"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_ellipse",
            "description": "Updates editable properties of an existing ellipse (color, radii, rotation, or center). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the ellipse to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the ellipse."},
                    "new_radius_x": {
                        "type": ["number", "null"],
                        "description": "Optional new horizontal radius (requires ellipse to be solitary).",
                    },
                    "new_radius_y": {
                        "type": ["number", "null"],
                        "description": "Optional new vertical radius (requires ellipse to be solitary).",
                    },
                    "new_rotation_angle": {
                        "type": ["number", "null"],
                        "description": "Optional new rotation angle in degrees.",
                    },
                    "new_center_x": {
                        "type": ["number", "null"],
                        "description": "Optional new x-coordinate for the center (requires y value when provided).",
                    },
                    "new_center_y": {
                        "type": ["number", "null"],
                        "description": "Optional new y-coordinate for the center (requires x value when provided).",
                    },
                },
                "required": [
                    "name",
                    "new_color",
                    "new_radius_x",
                    "new_radius_y",
                    "new_rotation_angle",
                    "new_center_x",
                    "new_center_y",
                ],
                "additionalProperties": False,
            },
        },
    },
]
