"""Tools that shade areas and measure them."""

from __future__ import annotations

from typing import Any, Dict, List

COLORED_AREA_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_colored_area",
            "description": "Creates a colored area between two drawables (functions, segments, or a function and a segment). If only one drawable is provided, the area will be between that drawable and the x-axis.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "drawable1_name": {
                        "type": "string",
                        "description": "Name of the first drawable (function or segment). Use 'x_axis' for the x-axis.",
                    },
                    "drawable2_name": {
                        "type": ["string", "null"],
                        "description": "Optional name of the second drawable (function or segment). Use 'x_axis' for the x-axis. If not provided, area will be between drawable1 and x-axis.",
                    },
                    "left_bound": {
                        "type": ["number", "null"],
                        "description": "Optional left bound for function areas. Only used when at least one drawable is a function.",
                    },
                    "right_bound": {
                        "type": ["number", "null"],
                        "description": "Optional right bound for function areas. Only used when at least one drawable is a function.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the area. Default is 'lightblue'.",
                    },
                    "opacity": {
                        "type": ["number", "null"],
                        "description": "Optional opacity for the area between 0 and 1. Default is 0.3.",
                    },
                },
                "required": ["drawable1_name", "drawable2_name", "left_bound", "right_bound", "color", "opacity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_region_colored_area",
            "description": "Fill a region defined by a boolean expression or a closed shape. Supports expressions with operators (& | - ^), arcs, circles, ellipses, polygons, and segments. Expression takes precedence if provided.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": ["string", "null"],
                        "description": "Boolean region expression using shape names and operators. Examples: 'ArcMaj_AB & CD' (arc intersected with segment), 'A(5) - BCD' (circle A(5) minus triangle BCD). Takes precedence over other parameters.",
                    },
                    "triangle_name": {
                        "type": ["string", "null"],
                        "description": "Name of an existing triangle to fill.",
                    },
                    "rectangle_name": {
                        "type": ["string", "null"],
                        "description": "Name of an existing rectangle to fill.",
                    },
                    "polygon_segment_names": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "List of segment names that form a closed polygon loop (at least three segments).",
                    },
                    "circle_name": {
                        "type": ["string", "null"],
                        "description": "Name of the circle to fill or to use with a chord segment.",
                    },
                    "ellipse_name": {
                        "type": ["string", "null"],
                        "description": "Name of the ellipse to fill or to use with a chord segment.",
                    },
                    "chord_segment_name": {
                        "type": ["string", "null"],
                        "description": "Segment name that serves as the chord/clip when creating a circle or ellipse segment region.",
                    },
                    "arc_clockwise": {
                        "type": ["boolean", "null"],
                        "description": "Set to true to trace the arc clockwise when using a round shape with a chord segment. Default is false (counter-clockwise).",
                    },
                    "resolution": {
                        "type": ["number", "null"],
                        "description": "Number of samples used to approximate curved boundaries. Defaults to 96.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the filled area. Default is 'lightblue'.",
                    },
                    "opacity": {
                        "type": ["number", "null"],
                        "description": "Optional opacity between 0 and 1. Default is 0.3.",
                    },
                },
                "required": [
                    "expression",
                    "triangle_name",
                    "rectangle_name",
                    "polygon_segment_names",
                    "circle_name",
                    "ellipse_name",
                    "chord_segment_name",
                    "arc_clockwise",
                    "resolution",
                    "color",
                    "opacity",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_colored_area",
            "description": "Deletes a colored area by its name: a shaded area between functions or segments, a filled shape or region, or a region shaded with shade_inequality.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Name of the colored area to delete"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_colored_area",
            "description": "Updates editable properties of an existing colored area, including a region shaded with shade_inequality (color, opacity, and for function-bounded areas, optional left/right bounds). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the colored area to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the area."},
                    "new_opacity": {"type": ["number", "null"], "description": "Optional new opacity between 0 and 1."},
                    "new_left_bound": {
                        "type": ["number", "null"],
                        "description": "Optional new left bound (functions-bounded areas only).",
                    },
                    "new_right_bound": {
                        "type": ["number", "null"],
                        "description": "Optional new right bound (functions-bounded areas only).",
                    },
                },
                "required": ["name", "new_color", "new_opacity", "new_left_bound", "new_right_bound"],
                "additionalProperties": False,
            },
        },
    },
]

AREA_MEASUREMENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_area",
            "description": "Calculates geometric area (triangle, polygon, circle, arc segment, region unions/intersections) from canvas drawables or boolean region expressions. Use this for 'area of a triangle/circle/region'.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Boolean expression with drawable names as the canvas shows them: a circle is named after its centre and radius, like 'A(5)', unless it was given its own name such as 'c1'; a polygon by its vertices, like 'ABC' or 'DEFG'; a segment like 'EF'. Examples: 'A(5)' (single shape), 'A(5) & BCD' (intersection), 'C(5) & AB' (the part of the circle to the left of segment A->B; use BA for the other side), 'ArcMaj_CD & BEF' (arc segment intersected with triangle), 'A(5) - BCD' (difference), '(A(5) & BCDE) & FG' (shapes intersected then cut by segment).",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
]
