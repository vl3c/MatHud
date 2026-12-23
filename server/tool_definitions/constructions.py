"""Tools that construct tangents, normals, midpoints, bisectors, parallels and a triangle's circles."""

from __future__ import annotations

from typing import Any, Dict, List

CONSTRUCTION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "draw_tangent_line",
            "description": "Draws a tangent line segment to a curve at a specified point. For functions y=f(x), the parameter is the x-coordinate. For parametric curves, it's the t value. For polar curves r(θ), it's θ in radians. For circles, it's the angle in radians from the positive x-axis. For ellipses, it's the parametric angle t in radians, measured from the ellipse's own (rotated) x-axis: point = center + R(rotation) * (radius_x*cos(t), radius_y*sin(t)). It fails, creating nothing, at a corner of the curve (abs(x) at x = 0) or a jump (floor(x) at x = 1). For a function it also fails where the function is undefined, infinite or at a vertical asymptote, or where the line would be too large (|f(x)| above 1e12) or too steep (slope above 1e12 next to a vertical asymptote) to draw. The line follows its curve, hidden while it has no tangent.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": "string",
                        "description": "Name of the curve to draw tangent to (function, parametric function, polar function, circle, or ellipse)",
                    },
                    "parameter": {
                        "type": ["number", "string"],
                        "description": "Position on curve: x-coordinate for functions, t-value for parametric curves, θ (radians) for polar curves, angle (radians) for circles, or parametric angle t (radians, in the ellipse's rotated frame) for ellipses. A number such as 1.5, or an expression in sliders such as a or 2*a: the line then slides along the curve with them.",
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the tangent line segment"},
                    "length": {
                        "type": ["number", "null"],
                        "description": "Total length of the tangent segment in math units (default: 4.0)",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the tangent line (default: same as curve)",
                    },
                },
                "required": ["curve_name", "parameter", "name", "length", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_normal_line",
            "description": "Draws a normal line segment (perpendicular to tangent) to a curve at a specified point. For functions y=f(x), the parameter is the x-coordinate. For parametric curves, it's the t value. For polar curves r(θ), it's θ in radians. For circles, it's the angle in radians from the positive x-axis. For ellipses, it's the parametric angle t in radians, measured from the ellipse's own (rotated) x-axis: point = center + R(rotation) * (radius_x*cos(t), radius_y*sin(t)). It fails, creating nothing, at a corner of the curve (abs(x) at x = 0) or a jump (floor(x) at x = 1). For a function it also fails where the function is undefined, infinite or at a vertical asymptote, or where the line would be too large (|f(x)| above 1e12) or too steep (slope above 1e12 next to a vertical asymptote) to draw. The line follows its curve, hidden while it has no tangent.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": "string",
                        "description": "Name of the curve to draw normal to (function, parametric function, polar function, circle, or ellipse)",
                    },
                    "parameter": {
                        "type": ["number", "string"],
                        "description": "Position on curve: x-coordinate for functions, t-value for parametric curves, θ (radians) for polar curves, angle (radians) for circles, or parametric angle t (radians, in the ellipse's rotated frame) for ellipses. A number such as 1.5, or an expression in sliders such as a or 2*a: the line then slides along the curve with them.",
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the normal line segment"},
                    "length": {
                        "type": ["number", "null"],
                        "description": "Total length of the normal segment in math units (default: 4.0)",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the normal line (default: same as curve)",
                    },
                },
                "required": ["curve_name", "parameter", "name", "length", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_point_on_curve",
            "description": "Creates a point that stays on a curve: a function, parametric or polar curve, circle, arc, ellipse, segment or vector. The point follows the curve when it changes. A parameter with a slider in it, such as a, moves the point along the curve with set_parameter or animate_parameter (create the slider first, with the range the point should run through: 0 to 6.283 for a full turn of a circle, 0 to 1 for a segment). With a number, update_point and translate_object slide the point along the curve, to the nearest place, or to the given x on a function. Calling this tool with the name of a point that exists puts that point on the curve, or, if it is on the curve already, gives it the new parameter.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": "string",
                        "description": "Name of the function, parametric or polar curve, circle, arc, ellipse, segment or vector. For a polygon, name one of its sides, such as AB",
                    },
                    "parameter": {
                        "type": ["number", "string"],
                        "description": "Position on the curve: the x-coordinate for functions, t for parametric curves, θ (radians) for polar curves, the angle in radians from the positive x-axis for circles and arcs, the parametric angle t (radians, in the ellipse's rotated frame) for ellipses, and 0 (first endpoint) to 1 (second endpoint) for segments and vectors, 0.5 being the middle. A number such as 1.5, or an expression in sliders such as a or 2*a.",
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the point, such as P. The name of an existing point puts that point on the curve"},
                    "color": {"type": ["string", "null"], "description": "Optional color for the point"},
                },
                "required": ["curve_name", "parameter", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trace_locus",
            "description": "Draws the locus of a point: the path it traces while something it depends on moves. What moves is a slider, over its whole range, or a point made with create_point_on_curve, over its whole curve. Build the figure first (the slider or the point on a curve, then the points and lines that depend on it), then trace the dependent point. The path is a curve of its own that is drawn again when the figure changes; the point stays where it is. The result says whether the path runs along a line or a circle, and how far it reaches.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "point_name": {
                        "type": "string",
                        "description": "Name of the point that draws the path, such as M. It depends on what moves",
                    },
                    "moving": {
                        "type": "string",
                        "description": "Name of what moves: a slider such as a, or a point on a curve such as P",
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the path, such as L1"},
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color for the path (default: the color of the point)",
                    },
                },
                "required": ["point_name", "moving", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_midpoint",
            "description": "Constructs a point at the midpoint of a segment or between two named points. Provide either 'segment_name' or both 'p1_name' and 'p2_name'. The midpoint follows its points when they move.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "p1_name": {
                        "type": ["string", "null"],
                        "description": "Name of the first point (use with p2_name)",
                    },
                    "p2_name": {
                        "type": ["string", "null"],
                        "description": "Name of the second point (use with p1_name)",
                    },
                    "segment_name": {
                        "type": ["string", "null"],
                        "description": "Name of the segment whose midpoint to find (alternative to p1_name/p2_name)",
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the created midpoint"},
                    "color": {"type": ["string", "null"], "description": "Optional color for the midpoint"},
                },
                "required": ["p1_name", "p2_name", "segment_name", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_perpendicular_bisector",
            "description": "Constructs the perpendicular bisector of a segment. Creates a new segment that passes through the midpoint and is perpendicular to the original. It follows the original when that moves.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "segment_name": {"type": "string", "description": "Name of the segment to bisect perpendicularly"},
                    "length": {
                        "type": ["number", "null"],
                        "description": "Total length of the bisector segment in math units (default: 6.0)",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the created bisector segment",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the bisector segment"},
                },
                "required": ["segment_name", "length", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_perpendicular_from_point",
            "description": "Drops a perpendicular from a point to a segment. Creates the foot point on the line and a segment from the original point to the foot. The foot follows when the point or the segment moves.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "point_name": {"type": "string", "description": "Name of the point to project onto the segment"},
                    "segment_name": {"type": "string", "description": "Name of the target segment"},
                    "name": {"type": ["string", "null"], "description": "Optional name for the perpendicular segment"},
                    "color": {"type": ["string", "null"], "description": "Optional color for created drawables"},
                },
                "required": ["point_name", "segment_name", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_angle_bisector",
            "description": "Constructs a segment along the bisector of an angle. Provide either 'angle_name' for an existing angle, or 'vertex_name', 'p1_name', 'p2_name' to define the angle by three points. The bisector follows those points when they move.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "vertex_name": {
                        "type": ["string", "null"],
                        "description": "Name of the angle vertex point (use with p1_name and p2_name)",
                    },
                    "p1_name": {
                        "type": ["string", "null"],
                        "description": "Name of the first arm endpoint (use with vertex_name and p2_name)",
                    },
                    "p2_name": {
                        "type": ["string", "null"],
                        "description": "Name of the second arm endpoint (use with vertex_name and p1_name)",
                    },
                    "angle_name": {
                        "type": ["string", "null"],
                        "description": "Name of an existing angle to bisect (alternative to vertex/p1/p2)",
                    },
                    "length": {
                        "type": ["number", "null"],
                        "description": "Length of the bisector segment in math units (default: 6.0)",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the created bisector segment",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the bisector segment"},
                },
                "required": ["vertex_name", "p1_name", "p2_name", "angle_name", "length", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_parallel_line",
            "description": "Constructs a segment through a point that is parallel to a given segment. The new segment is centered on the specified point. It follows when the point or the given segment moves.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "segment_name": {
                        "type": "string",
                        "description": "Name of the reference segment to be parallel to",
                    },
                    "point_name": {
                        "type": "string",
                        "description": "Name of the point the parallel line passes through",
                    },
                    "length": {
                        "type": ["number", "null"],
                        "description": "Total length of the parallel segment in math units (default: 6.0)",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the created parallel segment",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the parallel segment"},
                },
                "required": ["segment_name", "point_name", "length", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_circumcircle",
            "description": "Constructs the circumscribed circle (circumcircle) of a triangle or three points. The circumcircle passes through all three vertices. Provide either triangle_name or all three point names. The circle follows the points when they move.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "triangle_name": {
                        "type": ["string", "null"],
                        "description": "Name of an existing triangle (alternative to specifying three points)",
                    },
                    "p1_name": {
                        "type": ["string", "null"],
                        "description": "Name of the first point (used with p2_name and p3_name instead of triangle_name)",
                    },
                    "p2_name": {"type": ["string", "null"], "description": "Name of the second point"},
                    "p3_name": {"type": ["string", "null"], "description": "Name of the third point"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the created circumcircle, such as 'c1': letters, digits, underscores and primes, starting with a letter or an underscore. A name already in use gets a '_<n>' suffix",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the circumcircle"},
                },
                "required": ["triangle_name", "p1_name", "p2_name", "p3_name", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "construct_incircle",
            "description": "Constructs the inscribed circle (incircle) of a triangle. The incircle is tangent to all three sides of the triangle. It follows the triangle when its vertices move.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "triangle_name": {"type": "string", "description": "Name of an existing triangle"},
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the created incircle, such as 'c1': letters, digits, underscores and primes, starting with a letter or an underscore. A name already in use gets a '_<n>' suffix",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the incircle"},
                },
                "required": ["triangle_name", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
]
