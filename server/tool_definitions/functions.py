"""Tools for functions y = f(x), piecewise ones included, and their features."""

from __future__ import annotations

from typing import Any, Dict, List

FUNCTION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "draw_function",
            "description": "Plots the given mathematical function on the canvas between the specified left and right bounds. Reversed bounds are swapped and the result says so; equal bounds are an error. Using the name of an existing function redefines it (expression, bounds and holes), keeping its color unless a new one is given.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "function_string": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string, e.g., '2*x + 3'. It may read parameters made with set_parameter, such as 'a*sin(b*x)' (write products explicitly: a*x); the plot follows them. A fractional power such as x^(1/3) is not real for x < 0; write cbrt(x) or nthroot(x, 3) for the real cube root (nthroot(x, 3)^2 for x^(2/3)). log(x) is base 10; write ln(x) for the natural logarithm.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "The name or label for the plotted function. Useful for referencing later.",
                    },
                    "left_bound": {
                        "type": ["number", "null"],
                        "description": "The left bound of the interval on which to plot the function.",
                    },
                    "right_bound": {
                        "type": ["number", "null"],
                        "description": "The right bound of the interval on which to plot the function.",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the plotted function."},
                    "undefined_at": {
                        "type": ["array", "null"],
                        "description": "Optional list of x-values where the function is explicitly undefined (holes). E.g., [0, 2] means the function has holes at x=0 and x=2.",
                        "items": {"type": "number"},
                    },
                },
                "required": ["function_string", "name", "left_bound", "right_bound", "color", "undefined_at"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_function",
            "description": "Removes the plotted mathematical function with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name or label of the function to be deleted."}
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_function",
            "description": "Updates editable properties of an existing plotted function (color and/or bounds). Provide null for fields to leave them unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the function to edit."},
                    "new_color": {
                        "type": ["string", "null"],
                        "description": "Optional new color for the function plot.",
                    },
                    "new_left_bound": {"type": ["number", "null"], "description": "Optional new left plotting bound."},
                    "new_right_bound": {
                        "type": ["number", "null"],
                        "description": "Optional new right plotting bound.",
                    },
                },
                "required": ["name", "new_color", "new_left_bound", "new_right_bound"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_function_features",
            "description": "Numerically finds the roots (zeros), local extrema (minima and maxima) and, on request, inflection points (where concavity changes) of one plotted function, or the intersection points of two plotted functions, on an interval. Works on functions and piecewise functions already on the canvas. Returns each feature's exact x and y (rounded to about 7-10 significant digits) and kind: 'root', 'local_min', 'local_max', 'inflection' or 'intersection'; a root where the curve only touches the x-axis (like x^2 at 0) has touching=true and is also listed as an extremum. Poles and jumps (1/x, tan(x)) are not reported as roots or inflection points. At most 50 features are returned, sorted by x; truncated=true means there were more (narrow the interval). Optionally places a labelled point at each feature (one undo step); the result then lists point_names, created_point_names (points this call added) and reused_point_names (points that already existed there and belong to the user's drawing: never delete those to undo this call).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "function_names": {
                        "type": "array",
                        "description": "Names of plotted functions: one name to find its roots, extrema and/or inflection points, two names to find where they intersect.",
                        "items": {"type": "string"},
                    },
                    "features": {
                        "type": ["array", "null"],
                        "description": "For one function, which features to find: any of 'roots', 'extrema' and 'inflections'. Null finds roots and extrema (inflection points only when asked for). Ignored for two functions (intersections).",
                        "items": {"type": "string", "enum": ["roots", "extrema", "inflections"]},
                    },
                    "left_bound": {
                        "type": ["number", "null"],
                        "description": "Left end of the x interval to search. Null uses the function's own left bound, else the left edge of the visible canvas.",
                    },
                    "right_bound": {
                        "type": ["number", "null"],
                        "description": "Right end of the x interval to search. Null uses the function's own right bound, else the right edge of the visible canvas.",
                    },
                    "place_points": {
                        "type": ["boolean", "null"],
                        "description": "If true, place a point at each feature found (reusing a point already there) and report its name. Null or false only reports the values.",
                    },
                },
                "required": ["function_names", "features", "left_bound", "right_bound", "place_points"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_piecewise_function",
            "description": "Plots a piecewise-defined function with different expressions for different intervals. Each piece specifies an expression and its valid interval bounds. Use null for unbounded intervals (extending to infinity). Use undefined_at for explicit holes (points where the function is undefined).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "pieces": {
                        "type": "array",
                        "minItems": 1,
                        "description": "List of function pieces, each defining an expression and its interval.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "expression": {
                                    "type": "string",
                                    "description": "Mathematical expression for this piece (e.g., 'x^2', 'sin(x)'); it may read parameters made with set_parameter ('a*x').",
                                },
                                "left": {
                                    "type": ["number", "null"],
                                    "description": "Left interval bound (null for negative infinity).",
                                },
                                "right": {
                                    "type": ["number", "null"],
                                    "description": "Right interval bound (null for positive infinity).",
                                },
                                "left_inclusive": {
                                    "type": "boolean",
                                    "description": "Whether the left bound is included in the interval.",
                                },
                                "right_inclusive": {
                                    "type": "boolean",
                                    "description": "Whether the right bound is included in the interval.",
                                },
                                "undefined_at": {
                                    "type": ["array", "null"],
                                    "description": "Optional list of x-values where this piece is explicitly undefined (holes).",
                                    "items": {"type": "number"},
                                },
                            },
                            "required": [
                                "expression",
                                "left",
                                "right",
                                "left_inclusive",
                                "right_inclusive",
                                "undefined_at",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "name": {"type": ["string", "null"], "description": "Optional name for the piecewise function."},
                    "color": {"type": ["string", "null"], "description": "Optional color for the plotted function."},
                },
                "required": ["pieces", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_piecewise_function",
            "description": "Removes the plotted piecewise function with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the piecewise function to delete."}
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_piecewise_function",
            "description": "Updates editable properties of an existing piecewise function (currently just color). Provide null for fields to leave them unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the piecewise function to edit."},
                    "new_color": {
                        "type": ["string", "null"],
                        "description": "Optional new color for the function plot.",
                    },
                },
                "required": ["name", "new_color"],
                "additionalProperties": False,
            },
        },
    },
]
