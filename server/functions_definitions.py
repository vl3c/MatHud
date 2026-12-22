"""
MatHud AI Function Definitions

Comprehensive set of 90+ AI function definitions for mathematical operations and canvas manipulation.
Provides OpenAI tool calling schema for geometric shapes, calculations, transformations, and workspace management.

Categories:
    - Canvas Operations: reset, clear, undo, redo, zoom, coordinate system, grid, canvas state
    - Geometric Shapes: points, segments, vectors, polygons, circles, ellipses, arcs, angles, labels
    - Constructions and Relations: midpoints, bisectors, tangents, circumcircles, relation inspection
    - Mathematical Functions: explicit, parametric and piecewise plots, colored areas, bounded regions
    - Calculations: expressions, algebra, calculus, equation systems, numeric solving and integration
    - Statistics and Graphs: distributions, bar charts, regression, graph generation and analysis
    - Transformations: translate, rotate, reflect, scale, shear geometric objects
    - Workspace Management: save, load, list, delete workspaces
    - Tool Discovery: search_tools

Dependencies:
    - OpenAI Function Calling: Structured function definitions with strict schema validation
    - JSON Schema: Parameter validation and type checking for all function arguments
"""

from __future__ import annotations

from typing import Any, Dict, List

from importlib import import_module

from server.mirror_client_modules import (
    POLYGON_SUBTYPES_MODULE,
    SERVER_CONSTANTS_MODULE,
    ensure_client_constants_available,
    ensure_polygon_subtypes_available,
)

ensure_client_constants_available()
_client_constants = import_module(SERVER_CONSTANTS_MODULE)

LABEL_TEXT_MAX_LENGTH: int = getattr(_client_constants, "label_text_max_length", 160)
LABEL_LINE_WRAP_THRESHOLD: int = getattr(_client_constants, "label_line_wrap_threshold", 40)
DEFAULT_CIRCLE_ARC_COLOR: str = getattr(
    _client_constants,
    "DEFAULT_CIRCLE_ARC_COLOR",
    getattr(_client_constants, "default_color", "black"),
)


ensure_polygon_subtypes_available()
_polygon_subtypes_module = import_module(POLYGON_SUBTYPES_MODULE)
_TriangleSubtype = getattr(_polygon_subtypes_module, "TriangleSubtype")
_QuadrilateralSubtype = getattr(_polygon_subtypes_module, "QuadrilateralSubtype")
TRIANGLE_SUBTYPE_VALUES = _TriangleSubtype.values()
QUADRILATERAL_SUBTYPE_VALUES = _QuadrilateralSubtype.values()
POLYGON_SUBTYPE_VALUES = sorted(set(TRIANGLE_SUBTYPE_VALUES + QUADRILATERAL_SUBTYPE_VALUES))

DISTRIBUTION_TYPES: List[str] = [
    "binomial",
    "chi_squared",
    "exponential",
    "f",
    "geometric",
    "normal",
    "poisson",
    "t",
    "uniform",
]


# Test and interval types of hypothesis_test and confidence_interval, and of chi_squared_test.
INFERENCE_TYPES: List[str] = [
    "z",
    "t",
    "two_sample_z",
    "two_sample_t",
    "paired_t",
    "one_proportion",
    "two_proportion",
]
CHI_SQUARED_TEST_TYPES: List[str] = ["goodness_of_fit", "independence"]


def _inference_sample_schema(which: str) -> Dict[str, Any]:
    """One sample for hypothesis_test and confidence_interval: raw data or summary statistics."""

    def field(kind: Any, description: str) -> Dict[str, Any]:
        return {"type": kind, "description": description}

    first = which == "sample1"
    return {
        "type": ["object", "null"] if not first else "object",
        "description": (
            "The first sample (for paired_t, the first measurement of each pair)."
            if first
            else "The second sample, for two_sample_z, two_sample_t, paired_t (the second measurement of each pair) "
            "and two_proportion. Null for one-sample types."
        )
        + " Give data (raw values), or the summary mean, sd, n; for z types also sigma; for proportions successes "
        "and n. Null every key that is not given.",
        "properties": {
            "data": {
                "type": ["array", "null"],
                "items": {"type": "number"},
                "description": "Raw values. Then mean and sd are computed, so send them as null.",
            },
            "mean": field(["number", "null"], "Sample mean x-bar (summary input)."),
            "sd": field(
                ["number", "null"],
                "Sample standard deviation s (Sx, dividing by n - 1) for t types; not the standard error, not the "
                "variance.",
            ),
            "sigma": field(
                ["number", "null"],
                "Known population standard deviation for z types (needed for z, also with data). Null for t types.",
            ),
            "n": field(["number", "null"], "Sample size (summary input), or the number of trials for a proportion."),
            "successes": field(
                ["number", "null"],
                "Proportions only: the count of successes x (p-hat = x/n). Not a percentage: for 45% of 200 send 90; "
                "if p-hat * n is not a whole number, ask the user for the count.",
            ),
        },
        "required": ["data", "mean", "sd", "sigma", "n", "successes"],
        "additionalProperties": False,
    }


def _inference_type_description() -> str:
    return (
        "z: one mean, known population sigma. t: one mean, unknown sigma (also for a list of differences). "
        "two_sample_z: two independent means, known sigmas. two_sample_t: two independent means (pooled false = "
        "Welch). paired_t: two equal-length lists of paired values (before/after on the same subjects); the "
        "differences are sample1 - sample2 (mu_d). "
        "one_proportion, two_proportion: proportions from successes and n."
    )


def _distribution_type_schema(action: str) -> Dict[str, Any]:
    return {
        "type": "string",
        "enum": list(DISTRIBUTION_TYPES),
        "description": (
            f"Distribution to {action}. Continuous: normal, uniform, exponential, t (Student's t), "
            "chi_squared, f. Discrete: binomial, poisson, geometric."
        ),
    }


def _distribution_params_schema() -> Dict[str, Any]:
    """One flat object shared by every distribution: each reads its own keys and ignores the rest."""

    def number(description: str) -> Dict[str, Any]:
        return {"type": ["number", "null"], "description": description}

    return {
        "type": ["object", "null"],
        "description": (
            "Parameters; set only the selected distribution's keys and null the rest. normal: mean, sigma. "
            "uniform: lower, upper. exponential: rate. t, chi_squared: df. f: df, df2. binomial: n, p. "
            "poisson: rate. geometric: p."
        ),
        "properties": {
            "mean": number("normal: mean (mu). Default 0."),
            "sigma": number("normal: standard deviation, > 0. Default 1."),
            "lower": number("uniform: lower end of its support (not the drawing range). Default 0."),
            "upper": number("uniform: upper end of its support. Default 1."),
            "rate": number("exponential: rate λ = 1/mean, > 0, default 1. poisson: mean λ, > 0, needed."),
            "df": number("t, chi_squared: degrees of freedom; f: numerator df. > 0, needed."),
            "df2": number("f: denominator degrees of freedom, > 0, needed."),
            "n": number("binomial: number of trials, a whole number >= 1, needed."),
            "p": number(
                "binomial: success probability; geometric: success probability per trial. "
                "Strictly between 0 and 1, needed."
            ),
        },
        "required": ["mean", "sigma", "lower", "upper", "rate", "df", "df2", "n", "p"],
        "additionalProperties": False,
    }


FunctionDefinition = Dict[str, Any]


FUNCTIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "reset_canvas",
            "description": "Resets the canvas zoom and offset",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_canvas",
            "description": "Clears the canvas by deleting all drawable objects",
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
            "description": "Deletes the point with the given coordinates",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "The X coordinate of the point"},
                    "y": {"type": "number", "description": "The Y coordinate of the point"},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_point",
            "description": "Updates the name, color, or position of a solitary point without recreating it. Provide at least one property to change.",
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
                },
                "required": ["x1", "y1", "x2", "y2"],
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
    {
        "type": "function",
        "function": {
            "name": "create_polygon",
            "description": "Creates a polygon from ordered vertex coordinates. Vertices keep the given order (never re-ordered; list corners in order around the shape). With a subtype: vertices that already form it are used as given; vertices off by at most 2% of the side length are adjusted, moving as few as possible and never an existing point, and the result says which point was placed where; otherwise the call fails with the measured sides and angles and nothing is created, so compute accurate coordinates.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "vertices": {
                        "type": "array",
                        "minItems": 3,
                        "description": "Ordered list of polygon vertex coordinates.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number", "description": "X coordinate of the vertex."},
                                "y": {"type": "number", "description": "Y coordinate of the vertex."},
                            },
                            "required": ["x", "y"],
                            "additionalProperties": False,
                        },
                    },
                    "polygon_type": {
                        "type": ["string", "null"],
                        "description": "Optional polygon classification (triangle, quadrilateral, pentagon, hexagon, heptagon, octagon, nonagon, decagon, or generic).",
                        "enum": [
                            "triangle",
                            "quadrilateral",
                            "pentagon",
                            "hexagon",
                            "heptagon",
                            "octagon",
                            "nonagon",
                            "decagon",
                            "generic",
                            None,
                        ],
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional stroke color for the polygon edges.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the polygon. Letters are reused to label vertices.",
                    },
                    "subtype": {
                        "type": ["string", "null"],
                        "description": "Optional polygon subtype the vertices must form (small errors are adjusted and reported, larger ones refused). Triangles support equilateral, isosceles, scalene, right, right_isosceles. Quadrilaterals support rectangle, square, parallelogram, rhombus, kite, trapezoid, isosceles_trapezoid, right_trapezoid.",
                        "enum": POLYGON_SUBTYPE_VALUES + [None],
                    },
                },
                "required": ["vertices", "polygon_type", "color", "name", "subtype"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_polygon",
            "description": "Deletes a polygon by name or by matching a set of vertex coordinates. Specify polygon_type to limit the search. Its vertex points stay, and so do edges that another polygon, angle, graph or other object still uses.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "polygon_type": {
                        "type": ["string", "null"],
                        "description": "Optional polygon classification (triangle, quadrilateral, rectangle, square, pentagon, hexagon, heptagon, octagon, nonagon, decagon, or generic).",
                    },
                    "name": {"type": ["string", "null"], "description": "Existing name of the polygon to delete."},
                    "vertices": {
                        "type": "array",
                        "minItems": 3,
                        "description": "Ordered list of polygon vertex coordinates used for lookup.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "number", "description": "X coordinate of the vertex."},
                                "y": {"type": "number", "description": "Y coordinate of the vertex."},
                            },
                            "required": ["x", "y"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["polygon_type", "name", "vertices"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_polygon",
            "description": "Updates editable properties of an existing polygon (currently just color). Provide null for fields that should remain unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "polygon_name": {"type": "string", "description": "Existing name of the polygon to edit."},
                    "polygon_type": {
                        "type": ["string", "null"],
                        "description": "Optional polygon classification to disambiguate the lookup.",
                    },
                    "new_color": {
                        "type": ["string", "null"],
                        "description": "Optional new color for the polygon edges.",
                    },
                },
                "required": ["polygon_name", "polygon_type", "new_color"],
                "additionalProperties": False,
            },
        },
    },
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
                        "description": f"Optional CSS color for the arc (defaults to {DEFAULT_CIRCLE_ARC_COLOR})",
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
    {
        "type": "function",
        "function": {
            "name": "create_label",
            "description": (
                "Creates a text label anchored at a math-space coordinate "
                f"(max {LABEL_TEXT_MAX_LENGTH} chars, wraps every {LABEL_LINE_WRAP_THRESHOLD} chars)"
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
                        "description": "The mathematical expression represented as a string, e.g., '2*x + 3'. It may read parameters made with set_parameter, such as 'a*sin(b*x)' (write products explicitly: a*x); the plot follows them. A fractional power such as x^(1/3) is not real for x < 0; write cbrt(x) or nthroot(x, 3) for the real cube root (nthroot(x, 3)^2 for x^(2/3)).",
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
    {
        "type": "function",
        "function": {
            "name": "draw_parametric_function",
            "description": "Plots a parametric curve defined by x(t) and y(t) expressions. Use this for curves that cannot be expressed as y=f(x), such as circles, spirals, Lissajous figures, and other complex shapes. The parameter t ranges from t_min to t_max (default 0 to 2*pi for periodic curves).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "x_expression": {
                        "type": "string",
                        "description": "Mathematical expression for x as a function of t. Example: 'cos(t)' for a circle, 't*cos(t)' for a spiral. It may read parameters made with set_parameter ('a*cos(t)'); t is always the curve variable.",
                    },
                    "y_expression": {
                        "type": "string",
                        "description": "Mathematical expression for y as a function of t. Example: 'sin(t)' for a circle, 't*sin(t)' for a spiral.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name or label for the parametric curve. Useful for referencing later.",
                    },
                    "t_min": {"type": ["number", "null"], "description": "Minimum value of parameter t. Default is 0."},
                    "t_max": {
                        "type": ["number", "null"],
                        "description": "Maximum value of parameter t. Default is 2*pi (~6.283) for periodic curves.",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the plotted curve."},
                },
                "required": ["x_expression", "y_expression", "name", "t_min", "t_max", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_parametric_function",
            "description": "Removes the plotted parametric function with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name of the parametric function to delete."}
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_parametric_function",
            "description": "Updates editable properties of an existing parametric function (color, t_min, t_max). Provide null for fields to leave them unchanged.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the parametric function to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                    "new_t_min": {
                        "type": ["number", "null"],
                        "description": "Optional new minimum value of parameter t.",
                    },
                    "new_t_max": {
                        "type": ["number", "null"],
                        "description": "Optional new maximum value of parameter t.",
                    },
                },
                "required": ["name", "new_color", "new_t_min", "new_t_max"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_polar_function",
            "description": "Plots a polar curve r = f(θ): the points (r*cos(θ), r*sin(θ)) for θ from theta_min to theta_max, in radians, like a graphing calculator's polar mode. Use it for cardioids (1 + cos(θ)), roses (2*sin(3*θ)), limaçons (1 + 2*cos(θ)), spirals (θ or e^(0.1*θ)), lemniscates (sqrt(4*cos(2*θ))), circles (2*cos(θ)) and polar conics (1/(1 - 0.5*cos(θ))). A negative r is plotted on the opposite ray, as on calculators; where r is not real (a square root of a negative) the curve has a gap. The default range is 0 to 2π, which closes most curves; r = cos(p/q*θ) closes only after 2*q*π, so cos(θ/2) and sin(3*θ/2) need 0 to 4π and cos(2*θ/3) needs 0 to 6π, and a spiral needs as many turns as wanted (θ from 0 to 6π is three turns, at most 50π). This only draws the curve; set_coordinate_system with mode 'polar' shows a polar grid. The enclosed area is numeric_integrate of 0.5*r^2 over a θ interval that traces the region exactly once, which is not always the curve's full range: 0 to 2π for a cardioid (for a limaçon with an inner loop, such as 1 + 2*cos(θ), 0 to 2π adds the inner loop's area to the outer region's), 0 to π for the circle 2*cos(θ) and for the rose 2*sin(3*θ) (whose 0 to 2π traces it twice), -π/4 to π/4 for one lobe of the lemniscate sqrt(4*cos(2*θ)) (double it for both). For r^2 = f(θ) give r_expression sqrt(f(θ)); that is the whole curve when f(θ + π) = f(θ), as for cos(2*θ) or sin(2*θ), otherwise also draw -sqrt(f(θ)) for the other half. Polar curves cannot be moved with translate_object; draw a new one instead.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "r_expression": {
                        "type": "string",
                        "description": "Only the right-hand side of r = ..., in θ (or the word theta), with every function in parentheses and products written explicitly: '1 + cos(θ)', '2*sin(3*θ)', 'e^(0.1*θ)', 'sqrt(4*cos(2*θ))' (the lemniscate r^2 = 4cos(2θ)), '2/(1 - cos(θ))'. Write sin(θ)^2, not sin^2θ. No other variable may appear, apart from parameters made with set_parameter ('a*(1 + cos(θ))').",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the curve. Null generates one (f_polar, g_polar, ...).",
                    },
                    "theta_min": {
                        "type": ["number", "null"],
                        "description": "Start of the θ range in radians. Null means 0.",
                    },
                    "theta_max": {
                        "type": ["number", "null"],
                        "description": "End of the θ range in radians. Null means theta_min + 2π (2π ~ 6.283 when theta_min is null).",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the curve."},
                },
                "required": ["r_expression", "name", "theta_min", "theta_max", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_polar_function",
            "description": "Removes the polar curve r(θ) with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the polar curve to delete."}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_polar_function",
            "description": "Updates editable properties of an existing polar curve r(θ): its color and its θ range (radians, at most 50π long). Provide null for fields to leave them unchanged. To change r(θ) itself, delete the curve and draw a new one.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the polar curve to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                    "new_theta_min": {
                        "type": ["number", "null"],
                        "description": "Optional new start of the θ range, in radians.",
                    },
                    "new_theta_max": {
                        "type": ["number", "null"],
                        "description": "Optional new end of the θ range, in radians.",
                    },
                },
                "required": ["name", "new_color", "new_theta_min", "new_theta_max"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_implicit_curve",
            "description": "Draws the curve of an equation in x and y (an implicit curve, as a graphing calculator draws conics and implicit relations): every point (x, y) where the left side equals the right side. Use it for circles (x^2 + y^2 = 25, (x - 1)^2 + (y + 2)^2 = 9), ellipses (x^2/9 + y^2/4 = 1), hyperbolas (x^2 - y^2 = 1, x*y = 4), parabolas opening sideways (x = y^2), vertical lines (x = 3), lines in standard form (2*x + 3*y = 6), cubics such as the folium x^3 + y^3 = 6*x*y and the elliptic curve y^2 = x^3 - x, and any relation that is not a function of x. For y = f(x) prefer draw_function. Write every function with parentheses and every product with *: sin(x), 2*x, x*y, (x + 1)*(y - 1); x^2 means x squared. A fractional power of a negative number is not real (x^(2/3) for x < 0): write cbrt(x) for the real cube root, as in the astroid cbrt(x)^2 + cbrt(y)^2 = 1. Parameters made with set_parameter may appear (x^2 + y^2 = r^2, y^2 = x^3 + a*x + b; create them first), and the curve follows their sliders. The curve is plotted over the visible view and follows pans and zooms; the result says which x and y range of it the view shows. An equation with no real points (x^2 + y^2 = -1) or a single point (x^2 + y^2 = 0) draws nothing. Implicit curves cannot be moved or used by find_intersections, arc_length or tangent lines; for the points where two curves meet use solve_system_of_equations with the equations. To shade where an inequality holds, use shade_inequality.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "description": "One equation in x and y with a single '=': 'x^2 + y^2 = 25', 'x^2/9 + y^2/4 = 1', 'y^2 = x^3 - x', 'x = 3', 'sin(x) = cos(y)'. Only x, y and parameters (set_parameter) may appear, with functions such as sin, cos, tan, exp, ln, log, sqrt, abs, cbrt. Write products with *: x*y, not xy.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the curve. Null generates one (c1, c2, ...).",
                    },
                    "color": {"type": ["string", "null"], "description": "Optional color for the curve."},
                },
                "required": ["equation", "name", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_implicit_curve",
            "description": "Removes the implicit curve (an equation in x and y drawn with draw_implicit_curve) with the given name from the canvas.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The name of the implicit curve to delete."}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_implicit_curve",
            "description": "Changes the color of an implicit curve drawn with draw_implicit_curve. To change its equation, delete the curve and draw a new one.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Existing name of the implicit curve to edit."},
                    "new_color": {"type": ["string", "null"], "description": "Optional new color for the curve."},
                },
                "required": ["name", "new_color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shade_inequality",
            "description": "Shades the region of the plane where inequalities in x and y hold, like a graphing calculator's inequality graphing: y > 2*x + 1, x^2 + y^2 <= 9, a system such as a linear programming feasible region (x + y <= 10, x >= 0, y >= 0), or regions combined with or (y < -1 or y > 1). The boundary is drawn solid where it belongs to the region (<=, >=) and dashed where it does not (<, >). Combine inequalities with ',' or 'and' (all must hold) and 'or' (one must hold), with parentheses for groups: 'y > x^2 - 2 and (x < 0 or y < 1)'. A chain such as '-1 < x <= 2' or '1 < x + y < 4' has at most two signs, pointing the same way. Write every function with parentheses and every product with *: sin(x), 2*x, x*y; use cbrt(x) for real cube roots of negative x. Where a side is undefined (sqrt(x) for x < 0) the inequality does not hold. Parameters made with set_parameter may appear (y > a*x + b; create them first), and the region follows their sliders. The region is plotted over the visible view and follows pans and zooms; the result gives the share of the view it covers. It is a colored area: delete it with delete_colored_area and change its color or opacity with update_colored_area. For a region bounded by named shapes or functions use create_colored_area or create_region_colored_area; to find the x values where a one-variable inequality holds use solve.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "inequality": {
                        "type": "string",
                        "description": "Inequalities in x and y with <, <=, >, >= (or ≤, ≥), joined by ',', 'and', 'or' and parentheses: 'y > 2*x + 1', 'x^2 + y^2 <= 9', 'x + y <= 10, x >= 0, y >= 0', 'y < -1 or y > 1'. No '=' alone and no '!='; for the curve of an equation use draw_implicit_curve.",
                    },
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the region. Null generates one (R1, R2, ...).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional fill color (the boundary uses it too).",
                    },
                    "opacity": {
                        "type": ["number", "null"],
                        "description": "Optional fill opacity between 0 and 1. Null means 0.3.",
                    },
                },
                "required": ["inequality", "name", "color", "opacity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_parameter",
            "description": "Creates a parameter (a named number with a slider) or changes its value, slider range or step. Parameter names can then be used in function expressions (y = a*x^2 + b, products written explicitly), piecewise pieces, parametric and polar curves, implicit curves and shaded inequalities, create_point / update_point coordinates and the create_circle radius given as text ('a', 'a^2'); those objects follow the parameter when it changes. Create the parameter before drawing with it. Null keeps the current value, range or step; a new parameter defaults to value 1, range -10 to 10, step 0.1. A value outside the min/max given in the same call is refused; a value outside the stored range widens it. Names: letters, digits and _, starting with a letter (a, b2, k_1, ω); not x, y, θ, theta, e, i, pi or a function name (t in a parametric curve is always the curve variable). Returns the value, range, step and the objects that use it.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The parameter name, such as 'a' or 'k'"},
                    "value": {
                        "type": ["number", "null"],
                        "description": "The value (null keeps the current value; 1 for a new parameter, clamped into its range)",
                    },
                    "min": {
                        "type": ["number", "null"],
                        "description": "The slider minimum (null keeps it; -10 for a new parameter)",
                    },
                    "max": {
                        "type": ["number", "null"],
                        "description": "The slider maximum (null keeps it; 10 for a new parameter)",
                    },
                    "step": {
                        "type": ["number", "null"],
                        "description": "The slider step, positive (null keeps it; 0.1 for a new parameter)",
                    },
                },
                "required": ["name", "value", "min", "max", "step"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "animate_parameter",
            "description": "Animates a parameter made with set_parameter: its value moves linearly from start to end over duration_seconds, and everything using it follows (sweep a from 0 to 2*pi). repeat 'once' stops at end, 'loop' starts again from start, 'bounce' goes back and forth; 'stop' stops the animation of the named parameter (or of every parameter when name is null) and keeps the current values. The call returns at once while the animation runs on the canvas; the whole animation is one undo step.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "The parameter to animate (null only with repeat 'stop', to stop every animation)",
                    },
                    "start": {
                        "type": ["number", "null"],
                        "description": "The start value (null: the slider minimum)",
                    },
                    "end": {
                        "type": ["number", "null"],
                        "description": "The end value (null: the slider maximum)",
                    },
                    "duration_seconds": {
                        "type": ["number", "null"],
                        "description": "Seconds from start to end, more than 0 and at most 600 (null: 4)",
                    },
                    "repeat": {
                        "type": ["string", "null"],
                        "enum": ["once", "loop", "bounce", "stop", None],
                        "description": "once (default), loop, bounce, or stop",
                    },
                },
                "required": ["name", "start", "end", "duration_seconds", "repeat"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_parameter",
            "description": "Deletes a parameter (slider). Refused while objects use it; the error names them, so delete or redefine them first.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "description": "The parameter name"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draw_tangent_line",
            "description": "Draws a tangent line segment to a curve at a specified point. For functions y=f(x), the parameter is the x-coordinate. For parametric curves, it's the t value. For polar curves r(θ), it's θ in radians. For circles, it's the angle in radians from the positive x-axis. For ellipses, it's the parametric angle t in radians, measured from the ellipse's own (rotated) x-axis: point = center + R(rotation) * (radius_x*cos(t), radius_y*sin(t)). For a function it fails, creating nothing, where the function is undefined, infinite or at a vertical asymptote, or where the line would be too large (|f(x)| above 1e12) or too steep (slope above 1e12 next to a vertical asymptote) to draw.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": "string",
                        "description": "Name of the curve to draw tangent to (function, parametric function, polar function, circle, or ellipse)",
                    },
                    "parameter": {
                        "type": "number",
                        "description": "Position on curve: x-coordinate for functions, t-value for parametric curves, θ (radians) for polar curves, angle (radians) for circles, or parametric angle t (radians, in the ellipse's rotated frame) for ellipses",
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
            "description": "Draws a normal line segment (perpendicular to tangent) to a curve at a specified point. For functions y=f(x), the parameter is the x-coordinate. For parametric curves, it's the t value. For polar curves r(θ), it's θ in radians. For circles, it's the angle in radians from the positive x-axis. For ellipses, it's the parametric angle t in radians, measured from the ellipse's own (rotated) x-axis: point = center + R(rotation) * (radius_x*cos(t), radius_y*sin(t)). For a function it fails, creating nothing, where the function is undefined, infinite or at a vertical asymptote, or where the line would be too large (|f(x)| above 1e12) or too steep (slope above 1e12 next to a vertical asymptote) to draw.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": "string",
                        "description": "Name of the curve to draw normal to (function, parametric function, polar function, circle, or ellipse)",
                    },
                    "parameter": {
                        "type": "number",
                        "description": "Position on curve: x-coordinate for functions, t-value for parametric curves, θ (radians) for polar curves, angle (radians) for circles, or parametric angle t (radians, in the ellipse's rotated frame) for ellipses",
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
            "name": "construct_midpoint",
            "description": "Constructs a point at the midpoint of a segment or between two named points. Provide either 'segment_name' or both 'p1_name' and 'p2_name'.",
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
            "description": "Constructs the perpendicular bisector of a segment. Creates a new segment that passes through the midpoint and is perpendicular to the original.",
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
            "description": "Drops a perpendicular from a point to a segment. Creates the foot point on the line and a segment from the original point to the foot.",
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
            "description": "Constructs a segment along the bisector of an angle. Provide either 'angle_name' for an existing angle, or 'vertex_name', 'p1_name', 'p2_name' to define the angle by three points.",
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
            "description": "Constructs a segment through a point that is parallel to a given segment. The new segment is centered on the specified point.",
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
            "description": "Constructs the circumscribed circle (circumcircle) of a triangle or three points. The circumcircle passes through all three vertices. Provide either triangle_name or all three point names.",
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
            "description": "Constructs the inscribed circle (incircle) of a triangle. The incircle is tangent to all three sides of the triangle.",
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
    {
        "type": "function",
        "function": {
            "name": "evaluate_expression",
            "description": "Calculate or evaluate a mathematical expression and return its decimal value (for an exact fraction or radical, use simplify). Use for arithmetic (+, -, *, /, ^, and % for the remainder: 17 % 5 = 2; % never means percent), algebra, complex numbers (3 + 4i) and math functions. Supports variables (x, y), constants (e, pi, i), and functions: sin, cos, tan, sqrt, cbrt, nthroot (real n-th root, so nthroot(-8, 3) = -2), log, log10, log2, factorial, arrangements, permutations, combinations, asin, acos, atan, atan2 (atan2(y, x) is the angle of the point (x, y), between -pi and pi), sec, csc, cot, asec, acsc, acot, sinh, cosh, tanh, asinh, acosh, atanh, exp, abs, sign, pow, mod (remainder with the sign of the divisor, like %, so mod(-7, 3) = 2), gamma, erf, re, im, arg (angle of a complex number, between -pi and pi), conj, det, bin, round, ceil, floor, trunc, max, min, sum, gcd, lcm, is_prime, prime_factors, mod_pow, mod_inverse, next_prime (smallest prime >= n, so next_prime(7) = 7), prev_prime (largest prime <= n), totient, divisors, mean, median, mode, stdev, variance (of a sample, dividing by n - 1), pstdev, pvariance (of a population, dividing by n), random, randint. Also supports sequence/series helpers such as summation('n^2','n',0,50), product('n+1','n',0,10), arithmetic_sum(1,2,20), geometric_sum(3,0.5,15), geometric_sum_infinite(3,0.5), ratio_test('1/factorial(n)','n'), root_test('(1/2)^n','n'), and p_series_test(2). Numbers like 2e-3 are scientific notation (0.002); write 2*e for a multiple of Euler's number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to be evaluated. Example: '5*x - 1' or 'sin(x)'. A plotted function, piecewise ones included, is read by name, as f(3) or 2*f(x) + g(1), and a point's coordinates as A.x and A.y: '3*A.x + 10', 'f(A.x)', 'sqrt((A.x-B.x)^2 + (A.y-B.y)^2)'.",
                    },
                    "variables": {
                        "type": ["object", "null"],
                        "description": "Dictionary containing key-value pairs of the variables and values to be substituted in the expression. Example: {'x': 2, 'y': 3}",
                    },
                },
                "required": ["expression", "variables"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_linear_algebra_expression",
            "description": "Evaluates matrix/vector/scalar expressions (linear algebra). Use for determinant, inverse, transpose, matrix multiplication, and eigen computations with named objects. Decompositions: eigs(A) returns {values, eigenvectors}, lup(A) returns {L, U, p} with P*A = L*U, where p[j] is the row of P that holds the 1 of column j (row i of A is row p[i] of L*U), qr(A) returns {Q, R}. rref(A) returns the reduced row echelon form (pivots below a 1e-10 relative tolerance count as zero; rref(A, tol) sets an absolute tolerance) and rank(A) the matrix rank.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "objects": {
                        "type": "array",
                        "minItems": 1,
                        "description": "List of named linear algebra objects available to the expression evaluator.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Identifier used to reference the object inside the expression. Must start with a letter or underscore.",
                                },
                                "value": {
                                    "description": "Scalar, vector, or matrix definition for the object.",
                                    "anyOf": [
                                        {"type": "number"},
                                        {"type": "array", "minItems": 1, "items": {"type": "number"}},
                                        {
                                            "type": "array",
                                            "minItems": 1,
                                            "items": {"type": "array", "minItems": 1, "items": {"type": "number"}},
                                        },
                                    ],
                                },
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "expression": {
                        "type": "string",
                        "description": "Math.js compatible expression composed of the provided object names and supported linear algebra functions. Example: 'A + B', 'inv(A) * b', 'rref(A)' or 'qr(A)'.",
                    },
                },
                "required": ["objects", "expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert",
            "description": "Converts a numeric value between units (e.g., degrees to radians, km to m, Fahrenheit to Celsius), given as math.js unit names: deg, rad, km, m, degF, degC (plain F and C are farad and coulomb). For Cartesian/polar coordinate conversion, use convert_coordinates instead.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "The value to be converted"},
                    "from_unit": {
                        "type": "string",
                        "description": "The unit to convert from, as a math.js unit name (e.g. 'degF', 'km', 'deg')",
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "The unit to convert to, as a math.js unit name (e.g. 'degC', 'm', 'rad')",
                    },
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "limit",
            "description": "Computes the limit of a function as it approaches a value. If the symbolic limit does not finish (e.g. abs(x)/x), returns an error with a numeric estimate where one is clear",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'log(x)^2'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the limit is computed.",
                    },
                    "value_to_approach": {"type": "string", "description": "The value the variable approaches."},
                },
                "required": ["expression", "variable", "value_to_approach"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "derive",
            "description": "Computes the derivative of a function with respect to a variable",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: '2*x + 3'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the derivative is computed.",
                    },
                },
                "required": ["expression", "variable"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "integrate",
            "description": "Computes the integral of a function with respect to a variable. Specify the lower and upper bounds only for definite integrals.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: '2*x + 3'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": "string",
                        "description": "The variable with respect to which the integral is computed. Example: 'x'",
                    },
                    "lower_bound": {"type": ["number", "null"], "description": "The lower bound of the integral."},
                    "upper_bound": {"type": ["number", "null"], "description": "The upper bound of the integral."},
                },
                "required": ["expression", "variable", "lower_bound", "upper_bound"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "numeric_integrate",
            "description": "Numerically approximate a definite integral over finite bounds using trapezoid, midpoint, or Simpson's rule. Returns value, error_estimate and steps. Equal bounds give 0; reversed bounds give the negated value. An integrand that is singular or undefined inside the interval (1/x across 0, tan(x) across pi/2) is an error, since the integral is improper and may diverge: integrate each side separately. Where the integrand is undefined at a bound (ln(x) at 0), the midpoint rule is used and the result carries a warning that the value is approximate.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Integrand expression such as 'sin(x)' or 'x^2 + 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "Integration variable, typically 'x'."},
                    "lower_bound": {"type": "number", "description": "Lower finite bound of integration."},
                    "upper_bound": {"type": "number", "description": "Upper finite bound of integration."},
                    "method": {
                        "type": ["string", "null"],
                        "enum": ["trapezoid", "midpoint", "simpson", None],
                        "description": "Numeric integration method. Null defaults to 'simpson'.",
                    },
                    "steps": {
                        "type": ["integer", "null"],
                        "description": "Number of subintervals. Must be a positive integer and <= 10000. Null defaults to 200.",
                    },
                },
                "required": ["expression", "variable", "lower_bound", "upper_bound", "method", "steps"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arc_length",
            "description": "Measures the length of a curve between two parameter values (arc length), numerically, with an error estimate, like a graphing calculator's arc( command: a function y = f(x) from x = a to b, a parametric curve (x(t), y(t)) from t = a to b (the distance travelled along a path), a polar curve r(θ) from θ = a to b (perimeter of a cardioid, length of a spiral), or a plotted curve by name (also a circle or ellipse, giving its perimeter, or a circle arc). Give exactly one curve: curve_name, function_string, x_expression with y_expression, or r_expression; the other curve fields are null. Expressions use the draw tools' syntax: every function with parentheses and every product with * (sin(x), 2*x, x*e^x, e^x or exp(x), |x| or abs(x), sqrt(x), cbrt(x) for a real cube root). Bounds are in radians and may be numbers or constant expressions such as 'pi/2' or '2*pi'. A range that traces a closed curve more than once (r = cos(θ) or 2*sin(3*θ) on 0 to 2π, which trace twice) returns traced_times and length_of_one_trace, the length of one period: the curve's perimeter unless the path runs back over itself (x = sin(t)^2, y = cos(t)^2 runs along a segment and back, so the curve is half as long). A curve that breaks (a jump, or a vertical asymptote such as 1/x across 0) or has no real point somewhere on the range is refused: measure each piece separately. For the length of a segment, side or polygon use the canvas coordinates instead; for a 1-D distance travelled from a velocity v(t), use numeric_integrate of abs(v(t)), and from velocity components dx/dt and dy/dt, numeric_integrate of sqrt((dx/dt)^2 + (dy/dt)^2): this tool takes positions, not velocities. For an exact closed form, integrate sqrt(1 + f'(x)^2) (or sqrt(x'(t)^2 + y'(t)^2)) with integrate and compare it with this length.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "curve_name": {
                        "type": ["string", "null"],
                        "description": "Name of a plotted function, piecewise function, parametric or polar curve, circle, circle arc or ellipse, as the canvas shows it. Null when the curve is given by expression.",
                    },
                    "function_string": {
                        "type": ["string", "null"],
                        "description": "y = f(x) as an expression in x, such as 'x^2' or 'sin(x)' (a leading 'y =' is allowed). Null otherwise.",
                    },
                    "x_expression": {
                        "type": ["string", "null"],
                        "description": "x(t) of a parametric curve, in t, such as 'cos(t)^3'. Give y_expression too. Null otherwise.",
                    },
                    "y_expression": {
                        "type": ["string", "null"],
                        "description": "y(t) of a parametric curve, in t, such as 'sin(t)^3'. Null otherwise.",
                    },
                    "r_expression": {
                        "type": ["string", "null"],
                        "description": "r(θ) of a polar curve, in θ or the word theta, such as '1 + cos(θ)'. Null otherwise.",
                    },
                    "lower_bound": {
                        "type": ["number", "string", "null"],
                        "description": "Start of the x, t or θ range: a number or a constant expression such as '0' or 'pi/2', in radians. Null uses the plotted curve's own start (0 for a parametric or polar expression); a function_string needs both bounds.",
                    },
                    "upper_bound": {
                        "type": ["number", "string", "null"],
                        "description": "End of the x, t or θ range: a number or a constant expression such as '2*pi', in radians. Null uses the plotted curve's own end (2π for a parametric or polar expression).",
                    },
                },
                "required": [
                    "curve_name",
                    "function_string",
                    "x_expression",
                    "y_expression",
                    "r_expression",
                    "lower_bound",
                    "upper_bound",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simplify",
            "description": "Simplifies a mathematical expression. Numbers stay exact, so it also gives exact answers to arithmetic: '1/3 + 1/4' gives 7/12, 'sqrt(12)' gives 2*sqrt(3) and '0.1 + 0.2' gives 3/10. Use it when the user wants an exact fraction or radical rather than a decimal. For the closed form of a sum or series, give the sum alone as summation(term, k, a, b): 'summation(k^2, k, 1, n)' gives n*(n+1)*(2*n+1)/6, 'summation(1/k^2, k, 1, Infinity)' gives pi^2/6 and 'summation(r^k, k, 0, Infinity)' gives 1/(1-r) for -1 < r < 1; a divergent series is reported as such. The bounds are whole numbers, a symbol such as n (or 2n, n-1), or Infinity for the upper one. Write products with * (k*x, not kx) and factorials as k! or factorial(k).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'x^2 + 2*x + 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand",
            "description": "Expands a mathematical expression. Give variable to split a ratio of polynomials in that variable into partial fractions over the rationals, as calculators' expand(expr, x) does: 2/(x^2-1) gives 1/(x-1) - 1/(x+1), an improper fraction also gives its polynomial part ((x^2+1)/(x-1) gives x + 1 + 2/(x-1)), and a quadratic with no rational roots such as x^2+1 stays whole. Put a product in a denominator in parentheses, as in (3x+5)/((x+1)(x+2)); (3x+5)/(x+1)(x+2) is refused as ambiguous. Leave variable null for ordinary expansion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Examples: '(x+1)^2', '2/(x^2-1)', '(3x+5)/((x+1)(x+2))'. Standard syntax: call every function with parentheses (sin(x), ln(x)) and write products with * or a number before a letter (2x, x*e^x). A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {
                        "type": ["string", "null"],
                        "description": "The variable of a rational function to split into partial fractions, e.g. 'x'; null for ordinary expansion.",
                    },
                },
                "required": ["expression", "variable"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factor",
            "description": "Factors a mathematical expression.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression represented as a string. Example: 'x^2 - 1'. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve",
            "description": "Solves an equation, or an inequality in one variable, for a variable. Equations give the list of roots. Inequalities (<, <=, >, >=, also chained such as 1 < 2x+1 <= 5) give the solution set as inequalities and in interval notation, e.g. '2 < x < 3; interval notation: (2, 3)'. interval restricts the roots, or an inequality's answer, to an interval such as '[0, 2*pi]' (brackets are honoured: '[0, 2*pi)' leaves out 2*pi); leave it null unless the user names one. Without one, a periodic equation or inequality is answered on [-2*pi, 2*pi].",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equation": {
                        "type": "string",
                        "description": "The equation or inequality as a string. Examples: 'x^2 - 1 = 0', 'x^2 - 5x + 6 < 0', '|x - 1| >= 2', '(x-1)/(x+2) > 0'. Standard syntax only: call every function with parentheses (sin(x), ln(x)), write products with * or a number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x); other spellings are refused with a hint. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "The variable to solve for. Example: 'x'"},
                    "interval": {
                        "type": ["string", "null"],
                        "description": "Optional interval for the roots or the inequality's answer, e.g. '[0, 2*pi]' or '[0, 2*pi)'; null unless the user names one.",
                    },
                },
                "required": ["equation", "variable", "interval"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_system_of_equations",
            "description": "Solves a system of mathematical equations. Returns either plain text such as 'x = 1, y = 2' (or 'x1 = .., y1 = .., x2 = .., y2 = ..' for several solutions) or, when it falls back to the numeric solver, the solve_numeric JSON object whose 'solutions' list holds one {variable: value} entry per solution.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equations": {
                        "type": "array",
                        "description": "An array of mathematical equations represented as strings. Example: ['2*x/3 = y', 'x-2 = y']. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["equations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_numeric",
            "description": "Numerically solves a system of equations using multi-start Newton-Raphson. Use for transcendental, mixed nonlinear, or systems that can't be solved symbolically (e.g., sin(x) + y = 1, x^2 + y^2 = 4). Supports any number of variables. Returns multiple solutions when they exist.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "equations": {
                        "type": "array",
                        "description": "Array of equation strings. Use '=' for equations (e.g., ['sin(x) + y = 1', 'x^2 + y^2 = 4']). If no '=' is present, the expression is assumed equal to 0. Variables are auto-detected. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["equations"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_steps",
            "description": "Checks a derivation: given the expressions of a worked solution in order, each a rewrite of the one before (e.g. ['(x+1)^2 - 1', 'x^2 + 2x + 1 - 1', 'x^2 + 2x', 'x(x+2)']), says for each step whether it is equivalent to the previous one and names the first wrong step with a reason (the difference SymPy finds, and a point where the two steps take different values). Verdicts: equivalent, not_equivalent, undecided; a step that holds only where both are defined (log(x^2) to 2*log(x)) is equivalent with a note. Expressions only, 2 to 12 steps; equations and inequalities are not supported yet. Use it to check a user's working, or your own multi-step algebra before presenting it.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "minItems": 2,
                        "description": "The steps in order, one expression per step. Write a chain a = b = c as the separate steps a, b, c. Example: ['(x+1)^2 - 1', 'x^2 + 2x', 'x(x+2)']. Standard syntax only: call every function with parentheses (sin(x), ln(x)), write products with * or a number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x); other spellings are refused with a hint. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                        "items": {"type": "string"},
                    }
                },
                "required": ["steps"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "taylor_polynomial",
            "description": "Taylor polynomial of a function at a point up to a given order (a Maclaurin polynomial at 0), from the server's SymPy engine. Returns the polynomial in powers of (x - a), ready for draw_function (e.g. 'x - x^3/6 + x^5/120' for sin(x) at 0, order 5), the first omitted term (next_term) and a remainder_note on the size of the error. Refused where the function is not smooth at the point (abs(x), sqrt(x), 1/x or ln(x) at 0). Orders 0 to 10.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The function as an expression in the variable. Examples: 'e^x', 'sin(x)', 'ln(1+x)', '1/(1-x)'. Standard syntax only: call every function with parentheses (sin(x), ln(x)), write products with * or a number before a letter (2x, x*e^x), use e^x or exp(x), and |x| or abs(x), and put a product in a denominator in parentheses (1/((1-x)(1+x)), as 1/(1-x)(1+x) is ambiguous); other spellings are refused with a hint. A plotted function is read by name, as f(x) or f(x+h), and a point's coordinates as A.x and A.y.",
                    },
                    "variable": {"type": "string", "description": "The function's variable. Example: 'x'"},
                    "point": {
                        "type": "string",
                        "description": "The centre a: a real number or exact value such as '0', '1', '-2', '1/2' or 'pi/4'.",
                    },
                    "order": {"type": "integer", "description": "The highest power of (x - a), 0 to 10."},
                },
                "required": ["expression", "variable", "point", "order"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate_object",
            "description": "Moves/shifts/translates an existing drawable object or function by x and y offsets (dx, dy). A plot (bar chart or distribution) cannot be moved as a whole: plot it again at the new position.",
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
    {
        "type": "function",
        "function": {
            "name": "save_workspace",
            "description": "Saves the current workspace state (the canvas and the chat conversation so far) to a file. If no name is provided, saves to the current workspace file with timestamp. The workspace name MUST only contain alphanumeric characters, underscores, or hyphens (no spaces, dots, slashes, or other special characters).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name for the workspace. Must contain only alphanumeric characters, underscores, or hyphens (e.g., 'my_workspace', 'workspace-1', 'test123'). If not provided, saves to current workspace.",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_workspace",
            "description": "Loads a workspace's canvas from a file. If no name is provided, loads the (most recent) current workspace. The current chat is kept: a saved chat is only restored when the user types /load <name>. The workspace name MUST only contain alphanumeric characters, underscores, or hyphens (no spaces, dots, slashes, or other special characters).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional name of the workspace to load. Must contain only alphanumeric characters, underscores, or hyphens (e.g., 'my_workspace', 'workspace-1', 'test123'). If not provided, loads current workspace.",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_workspaces",
            "description": "Lists all saved workspaces. Only shows workspaces with valid names (containing only alphanumeric characters, underscores, or hyphens).",
            "strict": True,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_workspace",
            "description": "Delete a workspace by name. The workspace name MUST only contain alphanumeric characters, underscores, or hyphens (no spaces, dots, slashes, or other special characters).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the workspace to delete. Must contain only alphanumeric characters, underscores, or hyphens (e.g., 'my_workspace', 'workspace-1', 'test123').",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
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
    # START GRAPH FUNCTIONS
    {
        "type": "function",
        "function": {
            "name": "generate_graph",
            "description": "Generates a graph, tree or DAG (vertices joined by edges, optionally weighted or directed) on the canvas from vertices/edges or an adjacency matrix. Use it for any graph of vertices and edges, instead of building one from points and segments; not for plotting functions. Every edge takes the graph's direction. Parallel edges between the same two vertices share one segment or vector, which shows their cheapest weight (an unweighted edge counts as 1). Returns the created graph state and drawable names for follow-up highlighting; invalid input (an edge index that is not a vertex index, an unknown root, two vertices at the same coordinates, a tree that is not a tree, a dag with a cycle) returns an error.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": ["string", "null"]},
                    "graph_type": {
                        "type": "string",
                        "enum": ["graph", "tree", "dag"],
                        "description": "Type of graph to create. A tree must be connected with exactly one edge fewer than vertices and is undirected; a dag must have no directed cycle and is always directed.",
                    },
                    "directed": {
                        "type": ["boolean", "null"],
                        "description": "Whether a 'graph' is directed (default false). Ignored for trees (undirected) and dags (directed).",
                    },
                    "root": {
                        "type": ["string", "null"],
                        "description": "Root vertex for trees: a vertex name or 0-based index. Defaults to the first vertex no edge points to.",
                    },
                    "layout": {
                        "type": ["string", "null"],
                        "description": "Layout, used as given: 'tree' or 'hierarchical' for top-down tree display (default for trees), 'radial' for concentric rings from root, 'circular' for nodes on a circle, 'grid' for rectangular grid (each connected component side by side), 'force' for force-directed. When null, a graph whose edges form a tree gets the tree layout.",
                    },
                    "placement_box": {
                        "type": ["object", "null"],
                        "description": "Bounding box for vertex placement. Defined from bottom-left corner in math coordinates (y increases upward). Box spans from (x, y) to (x + width, y + height).",
                        "properties": {
                            "x": {"type": "number", "description": "Left edge X coordinate (bottom-left corner)"},
                            "y": {
                                "type": "number",
                                "description": "Bottom edge Y coordinate (bottom-left corner, in math coords where y increases upward)",
                            },
                            "width": {
                                "type": "number",
                                "description": "Box width extending rightward (positive X direction)",
                            },
                            "height": {
                                "type": "number",
                                "description": "Box height extending upward (positive Y direction)",
                            },
                        },
                        "required": ["x", "y", "width", "height"],
                        "additionalProperties": False,
                    },
                    "vertices": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": ["string", "null"],
                                    "description": "Point name for the vertex; used as given when not already taken, otherwise a name is generated.",
                                },
                                "x": {"type": ["number", "null"]},
                                "y": {"type": ["number", "null"]},
                                "color": {"type": ["string", "null"]},
                                "label": {"type": ["string", "null"]},
                            },
                            "required": ["name", "x", "y", "color", "label"],
                            "additionalProperties": False,
                        },
                        "description": "List of vertex descriptors. Vertex id is implied by array index starting at 0. A vertex with explicit x and y reuses a point already there; no two vertices may share coordinates. Vertices without coordinates are laid out, clear of existing points.",
                    },
                    "edges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source": {
                                    "type": "number",
                                    "description": "Source vertex index (integer, 0-based, matches vertices array order)",
                                },
                                "target": {
                                    "type": "number",
                                    "description": "Target vertex index (integer, 0-based, matches vertices array order)",
                                },
                                "weight": {"type": ["number", "null"]},
                                "name": {"type": ["string", "null"]},
                                "color": {"type": ["string", "null"]},
                                "directed": {
                                    "type": ["boolean", "null"],
                                    "description": "Ignored: every edge takes the graph's direction.",
                                },
                            },
                            "required": ["source", "target", "weight", "name", "color", "directed"],
                            "additionalProperties": False,
                        },
                        "description": "List of edge descriptors.",
                    },
                    "adjacency_matrix": {
                        "type": ["array", "null"],
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "Optional adjacency matrix (weights allowed). Rows/columns follow the order of the provided vertices array (0-based). Edges follow the graph's direction: for an undirected graph each nonzero pair gives one edge. A nonzero diagonal entry is a self-loop. 0 means no edge, so give a weight-0 edge in edges instead.",
                    },
                },
                "required": [
                    "name",
                    "graph_type",
                    "directed",
                    "root",
                    "layout",
                    "placement_box",
                    "vertices",
                    "edges",
                    "adjacency_matrix",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_graph",
            "description": "Deletes a graph or tree by name, with the vertex points and edges it created unless another object still uses them. Points and edges that existed before the graph and were reused as its vertices or edges stay, with their original labels.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_graph",
            "description": 'Analyzes an existing graph/tree: shortest path, minimum spanning tree, topological sort, BFS/DFS, bipartite, bridges, articulation points, Euler path/circuit, diameter, tree operations and convex hull. Use generate_graph first if the graph does not exist yet. Notes: a vertex name that is not in the graph returns {"error": ...} listing the vertices; unweighted edges count as weight 1 and parallel edges use the cheapest one; shortest_path supports negative weights on directed graphs (Bellman-Ford) and returns {"error": ...} for negative weights on undirected graphs or a reachable negative cycle; mst on a directed graph is the MST of the underlying undirected graph, and on a disconnected graph a minimum spanning forest with connected: false and a note; topological_sort needs a directed graph without cycles (errors name the cycle); diameter counts edges (weights are ignored) on the underlying undirected graph and returns path, length and connected (on a disconnected graph: connected: false, the largest component diameter and a note); bridges, articulation_points and bipartite on directed graphs use the underlying undirected graph; euler_status on directed graphs uses in/out-degree balance; lca, balance_children, invert_children and reroot need a tree (edges read as undirected); levels on a tree gives its depth levels and on any other graph the BFS distance levels from the root (following edge direction on a directed graph, with a note). The root defaults to the stored tree root, else on an undirected graph the first vertex, else on a directed graph the only vertex without incoming edges (an error asks for a root when there is not exactly one).',
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "graph_name": {
                        "type": "string",
                        "description": "Existing graph name to analyze (must exist on canvas).",
                    },
                    "operation": {
                        "type": "string",
                        "enum": [
                            "shortest_path",
                            "mst",
                            "topological_sort",
                            "bridges",
                            "articulation_points",
                            "euler_status",
                            "bipartite",
                            "bfs",
                            "dfs",
                            "levels",
                            "diameter",
                            "lca",
                            "balance_children",
                            "invert_children",
                            "reroot",
                            "convex_hull",
                            "point_in_hull",
                        ],
                    },
                    "params": {
                        "type": ["object", "null"],
                        "description": "Operation-specific parameters (start, goal, root, a, b, new_root, x, y for point_in_hull, etc.).",
                        "properties": {
                            "start": {
                                "type": ["string", "null"],
                                "description": "Start vertex for shortest_path, bfs, dfs.",
                            },
                            "goal": {"type": ["string", "null"], "description": "Goal vertex for shortest_path."},
                            "root": {
                                "type": ["string", "null"],
                                "description": "Root vertex for tree operations (an unknown name is an error).",
                            },
                            "a": {"type": ["string", "null"], "description": "First vertex for LCA."},
                            "b": {"type": ["string", "null"], "description": "Second vertex for LCA."},
                            "new_root": {
                                "type": ["string", "null"],
                                "description": "New root vertex for reroot operation.",
                            },
                            "x": {"type": ["number", "null"], "description": "X coordinate for point_in_hull."},
                            "y": {"type": ["number", "null"], "description": "Y coordinate for point_in_hull."},
                        },
                        "required": ["start", "goal", "root", "a", "b", "new_root", "x", "y"],
                        "additionalProperties": False,
                    },
                },
                "required": ["graph_name", "operation", "params"],
                "additionalProperties": False,
            },
        },
    },
    # END GRAPH FUNCTIONS
    # START RELATION INSPECTION
    {
        "type": "function",
        "function": {
            "name": "inspect_relation",
            "description": "Check and explain geometric relations between objects on the canvas. Supported: parallel, perpendicular, collinear, concyclic, equal_length, similar and congruent (two triangles or two rectangles), tangent, concurrent, point_on_line, point_on_circle, point_on_ellipse. Lengths compare relative to their size; directions within 0.01 degrees, the tolerance of the shape type flags. Use 'auto' to check all applicable relations.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "parallel",
                            "perpendicular",
                            "collinear",
                            "concyclic",
                            "equal_length",
                            "similar",
                            "congruent",
                            "tangent",
                            "concurrent",
                            "point_on_line",
                            "point_on_circle",
                            "point_on_ellipse",
                            "auto",
                        ],
                    },
                    "objects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Names of objects to check, e.g. ['s1', 's2']",
                    },
                    "object_types": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["point", "segment", "vector", "circle", "ellipse", "triangle", "rectangle"],
                        },
                        "description": "Type of each object in same order as objects",
                    },
                },
                "required": ["operation", "objects", "object_types"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_intersections",
            "description": "Finds the intersection points of two objects on the canvas: any mix of segments, vectors, circles, circle arcs, ellipses (rotated too), functions, piecewise functions, parametric and polar curves (two of them too) and polygons (triangles, rectangles, any polygon, as one object made of its edges). Exact formulas for lines, circles and line/ellipse; a numeric search otherwise. Two parametric or polar curves are intersected by sampling, which can occasionally miss a crossing on long or intricate curves (the result always says so); narrow a curve's t or θ range to check a region. Returns each point's x and y (about 10 significant digits, sorted by x then y), params telling where it lies on each object (t on a segment or vector: 0 at its first point, 1 at its second; t on a parametric curve; theta on a polar curve; angle in radians on a circle, arc or ellipse, the parameter draw_tangent_line takes; edge index and t on a polygon), on a polygon the edges (segment names) it lies on and the vertex when it is one (a crossing at a vertex is one point), tangent=true where the objects touch (at a polygon vertex: the polygon stays on one side, e.g. a line touching a corner from outside), and count. Objects that coincide over a stretch (collinear overlapping segments, identical circles, arcs of one circle, a function along a segment, a segment along a polygon edge, one curve drawn twice) are reported in overlaps, not as points. A function counts only where it is plotted (its bounds, else the visible x range, reported as x_range). At most 50 points; truncated=true means there were more. Optionally places a labelled point at each intersection (one undo step); the result then lists point_names, created_point_names (points this call added) and reused_point_names (points that already existed there and belong to the user's drawing: never delete those to undo this call). For two plotted functions only, find_function_features works too.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "object_names": {
                        "type": "array",
                        "description": "Names of exactly two objects to intersect (segments, vectors, circles, circle arcs, ellipses, functions, piecewise functions, parametric or polar curves or polygons).",
                        "items": {"type": "string"},
                    },
                    "extend_lines": {
                        "type": ["boolean", "null"],
                        "description": "If true, segments and vectors count as the whole infinite lines through them. Null or false counts only points on the segments themselves.",
                    },
                    "place_points": {
                        "type": ["boolean", "null"],
                        "description": "If true, place a point at each intersection (reusing a point already there) and report its name. Null or false only reports the values.",
                    },
                },
                "required": ["object_names", "extend_lines", "place_points"],
                "additionalProperties": False,
            },
        },
    },
    # END RELATION INSPECTION
    # START PLOT FUNCTIONS
    {
        "type": "function",
        "function": {
            "name": "plot_distribution",
            "description": "Plots a probability distribution on the canvas and reports the probability of the shaded range (shaded_probability, shaded_range). Continuous distributions (normal, uniform, exponential, t, chi_squared, f): representation 'continuous' draws the density curve and shades the area under it over shade_bounds; 'discrete' draws bar_count bars as tall as the density. Discrete distributions (binomial, poisson, geometric) always draw one bar per value k, as tall as P(X = k), and shading highlights the bars of the values in shade_bounds (the others are gray). The curve or bars cover plot_bounds clipped to the distribution's support. For a probability without a picture use compute_distribution. Creates a tracked plot composite for reliable deletion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, a name will be generated.",
                    },
                    "representation": {
                        "type": "string",
                        "enum": ["continuous", "discrete"],
                        "description": "Plot representation. 'continuous' draws a smooth curve. 'discrete' draws bars (rectangles). Discrete distributions are always drawn as bars.",
                    },
                    "distribution_type": _distribution_type_schema("plot"),
                    "distribution_params": _distribution_params_schema(),
                    "plot_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional drawing range (x values). If null, or either side is null, that side defaults to the distribution's main range (normal: mean +/- 4*sigma; binomial: about mean +/- 5 sd within 0..n), widened to take in shade_bounds. Clipped to the support; for a discrete distribution, the whole values inside get a bar (at most 500).",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Optional left end of the drawing range. Null: the distribution's default.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Optional right end of the drawing range. Null: the distribution's default.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "shade_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional range to shade, giving shaded_probability = P(left_bound <= X <= right_bound). A null side is open (P(X >= a) has a null right_bound). If the whole object is null: a continuous curve is shaded over its drawing range and bars are not highlighted. For a discrete distribution the whole values inside count, both ends included: P(X < 5) is right_bound 4, P(X > 2) is left_bound 3.",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Left end of the shaded range; null for no lower end.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Right end of the shaded range; null for no upper end.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "curve_color": {"type": ["string", "null"], "description": "Optional color for the plotted curve."},
                    "fill_color": {
                        "type": ["string", "null"],
                        "description": "Optional fill color for the area under the curve. Defaults to the standard area fill color.",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional fill opacity (0 to 1). Defaults to the standard area opacity.",
                    },
                    "bar_count": {
                        "type": ["number", "null"],
                        "description": "Continuous distributions drawn as bars only: number of bars across the drawing range, a whole number from 1 to 500. If null, 24 is used. Ignored for discrete distributions (one bar per value).",
                    },
                },
                "required": [
                    "name",
                    "representation",
                    "distribution_type",
                    "distribution_params",
                    "plot_bounds",
                    "shade_bounds",
                    "curve_color",
                    "fill_color",
                    "fill_opacity",
                    "bar_count",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_bars",
            "description": "Plots a bar chart from tabular data (values with labels). Creates a tracked plot composite for reliable deletion.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, a name will be generated.",
                    },
                    "values": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Bar heights (math-space units), finite numbers; a zero value draws a zero-height bar that keeps its labels. Must have at least one entry.",
                    },
                    "labels_below": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Label under each bar. Must have one label per value.",
                    },
                    "labels_above": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Optional label above each bar (for example, formatted values). If provided, must have one label per value.",
                    },
                    "bar_spacing": {
                        "type": ["number", "null"],
                        "description": "Optional spacing between bars in math-space units. Defaults to 0.2.",
                    },
                    "bar_width": {
                        "type": ["number", "null"],
                        "description": "Optional bar width in math-space units. Defaults to 1.0.",
                    },
                    "stroke_color": {"type": ["string", "null"], "description": "Optional stroke color for each bar."},
                    "fill_color": {"type": ["string", "null"], "description": "Optional fill color for each bar."},
                    "fill_opacity": {"type": ["number", "null"], "description": "Optional fill opacity (0 to 1)."},
                    "x_start": {
                        "type": ["number", "null"],
                        "description": "Optional left x coordinate for the first bar. Defaults to 0.",
                    },
                    "y_base": {
                        "type": ["number", "null"],
                        "description": "Optional baseline y coordinate for bars. Defaults to 0.",
                    },
                },
                "required": [
                    "name",
                    "values",
                    "labels_below",
                    "labels_above",
                    "bar_spacing",
                    "bar_width",
                    "stroke_color",
                    "fill_color",
                    "fill_opacity",
                    "x_start",
                    "y_base",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_histogram",
            "description": "Draws a histogram of raw data values: the values are counted into equal-width bins and each bin is drawn as a bar standing on y = 0 (for counts already grouped into categories, use plot_bars). Bins are [a, b), as on a graphing calculator: a value on an edge belongs to the bin it starts (only the right end of the last of a fixed number of bins counts in that bin). Give any of bin_start, bin_width and bin_count; missing ones come from the data: Sturges' rule (ceil(log2 n) + 1 bins) with a round width (1, 2, 2.5 or 5 times a power of ten), the start a multiple of the width at or below the smallest value, and enough bins to hold the largest value. For calculator-style bins (Xmin, Xscl) give bin_start and bin_width. At most 1000 values and 200 bins. Bar heights are in y units on the canvas's single scale (count, or density = count / (n * bin_width) for overlaying plot_distribution). Returns plot_name, n, bin_start, bin_width, bin_count, edges (bin_count + 1 numbers), counts, heights (density only), and excluded_count with a note when fixed bins leave values out. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'histogram' (with a number when taken) is used.",
                    },
                    "data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The raw values, finite numbers, 1 to 1000 of them; each value counts once (not a frequency table).",
                    },
                    "bin_start": {
                        "type": ["number", "null"],
                        "description": "Left edge of the first bin. Null: a multiple of the bin width at or below the smallest value (the smallest value itself when only bin_count is given). Values below it are not counted.",
                    },
                    "bin_width": {
                        "type": ["number", "null"],
                        "description": "Width of every bin, > 0. Null: from bin_count, or a round width from Sturges' rule.",
                    },
                    "bin_count": {
                        "type": ["integer", "null"],
                        "description": "Number of bins, 1 to 200. Null: enough bins to reach the largest value. With bin_width also given the bins are fixed and values beyond them are not counted.",
                    },
                    "normalize": {
                        "type": ["string", "null"],
                        "enum": ["count", "density", None],
                        "description": "Bar height: 'count' (default when null) or 'density' (count / (n * bin_width), so the bars' area is 1 when every value falls in a bin and a normal curve from plot_distribution overlays them).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional bar fill color. Defaults to light blue; bars are always outlined.",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional bar fill opacity, 0 to 1. Defaults to 0.6.",
                    },
                },
                "required": [
                    "name",
                    "data",
                    "bin_start",
                    "bin_width",
                    "bin_count",
                    "normalize",
                    "color",
                    "fill_opacity",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_box",
            "description": "Draws a horizontal box-and-whisker plot of raw data values along the x axis. The quartiles are the same as compute_descriptive_statistics gives (median of each half, the half excluding the median when n is odd). With show_outliers (default), values more than 1.5 * IQR below Q1 or above Q3 are outliers drawn as dots and the whiskers reach the most extreme values inside those fences (a value on a fence is inside); otherwise the whiskers reach the minimum and maximum. At most 1000 values. By default the box is 0.2 times the whisker span tall and is placed below the x axis and below any existing box plot, so box plots of several data sets stack. Returns plot_name, n, min, q1, median, q3, max, iqr, whisker_low, whisker_high, y_position, box_height and, with outliers shown, lower_fence, upper_fence, outlier_count and outliers (the 20 smallest). Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'box_plot' (with a number when taken) is used.",
                    },
                    "data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The raw values, finite numbers, 1 to 1000 of them.",
                    },
                    "y_position": {
                        "type": ["number", "null"],
                        "description": "y of the box's centre line. Null: just below the x axis and below every existing box plot.",
                    },
                    "box_height": {
                        "type": ["number", "null"],
                        "description": "Box height in y units, > 0. Null: 0.2 times the whisker span (1 when all values are equal).",
                    },
                    "show_outliers": {
                        "type": ["boolean", "null"],
                        "description": "Whether to mark values beyond the 1.5 * IQR fences as outliers. Null means true.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color of the outline, median, whiskers and outliers. The box fill uses it too, at fill_opacity (light blue when null).",
                    },
                    "fill_opacity": {
                        "type": ["number", "null"],
                        "description": "Optional box fill opacity, 0 to 1. Defaults to 0.3.",
                    },
                },
                "required": ["name", "data", "y_position", "box_height", "show_outliers", "color", "fill_opacity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_scatter",
            "description": "Draws a scatter plot: one dot per (x_data[i], y_data[i]) pair, as a single plot object rather than named points (use create_point for points to build on). At most 1000 pairs. x and y share the canvas's single scale. Returns plot_name, n, x_min, x_max, y_min, y_max and r (Pearson's correlation, null for one pair or a constant list). For a trend line, call fit_regression on the same data with show_points false. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'scatter_plot' (with a number when taken) is used.",
                    },
                    "x_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The x values, finite numbers, 1 to 1000 of them.",
                    },
                    "y_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "The y values, as many as x_data.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional dot color. Defaults to the point color.",
                    },
                },
                "required": ["name", "x_data", "y_data", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_sequence",
            "description": "Plots a sequence u(n): one dot at (n, u(n)) for each whole n from start to end (at most 1000 terms), as a single plot object, and returns the terms (floating-point numbers). The index is always n. Explicit terms are an expression in n, such as 1/n, (-1)^n/n, 2^n or factorial(n), with initial_terms null. Recursive terms name the previous terms as u(n-1) and u(n-2) (and may use n), such as u(n-1) + u(n-2) with initial_terms [1, 1], or 0.5*u(n-1) + 1 with initial_terms [0]; initial_terms is [u(start)] when only u(n-1) is used, [u(start), u(start+1)] in that order when u(n-2) is. Give u(n) = f(u(n-1)), not u(n+1) = f(u(n)). Use numbers, not parameters (3*u(n-1), not r*u(n-1)). The orbit of an iteration x -> g(x) against n is the recursion g(u(n-1)); its cobweb is plot_cobweb. Returns plot_name, kind, start, end, terms (first_terms and last_terms beyond 50 terms), min, max and trend (increasing, decreasing, constant or neither); undefined terms are left out (undefined_at), and a recursion stops at its first undefined term (stopped_at). For the limit as n goes to infinity call limit; for a sum of terms call evaluate_expression with summation. Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'sequence' is used ('sequence_1' and so on when that name is in use).",
                    },
                    "expression": {
                        "type": "string",
                        "description": "u(n) in n, or in u(n-1), u(n-2) and n for a recursion, e.g. '1/n' or 'u(n-1) + u(n-2)'. A leading 'u(n) =' is allowed.",
                    },
                    "start": {"type": "integer", "description": "The first index n (a whole number)."},
                    "end": {"type": "integer", "description": "The last index n, at least start."},
                    "initial_terms": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "For a recursion: [u(start)], or [u(start), u(start+1)] in that order when u(n-2) is used. Null for an explicit u(n).",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional dot color. Defaults to the point color.",
                    },
                },
                "required": ["name", "expression", "start", "end", "initial_terms", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_cobweb",
            "description": "Iterates x(k+1) = g(x(k)) from x0 and draws its cobweb (web) diagram: the curve y = g(x), the line y = x, and the path from (x0, 0) up to the curve, across to the line, and so on, as a single plot object. g is an expression in x, such as cos(x) or 3.2*x*(1-x) (plain numbers, like 3.2, in place of parameters). steps: the iterations drawn, 1 to 500 (default 20). Returns plot_name, steps, orbit (x0, x1, ... as drawn; first and last values beyond 50) and behaviour, judged on up to 2000 iterations (iterations gives the count): fixed_point (fixed_point, slope g'(x) at it, stable: true when |slope| < 1), cycle (period, cycle, multiplier, stable), escapes (escaped_at), diverges (steady growth), undefined (g undefined at undefined_input, at iteration undefined_at) or none (pattern: monotone, shrinking or irregular), with a note to report. To plot the orbit against k, use plot_sequence with the recursion g(u(n-1)). Delete it with delete_plot.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional plot name. If null, 'cobweb' is used ('cobweb_1' and so on when that name is in use).",
                    },
                    "function": {
                        "type": "string",
                        "description": "g(x), an expression in x, e.g. 'cos(x)'. A leading 'g(x) =', 'f(x) =' or 'y =' is allowed.",
                    },
                    "x0": {"type": "number", "description": "The starting value x0."},
                    "steps": {
                        "type": ["integer", "null"],
                        "description": "Number of iterations, 1 to 500. Null for 20.",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Optional color of the web. Defaults to red.",
                    },
                },
                "required": ["name", "function", "x0", "steps", "color"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_plot",
            "description": "Deletes a previously created plot by name (distribution, bar chart, histogram, box plot, scatter plot, sequence or cobweb diagram), including any underlying components (curve and filled area, or derived bars).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fit_regression",
            "description": "Fits a regression model to data points and plots the resulting curve. Supported model types: linear (y = mx + b), polynomial (y = a0 + a1*x + ... + an*x^n), exponential (y = a*e^(bx)), logarithmic (y = a + b*ln(x)), power (y = a*x^b), logistic (y = L/(1+e^(-k(x-x0)))), sinusoidal (y = a*sin(bx+c)+d), and custom: a model written in x with named constants (model), e.g. a*exp(-b*x)*cos(c*x) + d, for a shape the fixed types do not cover or when the user names the constants. A custom model makes each constant a parameter (slider) set to the fitted constant (an existing parameter of that name is updated) and plots the model itself, so the curve follows the sliders; one undo step removes it all. Returns the function_name, the fitted expression (for custom, the model with the numbers substituted, to 6 or more significant digits), coefficients (full precision), R-squared, rmse (root of SSE/n, the RMS of the residuals) and residuals (y minus fitted y, in data order; for long data only max_abs_residual), for the linear model r (Pearson correlation, with the slope's sign; null when all y values are equal, while R-squared is then 1), and point_names (every data point in data order). A custom model also returns model, parameters, created_parameters and notes (a constant the data cannot pin down, other constants that match equally well, a curve that swings between the points, a work limit reached, a poor result, x far from 0): pass the notes on to the user. The fixed exponential and power types work on ln(y) like the ExpReg and PwrReg of graphing calculators, while custom minimises the squared residuals of y itself, so results can differ slightly on the same data. To plot residuals, call plot_scatter with x_data and the residuals. A data point on an existing point reuses it; the result then adds reused_point_names (those points) and created_point_names (the points this call added). Use delete_function to remove the curve (and delete_parameter for a custom model's created_parameters); to remove the data points, delete the point_names, or when reused_point_names is present only the created_point_names, never the reused ones (they belong to the user's existing drawing).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional base name for the function and data points. If null, a name will be generated based on model type.",
                    },
                    "x_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Array of x values (independent variable). Must have at least 2 points (more for polynomial; for custom at least as many as the model has constants, at most 1000).",
                    },
                    "y_data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Array of y values (dependent variable). Must have same length as x_data.",
                    },
                    "model_type": {
                        "type": "string",
                        "enum": [
                            "linear",
                            "polynomial",
                            "exponential",
                            "logarithmic",
                            "power",
                            "logistic",
                            "sinusoidal",
                            "custom",
                        ],
                        "description": "Type of regression model to fit. Note: exponential and power require positive y values; logarithmic and power require positive x values. custom fits the expression given in model.",
                    },
                    "model": {
                        "type": ["string", "null"],
                        "description": "For model_type custom only, else null: the model as an expression in x with named constants, such as a*exp(-b*x)*cos(c*x) + d, L/(1 + exp(-k*(x - x0))) or Vmax*x/(Km + x). Write every function call with parentheses (exp(-b*x), sin(c*x), ln(x), sqrt(x - h)), every product with * (a*x, never ax; sin(x), never sinx) and powers with ^. A constant is a name of letters, digits and _ starting with a letter (a, k, x0, b_2, Vmax), at most 10 of them; not x, y, e, pi, i or a function name (gamma, sign, ln); lambda is reserved, use k. A leading 'y =' is dropped. A number written in the model stays fixed: a*exp(-0.5*x) fits only a. Rewrite another variable (t) as x. A constant named like an existing parameter fits and updates that parameter; one named like another canvas object (point A) is refused.",
                    },
                    "initial_values": {
                        "type": ["array", "null"],
                        "description": "For model_type custom only, else null: optional starting guesses for some constants, such as [{name: 'b', value: 3}], when the automatic search may miss the fit (several peaks, a rational function, a frequency the user knows roughly). They are only guesses: every constant is still fitted. Usually null.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "A constant of the model."},
                                "value": {"type": "number", "description": "Its starting guess."},
                            },
                            "required": ["name", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "update_parameters": {
                        "type": ["boolean", "null"],
                        "description": "For model_type custom only, else null: true lets the fit update existing parameters that other objects read; those objects move with them and are listed in moved_objects. Null refuses such a fit with a hint (name the constants differently, or ask the user before passing true).",
                    },
                    "degree": {
                        "type": ["integer", "null"],
                        "description": "Polynomial degree (required for polynomial model, ignored otherwise). Must be >= 1 and less than the number of data points.",
                    },
                    "plot_bounds": {
                        "type": ["object", "null"],
                        "description": "Optional bounds for plotting the fitted curve. Defaults to data range with 10% padding.",
                        "properties": {
                            "left_bound": {
                                "type": ["number", "null"],
                                "description": "Left bound for plotting. Defaults to min(x_data) - 10% range.",
                            },
                            "right_bound": {
                                "type": ["number", "null"],
                                "description": "Right bound for plotting. Defaults to max(x_data) + 10% range.",
                            },
                        },
                        "required": ["left_bound", "right_bound"],
                        "additionalProperties": False,
                    },
                    "curve_color": {"type": ["string", "null"], "description": "Optional color for the fitted curve."},
                    "show_points": {
                        "type": ["boolean", "null"],
                        "description": "Whether to plot the data points. Defaults to true.",
                    },
                    "point_color": {
                        "type": ["string", "null"],
                        "description": "Optional color for data points (if show_points is true).",
                    },
                },
                "required": [
                    "name",
                    "x_data",
                    "y_data",
                    "model_type",
                    "degree",
                    "plot_bounds",
                    "curve_color",
                    "show_points",
                    "point_color",
                    "model",
                    "initial_values",
                    "update_parameters",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_distribution",
            "description": "Probabilities, quantiles and moments of a probability distribution, like a calculator's normalcdf, invNorm, tcdf, binompdf or poissoncdf. Always returns mean, variance, standard_deviation and support. With x: for a continuous distribution pdf, P(X <= x) and P(X > x); for a discrete one P(X = x), P(X <= x), P(X < x), P(X >= x) and P(X > x). With left_bound and/or right_bound: P(a <= X <= b), a null side open, and for a discrete distribution also P(a < X < b). With probability: the quantile (inverse cdf, left tail): the x with P(X <= x) = probability, or for a discrete distribution the smallest k with P(X <= k) >= probability. Critical values: right tail alpha is the quantile of 1 - alpha, two-sided is 1 - alpha/2. p-value of a test statistic already computed (z, t or chi-squared with df): left-tailed P(X <= stat) and right-tailed P(X > stat) with x = stat; two-sided for z and t is 2 * P(X > |stat|). For a test from data or summary statistics use hypothesis_test or chi_squared_test. Geometric counts the trials up to and including the first success (1, 2, 3, ...). Numbers are rounded to 12 significant digits. Draws nothing; use plot_distribution to show and shade a distribution.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "distribution_type": _distribution_type_schema("use"),
                    "distribution_params": _distribution_params_schema(),
                    "x": {
                        "type": ["number", "null"],
                        "description": "A value of X: gives the density (or P(X = x)) and the tails at x. Null if not needed.",
                    },
                    "left_bound": {
                        "type": ["number", "null"],
                        "description": "Left end a of an interval for P(a <= X <= b); null for no lower end.",
                    },
                    "right_bound": {
                        "type": ["number", "null"],
                        "description": "Right end b of an interval for P(a <= X <= b); null for no upper end. Both bounds null: no interval.",
                    },
                    "probability": {
                        "type": ["number", "null"],
                        "description": "A probability strictly between 0 and 1 to invert (left-tail quantile). Null if not needed.",
                    },
                },
                "required": [
                    "distribution_type",
                    "distribution_params",
                    "x",
                    "left_bound",
                    "right_bound",
                    "probability",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hypothesis_test",
            "description": "Hypothesis tests of means and proportions, like a calculator's Z-Test, T-Test, 2-SampZTest, 2-SampTTest, 1-PropZTest and 2-PropZTest, plus a paired t test. Returns the hypotheses, the statistic (z or t), df, p_value for the alternative, critical_values at alpha, reject_null (p <= alpha), a one-line conclusion, the estimate, its standard_error and the sample figures; notes warn when the normal approximation may be poor. Give each sample as data (raw values) or as mean, sd and n; z types need the known population sigma; proportions take successes and n (counts). Example: {test_type: 't', sample1: {data: [5.1, 4.9, 5.6], mean: null, sd: null, sigma: null, n: null, successes: null}, sample2: null, hypothesized_value: 5, alternative: 'two_sided', alpha: null, pooled: null}. Not for a regression slope or a correlation (LinRegTTest is not covered; use fit_regression). For chi-squared tests use chi_squared_test; for a p-value of a statistic already known (z = 2.1, t = 1.8 with 15 df) use compute_distribution. Draws nothing; to show the rejection region, plot_distribution with the statistic's distribution (normal with mean 0 and sigma 1, or t with df) and shade beyond the critical value (two-sided: plot once per tail, or shade the middle).",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "test_type": {
                        "type": "string",
                        "enum": list(INFERENCE_TYPES),
                        "description": "The test. " + _inference_type_description(),
                    },
                    "sample1": _inference_sample_schema("sample1"),
                    "sample2": _inference_sample_schema("sample2"),
                    "hypothesized_value": {
                        "type": ["number", "null"],
                        "description": "The value in H0: mu0 for z and t (needed), p0 for one_proportion (needed, between 0 and 1), the difference mu1 - mu2 or mu_d for two_sample and paired types (null = 0). two_proportion tests p1 = p2: null.",
                    },
                    "alternative": {
                        "type": ["string", "null"],
                        "enum": ["two_sided", "less", "greater", None],
                        "description": "H1: two_sided (parameter != value, default), less (<, left-tailed) or greater (>, right-tailed). Two-sample and paired parameters are sample1 minus sample2 (mu1 - mu2, mu_d), so greater means sample1 is larger: for after > before send after as sample1 with greater, or before as sample1 with less.",
                    },
                    "alpha": {
                        "type": ["number", "null"],
                        "description": "Significance level, between 0 and 0.5; null = 0.05. Write 0.01 for 1%.",
                    },
                    "pooled": {
                        "type": ["boolean", "null"],
                        "description": "two_sample_t only: true pools the variances (assumes equal variances); null or false is Welch's test. Null for other types.",
                    },
                },
                "required": [
                    "test_type",
                    "sample1",
                    "sample2",
                    "hypothesized_value",
                    "alternative",
                    "alpha",
                    "pooled",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "confidence_interval",
            "description": "Confidence intervals of means and proportions, like a calculator's ZInterval, TInterval, 2-SampZInt, 2-SampTInt, 1-PropZInt and 2-PropZInt, plus a paired t interval. Returns the parameter, estimate, standard_error, df, critical_value (z* or t*), margin_of_error and the interval lower to upper; proportion intervals are Wald intervals (as on the TI-84), not clipped to [0, 1], and notes warn when there are fewer than 10 successes or failures. Samples as in hypothesis_test: data (raw values) or mean, sd and n; z types need the known sigma; proportions take successes and n. Draws nothing.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "interval_type": {
                        "type": "string",
                        "enum": list(INFERENCE_TYPES),
                        "description": "The interval. " + _inference_type_description(),
                    },
                    "sample1": _inference_sample_schema("sample1"),
                    "sample2": _inference_sample_schema("sample2"),
                    "confidence_level": {
                        "type": ["number", "null"],
                        "description": "Confidence level between 0 and 1, e.g. 0.95 or 0.99; null = 0.95.",
                    },
                    "pooled": {
                        "type": ["boolean", "null"],
                        "description": "two_sample_t only: true pools the variances; null or false is Welch's interval. Null for other types.",
                    },
                },
                "required": ["interval_type", "sample1", "sample2", "confidence_level", "pooled"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "chi_squared_test",
            "description": "Chi-squared tests, like a calculator's χ²GOF-Test and χ²-Test. goodness_of_fit: observed counts per category against expected counts or probabilities (null = all categories equally likely); df = categories - 1 unless df is given. independence: a contingency table of counts (rows x columns, at least 2 x 2), testing independence or homogeneity, no continuity correction. Returns the statistic, df, p_value (upper tail), critical_value at alpha, reject_null (p <= alpha), a conclusion, the expected counts and each cell's contribution (O - E)^2/E; notes warn when an expected count is below 5. Draws nothing.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "test_type": {
                        "type": "string",
                        "enum": list(CHI_SQUARED_TEST_TYPES),
                        "description": "goodness_of_fit (one list of counts) or independence (a table).",
                    },
                    "observed": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "goodness_of_fit: observed counts, one per category, e.g. [20, 30, 50]. Null for independence.",
                    },
                    "expected": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "goodness_of_fit: expected counts (summing to the observed total) or probabilities (summing to 1), one per category, e.g. [0.25, 0.25, 0.5]; not percentages. Null = equal. Null for independence.",
                    },
                    "table": {
                        "type": ["array", "null"],
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "independence: the contingency table as rows of counts, e.g. [[10, 20], [30, 40]]. Null for goodness_of_fit.",
                    },
                    "df": {
                        "type": ["number", "null"],
                        "description": "goodness_of_fit: degrees of freedom when parameters were estimated from the data (categories - 1 - estimated parameters); null = categories - 1. independence: null ((rows - 1)(columns - 1)).",
                    },
                    "alpha": {
                        "type": ["number", "null"],
                        "description": "Significance level, between 0 and 0.5; null = 0.05.",
                    },
                },
                "required": ["test_type", "observed", "expected", "table", "df", "alpha"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_descriptive_statistics",
            "description": "Statistics of one list or of paired x and y lists: mean, median, sample and population standard deviation, quartiles; correlation r and covariance. For one list (data), returns count, mean, median, mode, sample_standard_deviation and sample_variance (s, Sx, dividing by n - 1: the usual standard deviation of a data sample; null for a single value), population_standard_deviation and population_variance (sigma, dividing by n: the list is the whole population), min, max, q1 and q3 (first and third quartiles), iqr (interquartile range) and range. When the user does not say which standard deviation, report both and name them. Mode is returned as a list of every value with the highest frequency, sorted ascending; it is empty when there are two or more distinct values and all appear equally often (e.g. [1, 2, 3] or [1, 1, 2, 2]), and a single distinct value is the mode however often it appears ([5] and [7, 7, 7] give [5] and [7]). Quartiles use the median-of-halves (exclusive) method. For paired data, pass the x values as data and the y values as y_data; the result then holds count, x and y (the one-list statistics of each), r (Pearson correlation) and r_squared, both null when all x values or all y values are equal, sample_covariance (dividing by n - 1) and population_covariance (dividing by n). When defined, r_squared equals fit_regression's linear R-squared; for constant y the fit reports R-squared 1 where this tool reports null. Use fit_regression for the line itself. Use this for summarizing datasets, finding central tendency and spread, or answering questions about data distributions.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 1,
                        "description": "Array of numbers to analyze (the x values when y_data is given). Must contain at least one number. All values must be finite (no Infinity or NaN).",
                    },
                    "y_data": {
                        "type": ["array", "null"],
                        "items": {"type": "number"},
                        "description": "Optional y values paired with data, as many as data, for two-variable statistics: correlation r and covariance. null for one list.",
                    },
                },
                "required": ["data", "y_data"],
                "additionalProperties": False,
            },
        },
    },
    # END PLOT FUNCTIONS
    # START ANGLE FUNCTIONS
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
    # END ANGLE FUNCTIONS
    # START AREA CALCULATION FUNCTIONS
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
    # END AREA CALCULATION FUNCTIONS
    # START COORDINATE SYSTEM FUNCTIONS
    {
        "type": "function",
        "function": {
            "name": "set_coordinate_system",
            "description": "Sets the coordinate system mode for the canvas grid. Choose 'cartesian' for the standard x-y grid or 'polar' for a polar coordinate grid with concentric circles and radial lines. Undoable.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["cartesian", "polar"],
                        "description": "The coordinate system mode: 'cartesian' for x-y grid, 'polar' for polar grid",
                    }
                },
                "required": ["mode"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_coordinates",
            "description": "Converts coordinates between rectangular (Cartesian) and polar coordinate systems. For rectangular to polar: returns (r, theta) where r is radius and theta is angle in radians. For polar to rectangular: returns (x, y) coordinates.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "coord1": {
                        "type": "number",
                        "description": "First coordinate: x for rectangular-to-polar, r (radius) for polar-to-rectangular",
                    },
                    "coord2": {
                        "type": "number",
                        "description": "Second coordinate: y for rectangular-to-polar, theta (angle in radians) for polar-to-rectangular",
                    },
                    "from_system": {
                        "type": "string",
                        "enum": ["rectangular", "cartesian", "polar"],
                        "description": "The source coordinate system ('rectangular' and 'cartesian' are equivalent)",
                    },
                    "to_system": {
                        "type": "string",
                        "enum": ["rectangular", "cartesian", "polar"],
                        "description": "The target coordinate system ('rectangular' and 'cartesian' are equivalent)",
                    },
                },
                "required": ["coord1", "coord2", "from_system", "to_system"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_grid_visible",
            "description": "Sets the visibility of the active coordinate grid (Cartesian or Polar). Use this to show or hide the grid lines without changing the coordinate system mode. Undoable.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "visible": {
                        "type": "boolean",
                        "description": "Whether the grid should be visible (true to show, false to hide)",
                    }
                },
                "required": ["visible"],
                "additionalProperties": False,
            },
        },
    },
    # END COORDINATE SYSTEM FUNCTIONS
    # START TOOL SEARCH FUNCTIONS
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
    # END TOOL SEARCH FUNCTIONS
]
