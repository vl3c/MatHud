"""Tools for polygons."""

from __future__ import annotations

from typing import Any, Dict, List

from importlib import import_module

from server.mirror_client_modules import POLYGON_SUBTYPES_MODULE, ensure_polygon_subtypes_available

ensure_polygon_subtypes_available()
_polygon_subtypes = import_module(POLYGON_SUBTYPES_MODULE)

_POLYGON_SUBTYPE_VALUES = sorted(
    {*_polygon_subtypes.TriangleSubtype.values(), *_polygon_subtypes.QuadrilateralSubtype.values()}
)

POLYGON_TOOLS: List[Dict[str, Any]] = [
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
                        "enum": _POLYGON_SUBTYPE_VALUES + [None],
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
]
