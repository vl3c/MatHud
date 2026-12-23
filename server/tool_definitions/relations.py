"""Tools that inspect how objects relate and where they meet."""

from __future__ import annotations

from typing import Any, Dict, List

RELATION_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_relation",
            "description": "Check and explain geometric relations between objects on the canvas. Supported: parallel, perpendicular, collinear, concyclic, equal_length, similar and congruent (two triangles or two rectangles), tangent, concurrent, point_on_line, point_on_circle, point_on_ellipse. Lengths compare relative to their size; directions within 0.01 degrees, the tolerance of the shape type flags. Use 'auto' to check all applicable relations. With in_general it also tells whether they always hold, wherever the points are moved, or only for this drawing.",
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
                    "in_general": {
                        "type": ["boolean", "null"],
                        "description": "true: also find out whether the relation always holds or only for the present positions ('is it true for any triangle?', 'does this hold in general?', 'is this a coincidence?'). The free points, points on curves and sliders that the objects are built on are moved to a dozen random places on a copy (the drawing does not change), and the relation is checked there. So build the figure with the construct_* tools, find_intersections and create_point_on_curve first: a midpoint typed as coordinates does not follow its segment. The answer is in in_general: result, moved, trials and explanation, with a place where it fails. result is true (holds in general), false (does not), null (not settled; or the relations differ: see results, one for each) or 'only while fixed' (holds for every value of the sliders and every place of the points on curves, as long as the points in fixed, whose coordinates are plain numbers, stay). A tangent placed by a number stays there: to move it with a point, give both the same slider. Null or false: the present positions only.",
                    },
                },
                "required": ["operation", "objects", "object_types", "in_general"],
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
                        "description": "If true, place a point at each intersection (reusing a point already there) and report its name. The new points follow both objects when these move or change, except on parametric and polar curves. Null or false only reports the values.",
                    },
                },
                "required": ["object_names", "extend_lines", "place_points"],
                "additionalProperties": False,
            },
        },
    },
]
