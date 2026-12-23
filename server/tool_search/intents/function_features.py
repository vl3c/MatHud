"""Tangents, extrema, roots and intersections of what is on the canvas."""

from __future__ import annotations


from server.tool_search.intents.distributions import asks_for_normal_line
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_CURVE_WORDS = frozenset({"function", "functions", "curve", "curves", "graph", "graphs", "plotted", "plot", "local"})
_SHAPE_WORDS = frozenset(
    {"segment", "segments", "line", "lines", "circle", "circles", "ellipse", "polygon", "vector", "polygons"}
    | {"triangle", "triangles", "rectangle", "rectangles", "square", "quadrilateral", "pentagon", "hexagon"}
)
_ON_CANVAS_WORDS = frozenset({"plotted", "curve", "graph", "place", "mark"})
_MEETING_WORDS = frozenset(
    {"intersect", "intersection", "intersections", "intersects", "meet", "meets", "cross", "crosses"}
)
_OBJECT_WORDS = _SHAPE_WORDS | {"vectors", "ellipses", "arc", "arcs", "parametric"}


def boost_tangents_and_normals(query: SearchQuery, scores: Scores) -> None:
    """The tangent and normal lines of a curve."""
    if "tangent" in query.words:
        scores["draw_tangent_line"] += 6.0
    if asks_for_normal_line(query):
        scores["draw_normal_line"] += 6.0


def boost_function_features(query: SearchQuery, scores: Scores) -> None:
    """find_function_features: extrema, inflections, roots and where plotted functions meet."""
    if query.words & {"extrema", "extremum", "maxima", "minima", "turning"}:
        scores["find_function_features"] += 8.0
    if query.words & {"inflection", "inflections", "concavity", "concave", "convex"}:
        scores["find_function_features"] += 10.0
    if query.words & {"maximum", "minimum", "maximums", "minimums"} and not (
        query.words & {"spanning", "tree", "path", "weight", "weighted", "flow"}
    ):
        scores["find_function_features"] += 12.0 if "local" in query.words else 8.0
    if query.words & {"intersect", "intersection", "intersections", "intersects", "meet", "cross"} and (
        query.words & _CURVE_WORDS or not query.words & _SHAPE_WORDS
    ):
        scores["find_function_features"] += 8.0
    if query.words & {"roots", "root", "zeros", "zero"} and query.words & _ON_CANVAS_WORDS:
        scores["find_function_features"] += 8.0


def boost_intersections(query: SearchQuery, scores: Scores) -> None:
    """find_intersections: where segments, circles, ellipses and curves meet."""
    if query.words & _MEETING_WORDS:
        scores["find_intersections"] += 12.0 if query.words & _OBJECT_WORDS else 3.0
