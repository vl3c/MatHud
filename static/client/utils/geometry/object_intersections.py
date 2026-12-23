"""Intersection points of two canvas objects: lines, circles, arcs, ellipses, curves and polygons.

This module has no browser/Brython dependencies so it can be validated by the
server-side pytest suites as well as the Brython test runner. (The intersection code in
``utils.geometry.geometry_utils`` serves region and area work and reports neither tangency, overlaps nor the objects'
parameters.)

Shapes:
    LineShape        a segment or vector, or its whole line (``bounded=False``)
    CircleShape      a circle, or a circle arc (start angle and counter-clockwise sweep)
    EllipseShape     an ellipse, possibly rotated
    FunctionShape    y = f(x) on [left, right] (plain or piecewise functions)
    ParametricShape  (x(t), y(t)) on [t_min, t_max]
    PolygonShape     a closed polygon (triangle, rectangle, any polygon) given by its vertices
    PointShape       a zero-length segment or zero-radius circle

Method:
    - Closed forms for line/line, line/circle, circle/circle and line/ellipse (the line is
      mapped into the frame where the ellipse is the unit circle). A double root (a gap
      within the rounding error of its computation) is one point with ``tangent``.
    - Circle/ellipse and ellipse/ellipse: the roots of the other conic's implicit equation
      along the ellipse's parametrisation, over one full turn.
    - Functions and parametric curves: the roots of the other object's implicit equation
      along the curve (over the other object's x extent for a function).
    - Two parametric curves: ``utils.calculus.curve_pair_intersections`` (polyline crossings refined
      by 2D Newton, near touches by minimising the distance, shared stretches by projection).
    - Polygons: each edge is intersected as a segment and the results merged: a point at a
      vertex (found on both of its edges) is one point, reported with the edges it lies on
      and the vertex. There it is a tangency when the polygon's boundary stays on one side
      of the other object (a line touching a corner from outside), judged a short way along
      both edges.
    The numeric roots come from ``function_features.find_features.scan_roots`` (sampling, Brent's method,
    touching roots as tangencies). Values within rounding noise of zero count as zero, so
    curves that coincide over a stretch give an overlap rather than many false roots.
    A numeric crossing where the two curves run parallel (a line through an inflection
    point of a cubic) is also a tangency.

Coinciding objects (collinear overlapping segments, identical circles, arcs of one circle,
a function running along a segment, a segment along a polygon's edge, one curve described
by two parametrisations) are reported as overlaps, not as points. Whether two objects
coincide is judged against their size (radius, segment length), never their distance from
the origin. Points are rounded to 10 significant digits, sorted by (x, y) and capped at
``max_results``.
"""

from __future__ import annotations

from utils.geometry.intersections.curve_shapes import Shape, pair_size
from utils.geometry.intersections.dispatch import ordered_dispatch
from utils.geometry.intersections.intersection_types import IntersectionReport
from utils.geometry.intersections.poles import add_shared_pole, snap_to_poles
from utils.geometry.intersections.polygon_hits import polygon_hits
from utils.geometry.intersections.report import build_report
from utils.geometry.intersections.shapes import PolygonShape

DEFAULT_MAX_RESULTS = 50


def find_object_intersections(
    first: Shape, second: Shape, max_results: int = DEFAULT_MAX_RESULTS
) -> IntersectionReport:
    """Find where two shapes meet: points (with parameters and tangency), overlaps and notes.

    Raises:
        ValueError: For two shapes with one name.
    """
    if first.name == second.name:
        raise ValueError(f"Give two different objects; got '{first.name}' twice.")
    if isinstance(first, PolygonShape) or isinstance(second, PolygonShape):
        found = polygon_hits(first, second)
    else:
        found = ordered_dispatch(first, second)
    add_shared_pole(found, first, second)
    snap_to_poles(found, first, second)
    found.notes[:0] = [shape.note for shape in (first, second) if shape.note]
    return build_report(found, max_results, pair_size(first, second))
