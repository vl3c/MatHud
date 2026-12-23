"""Picks the method for two shapes that are not polygons."""

from __future__ import annotations

from utils.geometry.intersections.conics import conic_conic
from utils.geometry.intersections.curve_hits import curve_hits, function_hits, parametric_pair, point_hits
from utils.geometry.intersections.curve_shapes import FunctionShape, OpenShape, ParametricShape
from utils.geometry.intersections.intersection_types import Found
from utils.geometry.intersections.lines_and_circles import circle_circle, line_circle, line_ellipse, line_line
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape


def ordered_dispatch(first: OpenShape, second: OpenShape) -> Found:
    low, high = (first, second) if first.rank <= second.rank else (second, first)
    return _dispatch(low, high)


def _dispatch(low: OpenShape, high: OpenShape) -> Found:
    """Route a pair (ordered by rank) to its closed form or numeric search."""
    if isinstance(low, PointShape):
        return point_hits(low, high)
    if isinstance(high, ParametricShape):
        if isinstance(low, ParametricShape):
            return parametric_pair(low, high)
        return curve_hits(high, low, high.t_min, high.t_max)
    if isinstance(high, FunctionShape) and not isinstance(low, ParametricShape):
        return function_hits(high, low)
    if isinstance(low, LineShape):
        if isinstance(high, LineShape):
            return line_line(low, high)
        if isinstance(high, CircleShape):
            return line_circle(low, high)
        if isinstance(high, EllipseShape):
            return line_ellipse(low, high)
    if isinstance(low, CircleShape) and isinstance(high, CircleShape):
        return circle_circle(low, high)
    if isinstance(low, (CircleShape, EllipseShape)) and isinstance(high, EllipseShape):
        return conic_conic(low, high)
    raise ValueError(f"Cannot intersect {low.name} and {high.name}.")
