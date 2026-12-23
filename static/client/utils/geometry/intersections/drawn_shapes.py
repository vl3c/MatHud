"""Shapes from the drawables of the canvas: arcs and functions as the intersection code sees them.

The drawables are only read for their math, so this module needs no browser.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional

from utils.geometry.intersections.curve_shapes import FunctionShape, Shape
from utils.geometry.intersections.make_shapes import circle_shape, ellipse_shape, polygon_shape

# The classes of the polygons
POLYGON_CLASSES = (
    "Triangle",
    "Quadrilateral",
    "Rectangle",
    "Pentagon",
    "Hexagon",
    "Heptagon",
    "Octagon",
    "Nonagon",
    "Decagon",
    "GenericPolygon",
)


def drawn_circle_shape(circle: Any) -> Shape:
    return circle_shape(str(circle.name), (float(circle.center.x), float(circle.center.y)), float(circle.radius))


def drawn_ellipse_shape(ellipse: Any) -> Shape:
    rotation = math.radians(float(getattr(ellipse, "rotation_angle", 0.0) or 0.0))
    center = (float(ellipse.center.x), float(ellipse.center.y))
    return ellipse_shape(str(ellipse.name), center, float(ellipse.radius_x), float(ellipse.radius_y), rotation)


def drawn_arc_shape(arc: Any) -> Shape:
    """The arc from its end points: the shorter way round, or the longer for a major arc."""
    # Follow a parent circle that moved, as the renderer does
    arc.sync_with_circle()
    center = (float(arc.center_x), float(arc.center_y))
    start, sweep = arc.start_and_sweep()
    if sweep < 0:
        # The same arc traced counter-clockwise, from point2
        start = math.atan2(float(arc.point2.y) - center[1], float(arc.point2.x) - center[0])
        sweep = -sweep
    return circle_shape(str(arc.name), center, float(arc.radius), arc_start=start, arc_sweep=sweep)


def drawn_function_shape(
    curve: Any, left: float, right: float, pixels_per_unit: Optional[float] = None
) -> FunctionShape:
    """The graph over [left, right], split where the drawable's analysis found it broken."""
    breakpoints: List[float] = []
    for attribute in ("vertical_asymptotes", "point_discontinuities", "undefined_at", "corner_points"):
        breakpoints.extend(float(x) for x in (getattr(curve, attribute, None) or []))
    period = None
    if getattr(curve, "is_periodic", False) and getattr(curve, "estimated_period", None):
        period = float(curve.estimated_period)
    return FunctionShape(
        str(curve.name), curve.function, left, right, breakpoints, pixels_per_unit=pixels_per_unit, period=period
    )


def drawn_polygon_shape(polygon: Any) -> Shape:
    return polygon_shape(str(polygon.name), [(float(point.x), float(point.y)) for point in polygon.get_vertices()])
