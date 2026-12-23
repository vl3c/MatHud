"""Shapes from an object's coordinates: a zero-length segment or zero-radius circle is a point."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from utils.geometry.intersections.curve_shapes import Shape
from utils.geometry.intersections.shapes import (
    CircleShape,
    EllipseAxis,
    EllipseShape,
    LineShape,
    PointShape,
    PolygonShape,
)
from utils.geometry.intersections.tolerances import EPS, ROUNDING_UNITS, Point2, round_reported


def line_shape(name: str, start: Point2, end: Point2, bounded: bool = True) -> Shape:
    """A segment or vector (its whole line unless ``bounded``); a point when it has zero length.

    One that a rotation left upright but for rounding is made upright: along it, x tells no places apart.
    """
    line = LineShape(name, start, end, bounded)
    if 0 < abs(line.dx) <= ROUNDING_UNITS * EPS * min(line.scale(), abs(line.dy)):
        line = LineShape(name, (start[0], start[1]), (start[0], end[1]), bounded)
    if line.length <= EPS * line.scale():
        return _degenerate_point(name, "zero length", (line.x1, line.y1))
    return line


def circle_shape(
    name: str, center: Point2, radius: float, arc_start: Optional[float] = None, arc_sweep: Optional[float] = None
) -> Shape:
    """A circle or arc; a point when its radius is zero."""
    circle = CircleShape(name, center, abs(float(radius)), arc_start, arc_sweep)
    if circle.r <= EPS * circle.scale():
        return _degenerate_point(name, "a zero radius", (circle.cx, circle.cy))
    return circle


def ellipse_shape(name: str, center: Point2, radius_x: float, radius_y: float, rotation: float = 0.0) -> Shape:
    """An ellipse (rotation in radians); a segment along its axis when one radius is zero, a point when both are."""
    ellipse = EllipseShape(name, center, abs(float(radius_x)), abs(float(radius_y)), rotation)
    tiny = EPS * ellipse.scale()
    if ellipse.rx <= tiny and ellipse.ry <= tiny:
        return _degenerate_point(name, "zero radii", (ellipse.cx, ellipse.cy))
    if ellipse.rx > tiny and ellipse.ry > tiny:
        return ellipse
    upright = ellipse.rx <= tiny
    angle = 0.5 * math.pi if upright else 0.0
    start, end = ellipse.point_at_angle(angle + math.pi), ellipse.point_at_angle(angle)
    axis = EllipseAxis(name, start, end, upright)
    axis.note = (
        f"{name} has a zero radius; it was treated as the segment from "
        f"({round_reported(start[0])}, {round_reported(start[1])}) to ({round_reported(end[0])}, {round_reported(end[1])}), "
        f"its angle still the ellipse's parametric angle."
    )
    return axis


def polygon_shape(
    name: str,
    vertices: Sequence[Point2],
    vertex_names: Optional[Sequence[str]] = None,
    edge_names: Optional[Sequence[str]] = None,
) -> PolygonShape:
    """A closed polygon through ``vertices`` in order (at least three)."""
    if len(vertices) < 3:
        raise ValueError(f"{name} needs at least three vertices; got {len(vertices)}.")
    if vertex_names is not None and len(vertex_names) != len(vertices):
        raise ValueError(f"{name} has {len(vertices)} vertices but {len(vertex_names)} vertex names.")
    if edge_names is not None and len(edge_names) != len(vertices):
        raise ValueError(f"{name} has {len(vertices)} edges but {len(edge_names)} edge names.")
    return PolygonShape(name, vertices, vertex_names, edge_names)


def _degenerate_point(name: str, what: str, point: Point2) -> PointShape:
    shape = PointShape(name, point[0], point[1])
    shape.note = (
        f"{name} has {what}; it was treated as the point ({round_reported(point[0])}, {round_reported(point[1])})."
    )
    return shape
