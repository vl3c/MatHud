"""Closed forms for lines, circles and a line with an ellipse."""

from __future__ import annotations

import math
from typing import List, Tuple

from utils.geometry.intersections.intersection_types import Found, Hit
from utils.geometry.intersections.make_shapes import circle_shape, line_shape
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape
from utils.geometry.intersections.tolerances import (
    ANGLE_SLACK,
    EPS,
    ROUNDING_UNITS,
    T_SLACK,
    TWO_PI,
    Point2,
    coincidence_tolerance,
    largest,
)

# Sine of the angle between two lines below which they are parallel
_PARALLEL_TOLERANCE = 1e-12


def segment_circle_points(start: Point2, end: Point2, center: Point2, radius: float) -> List[Point2]:
    """Where the segment from ``start`` to ``end`` meets a circle, ordered from ``start``.

    The line/circle closed form of ``find_intersections``, without names or rounding: two
    points, one where the segment touches the circle (a gap within rounding error), or none.
    A zero-length segment or a zero radius gives none.
    """
    line = line_shape("segment", start, end)
    circle = circle_shape("circle", center, radius)
    if not isinstance(line, LineShape) or not isinstance(circle, CircleShape):
        return []
    return [(hit.x, hit.y) for hit in line_circle(line, circle).hits]


def line_line(a: LineShape, b: LineShape) -> Found:
    found = Found()
    cross = a.dx * b.dy - a.dy * b.dx
    if abs(cross) <= _PARALLEL_TOLERANCE * a.length * b.length:
        return _parallel_lines(a, b)
    wx, wy = b.x1 - a.x1, b.y1 - a.y1
    t = a.accepted_t((wx * b.dy - wy * b.dx) / cross)
    u = b.accepted_t((wx * a.dy - wy * a.dx) / cross)
    if t is not None and u is not None:
        x, y = a.point_at(t)
        found.hits.append(Hit(x, y, {a.name: a.params_for_t(t), b.name: b.params_for_t(u)}))
    return found


def _parallel_lines(a: LineShape, b: LineShape) -> Found:
    """Parallel lines: apart, one line, or segments that overlap (or touch end to end)."""
    found = Found()
    tolerance = coincidence_tolerance(max(a.length, b.length), *a.coordinates(), *b.coordinates())
    if abs(a.implicit(b.x1, b.y1)) > tolerance:
        found.notes.append(f"{a.name} and {b.name} are parallel and do not meet.")
        return found
    if not (a.bounded or b.bounded):
        found.overlaps.append({"kind": "line"})
        return found
    if not a.bounded:
        a, b = b, a
    t1, t2 = sorted((a.parameter_of(b.x1, b.y1), a.parameter_of(b.x2, b.y2)))
    if not b.bounded:
        t1, t2 = -math.inf, math.inf
    low, high = max(0.0, t1), min(1.0, t2)
    if high - low > T_SLACK:
        start, end = a.point_at(low), a.point_at(high)
        found.overlaps.append({"kind": "segment", "start": list(start), "end": list(end)})
    elif high - low >= -T_SLACK:
        t = min(max(low, 0.0), 1.0)
        x, y = a.point_at(t)
        u = min(max(b.parameter_of(x, y), 0.0), 1.0)
        found.hits.append(Hit(x, y, {a.name: a.params_for_t(t), b.name: b.params_for_t(u)}))
    else:
        found.notes.append(f"{a.name} and {b.name} lie on one line but do not meet.")
    return found


def line_circle(line: LineShape, circle: CircleShape) -> Found:
    found = Found()
    # Relative to the centre, so rounding scales with the circle and line, not their offset
    rx, ry = line.x1 - circle.cx, line.y1 - circle.cy
    length2 = line.dx * line.dx + line.dy * line.dy
    t0 = -(rx * line.dx + ry * line.dy) / length2
    distance = math.hypot(rx + t0 * line.dx, ry + t0 * line.dy)
    # ...plus the rounding already in the inputs (a tangent built from rounded coordinates)
    inputs = largest(*line.coordinates()) + largest(circle.cx, circle.cy)
    terms = abs(rx) + abs(ry) + abs(t0) * math.sqrt(length2) + circle.r + inputs
    for t, tangent in _chord_parameters(t0, distance, circle.r, length2, ROUNDING_UNITS * EPS * terms):
        accepted = line.accepted_t(t)
        if accepted is None:
            continue
        x, y = line.point_at(accepted)
        params = circle.accepts(x, y)
        if params is not None:
            found.hits.append(Hit(x, y, {line.name: line.params_for_t(accepted), circle.name: params}, tangent))
    return found


def line_ellipse(line: LineShape, ellipse: EllipseShape) -> Found:
    """The line mapped (affinely, so t is unchanged) into the ellipse's unit-circle frame."""
    found = Found()
    u1, v1 = ellipse.to_unit(line.x1, line.y1)
    u2, v2 = ellipse.to_unit(line.x2, line.y2)
    du, dv = u2 - u1, v2 - v1
    length2 = du * du + dv * dv
    t0 = -(u1 * du + v1 * dv) / length2
    distance = math.hypot(u1 + t0 * du, v1 + t0 * dv)
    # to_unit subtracts the centre first, so rounding scales with the unit-frame coordinates
    # ...plus the rounding already in the inputs, measured in the unit frame
    inputs = (largest(*line.coordinates()) + largest(ellipse.cx, ellipse.cy)) / min(ellipse.rx, ellipse.ry)
    terms = 1.0 + abs(u1) + abs(v1) + abs(t0) * math.sqrt(length2) + inputs
    for t, tangent in _chord_parameters(t0, distance, 1.0, length2, ROUNDING_UNITS * EPS * terms):
        accepted = line.accepted_t(t)
        if accepted is None:
            continue
        x, y = line.point_at(accepted)
        params = ellipse.accepts(x, y) or {}
        found.hits.append(Hit(x, y, {line.name: line.params_for_t(accepted), ellipse.name: params}, tangent))
    return found


def _chord_parameters(
    t0: float, distance: float, radius: float, length2: float, error: float
) -> List[Tuple[float, bool]]:
    """Line parameters where a line at ``distance`` from a circle's centre (foot at t0) meets it.

    A gap within ``error`` (the rounding error of the distance) is a tangency: one point.
    """
    gap = radius - distance
    if gap < -error:
        return []
    if gap <= error:
        return [(t0, True)]
    half = math.sqrt((radius - distance) * (radius + distance) / length2)
    return [(t0 - half, False), (t0 + half, False)]


def circle_circle(a: CircleShape, b: CircleShape) -> Found:
    """The radical-line construction; tangency when the centre distance is r1 + r2 or |r1 - r2|."""
    dx, dy = b.cx - a.cx, b.cy - a.cy
    d = math.hypot(dx, dy)
    if d <= coincidence_tolerance(max(a.r, b.r), a.cx, a.cy, b.cx, b.cy):
        return _concentric_circles(a, b)
    found = Found()
    outer_gap = a.r + b.r - d
    inner_gap = d - abs(a.r - b.r)
    # d comes from the centres' difference, rounded relative to d itself, plus the rounding
    # already in the centres' coordinates
    error = ROUNDING_UNITS * EPS * (a.r + b.r + d + largest(a.cx, a.cy) + largest(b.cx, b.cy))
    if outer_gap < -error or inner_gap < -error:
        return found
    ux, uy = dx / d, dy / d
    along = (d * d + a.r * a.r - b.r * b.r) / (2.0 * d)
    if abs(outer_gap) <= error or abs(inner_gap) <= error:
        reach = a.r if along >= 0.0 else -a.r
        candidates = [((a.cx + reach * ux, a.cy + reach * uy), True)]
    else:
        half = math.sqrt(max(0.0, (a.r - along) * (a.r + along)))
        base_x, base_y = a.cx + along * ux, a.cy + along * uy
        candidates = [
            ((base_x - half * uy, base_y + half * ux), False),
            ((base_x + half * uy, base_y - half * ux), False),
        ]
    for (x, y), tangent in candidates:
        params_a, params_b = a.accepts(x, y), b.accepts(x, y)
        if params_a is not None and params_b is not None:
            found.hits.append(Hit(x, y, {a.name: params_a, b.name: params_b}, tangent))
    return found


def _concentric_circles(a: CircleShape, b: CircleShape) -> Found:
    found = Found()
    if abs(a.r - b.r) > coincidence_tolerance(max(a.r, b.r)):
        found.notes.append(f"{a.name} and {b.name} are concentric with different radii and do not meet.")
        return found
    _shared_arcs(a, b, found)
    return found


def _shared_arcs(a: CircleShape, b: CircleShape, found: Found) -> None:
    """Overlaps (and single shared end points) of two arcs or circles on one circle."""
    if not a.is_arc and not b.is_arc:
        found.overlaps.append({"kind": "circle"})
        return
    if not a.is_arc or not b.is_arc:
        arc = a if a.is_arc else b
        append_arc_overlap(found, arc, arc.arc_start or 0.0, arc.arc_sweep or 0.0)
        return
    a_start, a_sweep = a.arc_start or 0.0, a.arc_sweep or 0.0
    b_start = a_start + (((b.arc_start or 0.0) - a_start) % TWO_PI)
    for shifted in (b_start, b_start - TWO_PI):
        low = max(a_start, shifted)
        high = min(a_start + a_sweep, shifted + (b.arc_sweep or 0.0))
        if high - low > ANGLE_SLACK:
            append_arc_overlap(found, a, low, high - low)
        elif high - low >= -ANGLE_SLACK:
            x, y = a.point_at_angle(low)
            params = {"angle": low % TWO_PI}
            found.hits.append(Hit(x, y, {a.name: params, b.name: dict(params)}))


def append_arc_overlap(found: Found, circle: CircleShape, start: float, sweep: float) -> None:
    first, last = circle.point_at_angle(start), circle.point_at_angle(start + sweep)
    found.overlaps.append({"kind": "arc", "start": list(first), "end": list(last)})
