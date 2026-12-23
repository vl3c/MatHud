"""Points, lines, circles, ellipses and polygons as the intersection code sees them."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from utils.geometry.intersections.intersection_types import Params
from utils.geometry.intersections.tolerances import (
    ANGLE_SLACK,
    EPS,
    NOISE_FACTOR,
    T_SLACK,
    TWO_PI,
    Point2,
    coincidence_tolerance,
)


class PointShape:
    """A single point: what a zero-length segment or a zero-radius circle is."""

    rank = 0
    note: Optional[str] = None

    def __init__(self, name: str, x: float, y: float) -> None:
        self.name = name
        self.x = float(x)
        self.y = float(y)

    def implicit(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y)

    def noise(self, x: float, y: float) -> float:
        return coincidence_tolerance(1.0, x, y, self.x, self.y)

    def accepts(self, x: float, y: float) -> Optional[Params]:
        return {}

    def tangent_at(self, x: float, y: float) -> Optional[Point2]:
        return None

    def x_extent(self) -> Optional[Tuple[float, float]]:
        return (self.x, self.x)


class LineShape:
    """A segment or vector from (x1, y1) to (x2, y2); unbounded, the whole line through them."""

    rank = 1
    note: Optional[str] = None

    def __init__(self, name: str, start: Point2, end: Point2, bounded: bool = True) -> None:
        self.name = name
        self.x1, self.y1 = float(start[0]), float(start[1])
        self.x2, self.y2 = float(end[0]), float(end[1])
        self.dx = self.x2 - self.x1
        self.dy = self.y2 - self.y1
        self.bounded = bool(bounded)

    @property
    def length(self) -> float:
        return math.hypot(self.dx, self.dy)

    def scale(self) -> float:
        return max(1.0, abs(self.x1), abs(self.y1), abs(self.x2), abs(self.y2))

    def point_at(self, t: float) -> Point2:
        if t == 1.0:
            return (self.x2, self.y2)
        return (self.x1 + t * self.dx, self.y1 + t * self.dy)

    def parameter_of(self, x: float, y: float) -> float:
        return ((x - self.x1) * self.dx + (y - self.y1) * self.dy) / (self.dx * self.dx + self.dy * self.dy)

    def accepted_t(self, t: float) -> Optional[float]:
        """t itself on a line; on a segment, t clamped to [0, 1] when within slack of it, else None."""
        if not self.bounded:
            return t
        if t < -T_SLACK or t > 1.0 + T_SLACK:
            return None
        return min(max(t, 0.0), 1.0)

    def implicit(self, x: float, y: float) -> float:
        """Signed distance from the line."""
        return ((x - self.x1) * self.dy - (y - self.y1) * self.dx) / self.length

    def noise(self, x: float, y: float) -> float:
        return NOISE_FACTOR * EPS * (abs(x) + abs(y) + self.scale())

    def params_for_t(self, t: float) -> Params:
        return {"t": t}

    def accepts(self, x: float, y: float) -> Optional[Params]:
        t = self.accepted_t(self.parameter_of(x, y))
        return None if t is None else self.params_for_t(t)

    def coordinates(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def tangent_at(self, x: float, y: float) -> Optional[Point2]:
        return (self.dx, self.dy)

    def x_extent(self) -> Optional[Tuple[float, float]]:
        if self.bounded:
            return (min(self.x1, self.x2), max(self.x1, self.x2))
        if self.dx == 0.0:
            return (self.x1, self.x1)
        return None


class CircleShape:
    """A circle, or the arc of it from ``arc_start`` sweeping ``arc_sweep`` radians counter-clockwise."""

    rank = 2
    note: Optional[str] = None

    def __init__(
        self,
        name: str,
        center: Point2,
        radius: float,
        arc_start: Optional[float] = None,
        arc_sweep: Optional[float] = None,
    ) -> None:
        self.name = name
        self.cx, self.cy = float(center[0]), float(center[1])
        self.r = float(radius)
        is_arc = arc_start is not None and arc_sweep is not None and float(arc_sweep) < TWO_PI
        self.arc_start = float(arc_start) % TWO_PI if is_arc and arc_start is not None else None
        self.arc_sweep = float(arc_sweep) if is_arc and arc_sweep is not None else None

    @property
    def is_arc(self) -> bool:
        return self.arc_start is not None

    def scale(self) -> float:
        return max(1.0, abs(self.cx), abs(self.cy), self.r)

    def angle_of(self, x: float, y: float) -> float:
        return math.atan2(y - self.cy, x - self.cx) % TWO_PI

    def contains_angle(self, angle: float) -> bool:
        if self.arc_start is None or self.arc_sweep is None:
            return True
        offset = (angle - self.arc_start) % TWO_PI
        return offset <= self.arc_sweep + ANGLE_SLACK or offset >= TWO_PI - ANGLE_SLACK

    def point_at_angle(self, angle: float) -> Point2:
        return (self.cx + self.r * math.cos(angle), self.cy + self.r * math.sin(angle))

    def implicit(self, x: float, y: float) -> float:
        return math.hypot(x - self.cx, y - self.cy) - self.r

    def noise(self, x: float, y: float) -> float:
        return NOISE_FACTOR * EPS * (abs(x) + abs(y) + self.scale())

    def accepts(self, x: float, y: float) -> Optional[Params]:
        angle = self.angle_of(x, y)
        return {"angle": angle} if self.contains_angle(angle) else None

    def tangent_at(self, x: float, y: float) -> Optional[Point2]:
        return (-(y - self.cy), x - self.cx)

    def x_extent(self) -> Optional[Tuple[float, float]]:
        return (self.cx - self.r, self.cx + self.r)


class EllipseShape:
    """An ellipse with radii (rx, ry) along its own axes, rotated counter-clockwise by ``rotation`` radians."""

    rank = 3
    note: Optional[str] = None

    def __init__(self, name: str, center: Point2, radius_x: float, radius_y: float, rotation: float = 0.0) -> None:
        self.name = name
        self.cx, self.cy = float(center[0]), float(center[1])
        self.rx = float(radius_x)
        self.ry = float(radius_y)
        self.rotation = float(rotation)
        self.cos = math.cos(self.rotation)
        self.sin = math.sin(self.rotation)

    def scale(self) -> float:
        return max(1.0, abs(self.cx), abs(self.cy), self.rx, self.ry)

    def to_unit(self, x: float, y: float) -> Point2:
        """Coordinates in the frame where the ellipse is the unit circle."""
        dx, dy = x - self.cx, y - self.cy
        return ((self.cos * dx + self.sin * dy) / self.rx, (-self.sin * dx + self.cos * dy) / self.ry)

    def point_at_angle(self, angle: float) -> Point2:
        u, v = self.rx * math.cos(angle), self.ry * math.sin(angle)
        return (self.cx + self.cos * u - self.sin * v, self.cy + self.sin * u + self.cos * v)

    def derivative_at_angle(self, angle: float) -> Point2:
        u, v = -self.rx * math.sin(angle), self.ry * math.cos(angle)
        return (self.cos * u - self.sin * v, self.sin * u + self.cos * v)

    def implicit(self, x: float, y: float) -> float:
        u, v = self.to_unit(x, y)
        return math.hypot(u, v) - 1.0

    def noise(self, x: float, y: float) -> float:
        return NOISE_FACTOR * EPS * (1.0 + (abs(x) + abs(y) + self.scale()) / min(self.rx, self.ry))

    def accepts(self, x: float, y: float) -> Optional[Params]:
        u, v = self.to_unit(x, y)
        return {"angle": math.atan2(v, u) % TWO_PI}

    def tangent_at(self, x: float, y: float) -> Optional[Point2]:
        u, v = self.to_unit(x, y)
        gu, gv = u / self.rx, v / self.ry
        gx, gy = self.cos * gu - self.sin * gv, self.sin * gu + self.cos * gv
        return (-gy, gx)

    def x_extent(self) -> Optional[Tuple[float, float]]:
        half = math.hypot(self.rx * self.cos, self.ry * self.sin)
        return (self.cx - half, self.cx + half)

    def quadratic_form(self) -> Tuple[float, float, float]:
        """(a, b, c) of a*dx^2 + 2*b*dx*dy + c*dy^2 = 1 about the centre."""
        p, q = 1.0 / (self.rx * self.rx), 1.0 / (self.ry * self.ry)
        return (
            p * self.cos * self.cos + q * self.sin * self.sin,
            (p - q) * self.cos * self.sin,
            p * self.sin * self.sin + q * self.cos * self.cos,
        )


class PolygonShape:
    """A closed polygon through ``vertices`` in order; edge i runs from vertex i to vertex i + 1.

    ``vertex_names`` and ``edge_names`` label the corners and sides in the report (by
    default V1, V2, ... and the joined vertex names).
    """

    rank = 6
    note: Optional[str] = None

    def __init__(
        self,
        name: str,
        vertices: Sequence[Point2],
        vertex_names: Optional[Sequence[str]] = None,
        edge_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.name = name
        self.vertices = [(float(x), float(y)) for x, y in vertices]
        count = len(self.vertices)
        self.vertex_names = [str(n) for n in vertex_names] if vertex_names else [f"V{i + 1}" for i in range(count)]
        if edge_names:
            self.edge_names = [str(n) for n in edge_names]
        else:
            names = self.vertex_names
            self.edge_names = [names[i] + names[(i + 1) % count] for i in range(count)]
        # Each edge is a segment named after the polygon, so its parameters land under that name
        self.edges: List[Optional[LineShape]] = []
        for i in range(count):
            edge = LineShape(name, self.vertices[i], self.vertices[(i + 1) % count])
            self.edges.append(edge if edge.length > EPS * edge.scale() else None)

    def size(self) -> float:
        xs = [x for x, _ in self.vertices]
        ys = [y for _, y in self.vertices]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

    def neighbours(self, k: int) -> Tuple[Point2, Point2]:
        """The nearest vertices before and after vertex k that are not at its place (a repeated
        vertex has a zero-length edge to it)."""
        count = len(self.vertices)
        return self.vertices[self.incoming_edge(k) % count], self.vertices[(self.outgoing_edge(k) + 1) % count]

    def incoming_edge(self, k: int) -> int:
        """The last edge of nonzero length ending at vertex k (or at a repeat of it)."""
        count = len(self.vertices)
        index = (k - 1) % count
        for _ in range(count):
            if self.edges[index] is not None:
                break
            index = (index - 1) % count
        return index

    def outgoing_edge(self, k: int) -> int:
        """The first edge of nonzero length starting at vertex k (or at a repeat of it)."""
        count = len(self.vertices)
        index = k % count
        for _ in range(count):
            if self.edges[index] is not None:
                break
            index = (index + 1) % count
        return index


class EllipseAxis(LineShape):
    """An ellipse with one zero radius: the segment along its other axis, still reporting the angle.

    The segment runs from the parametric angle pi to 0 (or 3*pi/2 to pi/2 for an upright
    one), so its t maps to the angle in [0, pi] (or [-pi/2, pi/2]) at the same point.
    """

    def __init__(self, name: str, start: Point2, end: Point2, upright: bool) -> None:
        super().__init__(name, start, end)
        self.upright = upright

    def params_for_t(self, t: float) -> Params:
        along = min(max(2.0 * t - 1.0, -1.0), 1.0)
        return {"angle": math.asin(along) if self.upright else math.acos(along)}
