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
    The numeric roots come from ``function_features.scan_roots`` (sampling, Brent's method,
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

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypedDict, Union

from utils.calculus.curve_pair_intersections import intersect_curves
from utils.calculus.function_features.find_features import scan_roots
from utils.calculus.function_features.sampling import MAX_SAMPLES, sample_count

DEFAULT_MAX_RESULTS = 50
# A hit closer than this share of the pair's size to a curve's pole is the pole
_POLE_TOLERANCE = 1e-7
# Finding where a polar curve reaches its pole: samples, refinement steps, minima refined
_POLE_SAMPLES = 2048
_POLE_BISECTIONS = 60
_POLE_CANDIDATES = 16
# Samples for a curve's typical distance from its pole (the scale of the pole tolerance)
_POLE_SCALE_SAMPLES = 64
# Always given for two parametric curves whose search finished: they are intersected by
# sampling, which cannot guarantee every crossing
CURVE_PAIR_SAMPLING_NOTE = (
    "Two parametric or polar curves are intersected by sampling them: on long or intricate curves a crossing "
    "can occasionally be missed. Narrow a curve's t (or θ) range to check a region."
)

# Rounding units (of every term of a computation) within which a gap is zero: a line or
# circle that close to touching is tangent, and a coordinate that close is the same
_ROUNDING_UNITS = 16.0
# Sine of the angle between two lines below which they are parallel
_PARALLEL_TOLERANCE = 1e-12
# Distance (relative to the objects' size, plus coordinate rounding) within which parallel
# lines are one line, circles are one circle, and a degenerate point lies on an object
_ON_OBJECT_TOLERANCE = 1e-10
# Slack of a segment parameter beyond [0, 1] and of an angle beyond an arc's ends
_T_SLACK = 1e-10
_ANGLE_SLACK = 1e-9
# Sine of the angle between two curves at a numeric crossing below which they are tangent
_TANGENT_ANGLE = 1e-7
# Points closer than this (relative to their size) are one point
_MERGE_TOLERANCE = 1e-9
# A point this close (relative to its size) to an overlap's end is part of the overlap
_ABSORB_TOLERANCE = 1e-7
# Rounding units of the coordinates within which two computed points are one point
_SAME_POINT_ULPS = 4.0
# An implicit value within this many rounding units of its terms counts as zero
_NOISE_FACTOR = 64.0
_EPS = 2.220446049250313e-16
# Samples of one turn of an ellipse, and the minimum / estimate count for parametric curves
_CONIC_SAMPLES = 1024
_MIN_CURVE_SAMPLES = 1000
_CURVE_PROBE_SAMPLES = 256
_SAMPLES_PER_PIXEL = 2
# Padding of a function's search range beyond the other object's x extent
_EXTENT_PADDING = 1e-3
_REPORT_DIGITS = 10
# Most significant digits a coordinate can need (a small object far from the origin)
_MAX_DIGITS = 17
_ZERO_FLOOR = 1e-12
_BISECTION_STEPS = 60
_TWO_PI = 2.0 * math.pi

Point2 = Tuple[float, float]
Params = Dict[str, float]


class _IntersectionPointBase(TypedDict):
    x: float
    y: float


class IntersectionPoint(_IntersectionPointBase, total=False):
    """One intersection point.

    ``params`` maps an object's name to where the point lies on it: ``t`` on a segment or
    vector (0 at its first point, 1 at its second) or a parametric curve, ``angle`` in
    radians in [0, 2*pi) on a circle or arc (polar angle about the centre) or an ellipse
    (parametric angle in the ellipse's own frame), the parameter draw_tangent_line takes.
    On a polygon the params are the ``edge`` (index of the edge from vertex ``edge`` to the
    next one) and ``t`` along it; at a vertex, the edge starting there with t = 0.
    ``edges`` maps a polygon's name to the names of the edges the point lies on (both at a
    vertex) and ``vertex`` to the vertex's name when the point is one.
    ``tangent`` marks a point where the objects touch.
    ``point_name`` is added by callers that place a point there.
    """

    params: Dict[str, Params]
    edges: Dict[str, List[str]]
    vertex: Dict[str, str]
    tangent: bool
    point_name: str


class Overlap(TypedDict, total=False):
    """A stretch shared by both objects: ``kind`` is 'line', 'segment', 'circle', 'arc',
    'ellipse' or 'curve'; ``start`` and ``end`` are its ends when it has any."""

    kind: str
    start: List[float]
    end: List[float]


class IntersectionReport(TypedDict):
    points: List[IntersectionPoint]
    overlaps: List[Overlap]
    total_found: int
    truncated: bool
    notes: List[str]


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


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
        return _coincidence_tolerance(1.0, x, y, self.x, self.y)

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
        if t < -_T_SLACK or t > 1.0 + _T_SLACK:
            return None
        return min(max(t, 0.0), 1.0)

    def implicit(self, x: float, y: float) -> float:
        """Signed distance from the line."""
        return ((x - self.x1) * self.dy - (y - self.y1) * self.dx) / self.length

    def noise(self, x: float, y: float) -> float:
        return _NOISE_FACTOR * _EPS * (abs(x) + abs(y) + self.scale())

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
        is_arc = arc_start is not None and arc_sweep is not None and float(arc_sweep) < _TWO_PI
        self.arc_start = float(arc_start) % _TWO_PI if is_arc and arc_start is not None else None
        self.arc_sweep = float(arc_sweep) if is_arc and arc_sweep is not None else None

    @property
    def is_arc(self) -> bool:
        return self.arc_start is not None

    def scale(self) -> float:
        return max(1.0, abs(self.cx), abs(self.cy), self.r)

    def angle_of(self, x: float, y: float) -> float:
        return math.atan2(y - self.cy, x - self.cx) % _TWO_PI

    def contains_angle(self, angle: float) -> bool:
        if self.arc_start is None or self.arc_sweep is None:
            return True
        offset = (angle - self.arc_start) % _TWO_PI
        return offset <= self.arc_sweep + _ANGLE_SLACK or offset >= _TWO_PI - _ANGLE_SLACK

    def point_at_angle(self, angle: float) -> Point2:
        return (self.cx + self.r * math.cos(angle), self.cy + self.r * math.sin(angle))

    def implicit(self, x: float, y: float) -> float:
        return math.hypot(x - self.cx, y - self.cy) - self.r

    def noise(self, x: float, y: float) -> float:
        return _NOISE_FACTOR * _EPS * (abs(x) + abs(y) + self.scale())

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
        return _NOISE_FACTOR * _EPS * (1.0 + (abs(x) + abs(y) + self.scale()) / min(self.rx, self.ry))

    def accepts(self, x: float, y: float) -> Optional[Params]:
        u, v = self.to_unit(x, y)
        return {"angle": math.atan2(v, u) % _TWO_PI}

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


class FunctionShape:
    """The graph of y = f(x) for x in [left, right], split at ``breakpoints`` (asymptotes, jumps)."""

    rank = 4
    note: Optional[str] = None

    def __init__(
        self,
        name: str,
        f: Callable[[float], float],
        left: float,
        right: float,
        breakpoints: Sequence[float] = (),
        pixels_per_unit: Optional[float] = None,
        period: Optional[float] = None,
    ) -> None:
        self.name = name
        self.f = f
        self.left = float(left)
        self.right = float(right)
        self.breakpoints = [float(b) for b in breakpoints]
        self.pixels_per_unit = pixels_per_unit
        self.period = period

    def value(self, x: float) -> float:
        if not self.left <= x <= self.right:
            return math.nan
        return _safe_float(self.f, x)

    def point(self, x: float) -> Point2:
        return (x, self.value(x))

    def derivative(self, x: float) -> Point2:
        """(1, f'(x)) by a central difference, one-sided at the ends of the range."""
        step = 1e-5 * max(1.0, abs(x))
        before, here, after = self.value(x - step), self.value(x), self.value(x + step)
        slope = (after - before) / (2.0 * step)
        if not math.isfinite(slope):
            slope = (after - here) / step if math.isfinite(after) else (here - before) / step
        return (1.0, slope) if math.isfinite(slope) else (0.0, 1.0)

    def params(self, x: float) -> Params:
        return {}

    def samples(self, span: float) -> int:
        pixel_span = span * self.pixels_per_unit if self.pixels_per_unit else None
        return int(sample_count(span, pixel_span=pixel_span, period=self.period))

    def implicit(self, x: float, y: float) -> float:
        return y - self.value(x)

    def noise(self, x: float, y: float) -> float:
        value = self.value(x)
        return _NOISE_FACTOR * _EPS * (abs(x) + abs(y) + (abs(value) if math.isfinite(value) else 0.0))

    def accepts(self, x: float, y: float) -> Optional[Params]:
        return {}

    def tangent_at(self, x: float, y: float) -> Optional[Point2]:
        return self.derivative(x)

    def x_extent(self) -> Optional[Tuple[float, float]]:
        return (self.left, self.right)


class ParametricShape:
    """The curve (x(t), y(t)) for t in [t_min, t_max].

    ``parameter_name`` is the key hits report the parameter under ("t", or "theta" for a
    polar curve r(θ), whose points are (r·cos θ, r·sin θ)). ``pole`` is a point the curve
    reaches with only about half the digits, as r = sqrt(cos(2θ)) reaches the origin at the
    edge of its domain; hits that close to it are the pole itself (see _snap_to_poles).
    """

    rank = 5
    note: Optional[str] = None

    def __init__(
        self,
        name: str,
        x_of_t: Callable[[float], float],
        y_of_t: Callable[[float], float],
        t_min: float,
        t_max: float,
        pixels_per_unit: Optional[float] = None,
        parameter_name: str = "t",
        pole: Optional[Point2] = None,
    ) -> None:
        self.name = name
        self.parameter_name = parameter_name
        self.pole = pole
        self.x_of_t = x_of_t
        self.y_of_t = y_of_t
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.pixels_per_unit = pixels_per_unit
        self.breakpoints: List[float] = []

    def point(self, t: float) -> Point2:
        return (_safe_float(self.x_of_t, t), _safe_float(self.y_of_t, t))

    def derivative(self, t: float) -> Point2:
        step = 1e-5 * max(1.0, abs(t))
        (x0, y0), (x1, y1) = self.point(t - step), self.point(t + step)
        return ((x1 - x0) / (2.0 * step), (y1 - y0) / (2.0 * step))

    def params(self, t: float) -> Params:
        return {self.parameter_name: t}

    def extent(self) -> float:
        """Diagonal of the box around a coarse sampling of the curve (its size for tolerances)."""
        points = [self.point(self.t_min + (self.t_max - self.t_min) * i / 64) for i in range(65)]
        xs = [x for x, y in points if math.isfinite(x) and math.isfinite(y)]
        ys = [y for x, y in points if math.isfinite(x) and math.isfinite(y)]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) if xs else 0.0

    def samples(self, span: float) -> int:
        """Two samples per screen pixel of the curve's length (at least _MIN_CURVE_SAMPLES)."""
        if not self.pixels_per_unit:
            return _MIN_CURVE_SAMPLES
        length = 0.0
        previous = self.point(self.t_min)
        for i in range(1, _CURVE_PROBE_SAMPLES + 1):
            current = self.point(self.t_min + span * i / _CURVE_PROBE_SAMPLES)
            step = math.hypot(current[0] - previous[0], current[1] - previous[1])
            if math.isfinite(step):
                length += step
            previous = current
        wanted = math.ceil(length * self.pixels_per_unit * _SAMPLES_PER_PIXEL)
        return int(min(max(_MIN_CURVE_SAMPLES, wanted), MAX_SAMPLES))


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
            self.edges.append(edge if edge.length > _EPS * edge.scale() else None)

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


class _EllipseAxis(LineShape):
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


Shape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape, ParametricShape, PolygonShape]
_OpenShape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape, ParametricShape]
_ImplicitShape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape]


class _EllipseCurve:
    """An ellipse walked by its parametric angle, as the moving side of a numeric search."""

    def __init__(self, ellipse: EllipseShape) -> None:
        self.ellipse = ellipse
        self.name = ellipse.name
        self.breakpoints: List[float] = []

    def point(self, angle: float) -> Point2:
        return self.ellipse.point_at_angle(angle)

    def derivative(self, angle: float) -> Point2:
        return self.ellipse.derivative_at_angle(angle)

    def params(self, angle: float) -> Params:
        return {"angle": angle % _TWO_PI}

    def samples(self, span: float) -> int:
        return _CONIC_SAMPLES


_Curve = Union[FunctionShape, ParametricShape, _EllipseCurve]


class _Hit:
    """An unrounded intersection point with the objects' parameters there (and, on a polygon,
    its edges and vertex)."""

    def __init__(self, x: float, y: float, params: Dict[str, Params], tangent: bool = False) -> None:
        self.x = x
        self.y = y
        self.params = params
        self.tangent = tangent
        self.edges: Dict[str, List[str]] = {}
        self.vertex: Dict[str, str] = {}


class _Found:
    """Hits, overlaps and notes collected for one pair of objects."""

    def __init__(self) -> None:
        self.hits: List[_Hit] = []
        self.overlaps: List[Overlap] = []
        self.notes: List[str] = []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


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
        found = _polygon_hits(first, second)
    else:
        found = _ordered_dispatch(first, second)
    _add_shared_pole(found, first, second)
    _snap_to_poles(found, first, second)
    found.notes[:0] = [shape.note for shape in (first, second) if shape.note]
    return _report(found, max_results, _pair_size(first, second))


def line_shape(name: str, start: Point2, end: Point2, bounded: bool = True) -> Shape:
    """A segment or vector (its whole line unless ``bounded``); a point when it has zero length."""
    line = LineShape(name, start, end, bounded)
    if line.length <= _EPS * line.scale():
        return _degenerate_point(name, "zero length", (line.x1, line.y1))
    return line


def circle_shape(
    name: str, center: Point2, radius: float, arc_start: Optional[float] = None, arc_sweep: Optional[float] = None
) -> Shape:
    """A circle or arc; a point when its radius is zero."""
    circle = CircleShape(name, center, abs(float(radius)), arc_start, arc_sweep)
    if circle.r <= _EPS * circle.scale():
        return _degenerate_point(name, "a zero radius", (circle.cx, circle.cy))
    return circle


def ellipse_shape(name: str, center: Point2, radius_x: float, radius_y: float, rotation: float = 0.0) -> Shape:
    """An ellipse (rotation in radians); a segment along its axis when one radius is zero, a point when both are."""
    ellipse = EllipseShape(name, center, abs(float(radius_x)), abs(float(radius_y)), rotation)
    tiny = _EPS * ellipse.scale()
    if ellipse.rx <= tiny and ellipse.ry <= tiny:
        return _degenerate_point(name, "zero radii", (ellipse.cx, ellipse.cy))
    if ellipse.rx > tiny and ellipse.ry > tiny:
        return ellipse
    upright = ellipse.rx <= tiny
    angle = 0.5 * math.pi if upright else 0.0
    start, end = ellipse.point_at_angle(angle + math.pi), ellipse.point_at_angle(angle)
    axis = _EllipseAxis(name, start, end, upright)
    axis.note = (
        f"{name} has a zero radius; it was treated as the segment from "
        f"({_round(start[0])}, {_round(start[1])}) to ({_round(end[0])}, {_round(end[1])}), "
        f"its angle still the ellipse's parametric angle."
    )
    return axis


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
    return [(hit.x, hit.y) for hit in _line_circle(line, circle).hits]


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
    shape.note = f"{name} has {what}; it was treated as the point ({_round(point[0])}, {_round(point[1])})."
    return shape


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def _ordered_dispatch(first: _OpenShape, second: _OpenShape) -> _Found:
    low, high = (first, second) if first.rank <= second.rank else (second, first)
    return _dispatch(low, high)


def _dispatch(low: _OpenShape, high: _OpenShape) -> _Found:
    """Route a pair (ordered by rank) to its closed form or numeric search."""
    if isinstance(low, PointShape):
        return _point_hits(low, high)
    if isinstance(high, ParametricShape):
        if isinstance(low, ParametricShape):
            return _parametric_pair(low, high)
        return _curve_hits(high, low, high.t_min, high.t_max)
    if isinstance(high, FunctionShape) and not isinstance(low, ParametricShape):
        return _function_hits(high, low)
    if isinstance(low, LineShape):
        if isinstance(high, LineShape):
            return _line_line(low, high)
        if isinstance(high, CircleShape):
            return _line_circle(low, high)
        if isinstance(high, EllipseShape):
            return _line_ellipse(low, high)
    if isinstance(low, CircleShape) and isinstance(high, CircleShape):
        return _circle_circle(low, high)
    if isinstance(low, (CircleShape, EllipseShape)) and isinstance(high, EllipseShape):
        return _conic_conic(low, high)
    raise ValueError(f"Cannot intersect {low.name} and {high.name}.")


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def _line_line(a: LineShape, b: LineShape) -> _Found:
    found = _Found()
    cross = a.dx * b.dy - a.dy * b.dx
    if abs(cross) <= _PARALLEL_TOLERANCE * a.length * b.length:
        return _parallel_lines(a, b)
    wx, wy = b.x1 - a.x1, b.y1 - a.y1
    t = a.accepted_t((wx * b.dy - wy * b.dx) / cross)
    u = b.accepted_t((wx * a.dy - wy * a.dx) / cross)
    if t is not None and u is not None:
        x, y = a.point_at(t)
        found.hits.append(_Hit(x, y, {a.name: a.params_for_t(t), b.name: b.params_for_t(u)}))
    return found


def _parallel_lines(a: LineShape, b: LineShape) -> _Found:
    """Parallel lines: apart, one line, or segments that overlap (or touch end to end)."""
    found = _Found()
    tolerance = _coincidence_tolerance(max(a.length, b.length), *a.coordinates(), *b.coordinates())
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
    if high - low > _T_SLACK:
        start, end = a.point_at(low), a.point_at(high)
        found.overlaps.append({"kind": "segment", "start": list(start), "end": list(end)})
    elif high - low >= -_T_SLACK:
        t = min(max(low, 0.0), 1.0)
        x, y = a.point_at(t)
        u = min(max(b.parameter_of(x, y), 0.0), 1.0)
        found.hits.append(_Hit(x, y, {a.name: a.params_for_t(t), b.name: b.params_for_t(u)}))
    else:
        found.notes.append(f"{a.name} and {b.name} lie on one line but do not meet.")
    return found


def _line_circle(line: LineShape, circle: CircleShape) -> _Found:
    found = _Found()
    # Relative to the centre, so rounding scales with the circle and line, not their offset
    rx, ry = line.x1 - circle.cx, line.y1 - circle.cy
    length2 = line.dx * line.dx + line.dy * line.dy
    t0 = -(rx * line.dx + ry * line.dy) / length2
    distance = math.hypot(rx + t0 * line.dx, ry + t0 * line.dy)
    # ...plus the rounding already in the inputs (a tangent built from rounded coordinates)
    inputs = _largest(*line.coordinates()) + _largest(circle.cx, circle.cy)
    terms = abs(rx) + abs(ry) + abs(t0) * math.sqrt(length2) + circle.r + inputs
    for t, tangent in _chord_parameters(t0, distance, circle.r, length2, _ROUNDING_UNITS * _EPS * terms):
        accepted = line.accepted_t(t)
        if accepted is None:
            continue
        x, y = line.point_at(accepted)
        params = circle.accepts(x, y)
        if params is not None:
            found.hits.append(_Hit(x, y, {line.name: line.params_for_t(accepted), circle.name: params}, tangent))
    return found


def _line_ellipse(line: LineShape, ellipse: EllipseShape) -> _Found:
    """The line mapped (affinely, so t is unchanged) into the ellipse's unit-circle frame."""
    found = _Found()
    u1, v1 = ellipse.to_unit(line.x1, line.y1)
    u2, v2 = ellipse.to_unit(line.x2, line.y2)
    du, dv = u2 - u1, v2 - v1
    length2 = du * du + dv * dv
    t0 = -(u1 * du + v1 * dv) / length2
    distance = math.hypot(u1 + t0 * du, v1 + t0 * dv)
    # to_unit subtracts the centre first, so rounding scales with the unit-frame coordinates
    # ...plus the rounding already in the inputs, measured in the unit frame
    inputs = (_largest(*line.coordinates()) + _largest(ellipse.cx, ellipse.cy)) / min(ellipse.rx, ellipse.ry)
    terms = 1.0 + abs(u1) + abs(v1) + abs(t0) * math.sqrt(length2) + inputs
    for t, tangent in _chord_parameters(t0, distance, 1.0, length2, _ROUNDING_UNITS * _EPS * terms):
        accepted = line.accepted_t(t)
        if accepted is None:
            continue
        x, y = line.point_at(accepted)
        params = ellipse.accepts(x, y) or {}
        found.hits.append(_Hit(x, y, {line.name: line.params_for_t(accepted), ellipse.name: params}, tangent))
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


def _circle_circle(a: CircleShape, b: CircleShape) -> _Found:
    """The radical-line construction; tangency when the centre distance is r1 + r2 or |r1 - r2|."""
    dx, dy = b.cx - a.cx, b.cy - a.cy
    d = math.hypot(dx, dy)
    if d <= _coincidence_tolerance(max(a.r, b.r), a.cx, a.cy, b.cx, b.cy):
        return _concentric_circles(a, b)
    found = _Found()
    outer_gap = a.r + b.r - d
    inner_gap = d - abs(a.r - b.r)
    # d comes from the centres' difference, rounded relative to d itself, plus the rounding
    # already in the centres' coordinates
    error = _ROUNDING_UNITS * _EPS * (a.r + b.r + d + _largest(a.cx, a.cy) + _largest(b.cx, b.cy))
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
            found.hits.append(_Hit(x, y, {a.name: params_a, b.name: params_b}, tangent))
    return found


def _concentric_circles(a: CircleShape, b: CircleShape) -> _Found:
    found = _Found()
    if abs(a.r - b.r) > _coincidence_tolerance(max(a.r, b.r)):
        found.notes.append(f"{a.name} and {b.name} are concentric with different radii and do not meet.")
        return found
    _shared_arcs(a, b, found)
    return found


def _shared_arcs(a: CircleShape, b: CircleShape, found: _Found) -> None:
    """Overlaps (and single shared end points) of two arcs or circles on one circle."""
    if not a.is_arc and not b.is_arc:
        found.overlaps.append({"kind": "circle"})
        return
    if not a.is_arc or not b.is_arc:
        arc = a if a.is_arc else b
        _append_arc_overlap(found, arc, arc.arc_start or 0.0, arc.arc_sweep or 0.0)
        return
    a_start, a_sweep = a.arc_start or 0.0, a.arc_sweep or 0.0
    b_start = a_start + (((b.arc_start or 0.0) - a_start) % _TWO_PI)
    for shifted in (b_start, b_start - _TWO_PI):
        low = max(a_start, shifted)
        high = min(a_start + a_sweep, shifted + (b.arc_sweep or 0.0))
        if high - low > _ANGLE_SLACK:
            _append_arc_overlap(found, a, low, high - low)
        elif high - low >= -_ANGLE_SLACK:
            x, y = a.point_at_angle(low)
            params = {"angle": low % _TWO_PI}
            found.hits.append(_Hit(x, y, {a.name: params, b.name: dict(params)}))


def _append_arc_overlap(found: _Found, circle: CircleShape, start: float, sweep: float) -> None:
    first, last = circle.point_at_angle(start), circle.point_at_angle(start + sweep)
    found.overlaps.append({"kind": "arc", "start": list(first), "end": list(last)})


# ---------------------------------------------------------------------------
# Numeric searches
# ---------------------------------------------------------------------------


def _conic_conic(low: Union[CircleShape, EllipseShape], ellipse: EllipseShape) -> _Found:
    """Walk an ellipse once around and find where the other conic's implicit value is zero."""
    if _same_conic(low, ellipse):
        return _same_conic_overlap(low, ellipse)
    other: Union[CircleShape, EllipseShape]
    if isinstance(low, CircleShape):
        curve, other = _EllipseCurve(ellipse), low
    else:
        curve, other = _EllipseCurve(low), ellipse
    # Run a little past a full turn so a root or tangency at angle 0 is inside the range
    pad = 4.0 * _TWO_PI / _CONIC_SAMPLES
    # Distinct conics share at most four points: a stretch where they agree to rounding
    # (nearly equal ellipses) is a tangency, not an overlap
    return _curve_hits(curve, other, -pad, _TWO_PI + pad, runs_touch=True)


def _same_conic(a: Union[CircleShape, EllipseShape], b: EllipseShape) -> bool:
    """Same centre and same quadratic form (any rotation that maps the ellipse onto itself)."""
    size = max(_conic_size(a), _conic_size(b))
    if math.hypot(a.cx - b.cx, a.cy - b.cy) > _coincidence_tolerance(size, a.cx, a.cy, b.cx, b.cy):
        return False
    form_a = _circle_form(a) if isinstance(a, CircleShape) else a.quadratic_form()
    form_b = b.quadratic_form()
    size = max(abs(value) for value in form_a + form_b)
    return all(abs(p - q) <= _ON_OBJECT_TOLERANCE * size for p, q in zip(form_a, form_b))


def _conic_size(conic: Union[CircleShape, EllipseShape]) -> float:
    return conic.r if isinstance(conic, CircleShape) else max(conic.rx, conic.ry)


def _largest(*values: float) -> float:
    return max(abs(value) for value in values)


def _coincidence_tolerance(size: float, *coordinates: float) -> float:
    """How far apart two things may be and still be one: 1e-10 of the objects' size, plus the
    rounding of their coordinates (never a fraction of the coordinates themselves)."""
    largest = max((abs(c) for c in coordinates), default=0.0)
    return _ON_OBJECT_TOLERANCE * size + _ROUNDING_UNITS * _EPS * largest


def _circle_form(circle: CircleShape) -> Tuple[float, float, float]:
    inverse = 1.0 / (circle.r * circle.r)
    return (inverse, 0.0, inverse)


def _same_conic_overlap(a: Union[CircleShape, EllipseShape], b: EllipseShape) -> _Found:
    found = _Found()
    if isinstance(a, CircleShape) and a.is_arc:
        _append_arc_overlap(found, a, a.arc_start or 0.0, a.arc_sweep or 0.0)
    else:
        found.overlaps.append({"kind": "ellipse"})
    return found


def _function_hits(function: FunctionShape, other: _ImplicitShape) -> _Found:
    """Search along the function, over the other object's x extent (padded) within its range."""
    left, right = function.left, function.right
    extent = other.x_extent()
    if extent is not None:
        pad = _EXTENT_PADDING * (extent[1] - extent[0]) + 1e-9 * max(1.0, abs(extent[0]), abs(extent[1]))
        left, right = max(left, extent[0] - pad), min(right, extent[1] + pad)
    if not left < right:
        found = _Found()
        found.notes.append(f"{function.name} is not plotted where {other.name} is.")
        return found
    return _curve_hits(function, other, left, right)


def _curve_hits(curve: _Curve, other: _ImplicitShape, low: float, high: float, runs_touch: bool = False) -> _Found:
    """Roots of the other object's implicit value along the curve, filtered to both objects.

    A run where the value is zero is an overlap, or with ``runs_touch`` one tangent point.
    """
    found = _Found()

    def gap(s: float) -> float:
        x, y = curve.point(s)
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.nan
        value = other.implicit(x, y)
        return 0.0 if abs(value) <= other.noise(x, y) else value

    samples = curve.samples(high - low)
    spacing = (high - low) / samples
    breakpoints = list(curve.breakpoints)
    if isinstance(other, FunctionShape):
        breakpoints.extend(other.breakpoints)
    pieces: List[Tuple[float, float]] = []
    for root in scan_roots(gap, low, high, breakpoints=breakpoints, samples=samples):
        touching = root.touching
        s = root.x
        if root.end is not None:
            if not runs_touch:
                pieces.extend(_run_pieces(curve, other, gap, (root.x, root.end), (low, high), spacing))
                continue
            s, touching = 0.5 * (root.x + root.end), True
        if touching:
            s = _polished_tangency(curve, other, s, spacing)
        hit = _curve_hit(curve, other, s, touching)
        if hit is not None:
            found.hits.append(hit)
    size = _pair_size(curve, other)
    for first, last, span in _joined_at_seam(curve, pieces, (low, high), size):
        _add_piece(found, curve, other, (first, last), span >= spacing, size)
    return found


def _polished_tangency(curve: _Curve, other: _ImplicitShape, s: float, spacing: float) -> float:
    """Locate a touching root where the curves run parallel, to full precision.

    The touching root comes from minimising the gap, which (flat to second order, and zero
    within rounding noise) pins it only to about sqrt(eps). The cross product of the two
    directions has a simple root there instead. Kept only if the gap is no worse there.
    """

    def cross(t: float) -> float:
        x, y = curve.point(t)
        direction = other.tangent_at(x, y)
        if direction is None or not (math.isfinite(x) and math.isfinite(y)):
            return math.nan
        dx, dy = curve.derivative(t)
        return dx * direction[1] - dy * direction[0]

    reach = 2.0 * spacing
    low, high = s - reach, s + reach
    f_low, f_high = cross(low), cross(high)
    if not (math.isfinite(f_low) and math.isfinite(f_high)) or (f_low < 0.0) == (f_high < 0.0):
        return s
    polished = _bisect_root(cross, low, high, f_low)
    if polished is None:
        return s
    allowed = abs(_raw_gap(curve, other, s)) + other.noise(*curve.point(s))
    return polished if abs(_raw_gap(curve, other, polished)) <= allowed else s


def _raw_gap(curve: _Curve, other: _ImplicitShape, s: float) -> float:
    x, y = curve.point(s)
    value = other.implicit(x, y) if math.isfinite(x) and math.isfinite(y) else math.nan
    return value if math.isfinite(value) else math.inf


def _bisect_root(f: Callable[[float], float], low: float, high: float, f_low: float) -> Optional[float]:
    """Bisect a sign-change bracket down to adjacent floats; None where f is undefined."""
    for _ in range(2 * _BISECTION_STEPS):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        value = f(middle)
        if not math.isfinite(value):
            return None
        if value == 0.0:
            return middle
        if (value < 0.0) == (f_low < 0.0):
            low, f_low = middle, value
        else:
            high = middle
    return 0.5 * (low + high)


def _curve_hit(curve: _Curve, other: _ImplicitShape, s: float, touching: bool) -> Optional[_Hit]:
    x, y = curve.point(s)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    other_params = other.accepts(x, y)
    if other_params is None:
        return None
    params = {curve.name: curve.params(s), other.name: other_params}
    tangent = touching or _runs_parallel(curve.derivative(s), other.tangent_at(x, y))
    return _Hit(x, y, params, tangent)


def _runs_parallel(first: Point2, second: Optional[Point2]) -> bool:
    if second is None:
        return False
    sizes = math.hypot(*first) * math.hypot(*second)
    if not math.isfinite(sizes) or sizes == 0.0:
        return False
    return abs(first[0] * second[1] - first[1] * second[0]) <= _TANGENT_ANGLE * sizes


def _run_pieces(
    curve: _Curve,
    other: _ImplicitShape,
    gap: Callable[[float], float],
    run: Tuple[float, float],
    domain: Tuple[float, float],
    spacing: float,
) -> List[Tuple[float, float]]:
    """The parameter intervals of a run of zero gaps that both objects share (cut where a segment or arc ends)."""

    def shared(s: float) -> bool:
        x, y = curve.point(s)
        return gap(s) == 0.0 and other.accepts(x, y) is not None

    start, end = max(domain[0], run[0] - spacing), min(domain[1], run[1] + spacing)
    count = max(2, int(math.ceil((end - start) / spacing)))
    grid = [start + (end - start) * i / count for i in range(count)] + [end]
    flags = [shared(s) for s in grid]
    pieces: List[Tuple[float, float]] = []
    i = 0
    while i < len(grid):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(grid) and flags[j + 1]:
            j += 1
        first = grid[i] if i == 0 else _boundary(shared, grid[i], grid[i - 1])
        last = grid[j] if j == len(grid) - 1 else _boundary(shared, grid[j], grid[j + 1])
        pieces.append((first, last))
        i = j + 1
    return pieces


def _joined_at_seam(
    curve: _Curve, pieces: List[Tuple[float, float]], domain: Tuple[float, float], size: float
) -> List[Tuple[float, float, float]]:
    """Pieces as (first, last, parameter span); on a closed curve, the pieces at both ends of
    its parameter range are one piece running across the seam."""
    spans = [(first, last, last - first) for first, last in sorted(pieces)]
    if len(spans) < 2 or not _is_closed(curve, domain, size):
        return spans
    head, tail = spans[0], spans[-1]
    if head[0] != domain[0] or tail[1] != domain[1]:
        return spans
    return [(tail[0], head[1], tail[2] + head[2])] + spans[1:-1]


def _is_closed(curve: _Curve, domain: Tuple[float, float], size: float) -> bool:
    start, end = curve.point(domain[0]), curve.point(domain[1])
    if not all(math.isfinite(value) for value in start + end):
        return False
    return _same_point(start, end, size)


def _add_piece(
    found: _Found,
    curve: _Curve,
    other: _ImplicitShape,
    piece: Tuple[float, float],
    long_run: bool,
    size: float,
) -> None:
    """An overlap from the curve at ``first`` to ``last``; a single point when it has no length.

    A piece longer than a sample step whose ends meet went once round a closed curve: the
    whole circle or ellipse (or closed curve) is shared.
    """
    first, last = piece
    start, end = _snapped_end(other, curve.point(first)), _snapped_end(other, curve.point(last))
    if not _same_point(start, end, size):
        found.overlaps.append({"kind": "curve", "start": list(start), "end": list(end)})
    elif long_run:
        found.overlaps.append({"kind": _closed_overlap_kind(other)})
    else:
        hit = _curve_hit(curve, other, first, False)
        if hit is not None:
            found.hits.append(hit)


def _closed_overlap_kind(other: _ImplicitShape) -> str:
    if isinstance(other, CircleShape) and not other.is_arc:
        return "circle"
    if isinstance(other, EllipseShape):
        return "ellipse"
    return "curve"


def _snapped_end(other: _ImplicitShape, point: Point2) -> Point2:
    """An overlap end that bisection left just past a segment's end or an arc's end, moved onto it."""
    if isinstance(other, LineShape) and other.bounded:
        t = other.parameter_of(*point)
        if t < 0.0 or t > 1.0:
            return other.point_at(min(max(t, 0.0), 1.0))
    if isinstance(other, CircleShape) and other.arc_start is not None and other.arc_sweep is not None:
        offset = (other.angle_of(*point) - other.arc_start) % _TWO_PI
        if offset > other.arc_sweep:
            end = other.arc_sweep if offset - other.arc_sweep < _TWO_PI - offset else 0.0
            return other.point_at_angle(other.arc_start + end)
    return point


def _boundary(inside: Callable[[float], bool], s_in: float, s_out: float) -> float:
    """Bisect between a parameter where ``inside`` holds and one where it does not."""
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (s_in + s_out)
        if middle in (s_in, s_out):
            break
        if inside(middle):
            s_in = middle
        else:
            s_out = middle
    return s_in


def _point_hits(point: PointShape, other: _OpenShape) -> _Found:
    """A degenerate object: the point itself, when it lies on the other object."""
    if isinstance(other, ParametricShape):
        found = _curve_hits(other, point, other.t_min, other.t_max)
        for hit in found.hits:
            # The distance to a point only touches zero (no tangency); report the point itself
            hit.x, hit.y, hit.tangent = point.x, point.y, False
        return found
    found = _Found()
    if isinstance(other, PointShape):
        on_object = other.implicit(point.x, point.y) <= other.noise(point.x, point.y)
        params: Optional[Params] = {} if on_object else None
    else:
        value = other.implicit(point.x, point.y)
        tolerance = _on_object_tolerance(other, point.x, point.y)
        params = other.accepts(point.x, point.y) if abs(value) <= tolerance else None
    if params is not None:
        found.hits.append(_Hit(point.x, point.y, {point.name: {}, other.name: params}))
    return found


def _on_object_tolerance(shape: _ImplicitShape, x: float, y: float) -> float:
    """How far (in the shape's implicit value) a point may be off the shape and still lie on it."""
    if isinstance(shape, LineShape):
        return _coincidence_tolerance(shape.length, x, y, *shape.coordinates())
    if isinstance(shape, CircleShape):
        return _coincidence_tolerance(shape.r, x, y, shape.cx, shape.cy)
    if isinstance(shape, EllipseShape):
        # The implicit value is relative to the radii
        return _coincidence_tolerance(max(shape.rx, shape.ry), x, y, shape.cx, shape.cy) / min(shape.rx, shape.ry)
    if isinstance(shape, FunctionShape):
        return _coincidence_tolerance(max(1.0, abs(y)), x, y)
    return shape.noise(x, y)


def _parametric_pair(a: ParametricShape, b: ParametricShape) -> _Found:
    """Two parametric curves (walked in name order, so the result does not depend on argument order)."""
    first, second = (a, b) if a.name <= b.name else (b, a)
    size = _pair_size(first, second)
    found = _Found()
    result = intersect_curves(first, second, size, (first.extent(), second.extent()))
    windowed = []
    for curve, period in zip((first, second), result.periods):
        if period is not None:
            end = curve.t_min + period
            symbol = "θ" if curve.parameter_name == "theta" else curve.parameter_name
            found.notes.append(
                f"{curve.name} retraces itself every {_round(period)} in {symbol} (checked at every sample of its "
                f"range), so one period, {symbol} in [{_round(curve.t_min)}, {_round(end)}], was searched; its "
                "parameters are given in that period."
            )
            curve = ParametricShape(
                curve.name,
                curve.x_of_t,
                curve.y_of_t,
                curve.t_min,
                end,
                curve.pixels_per_unit,
                parameter_name=curve.parameter_name,
                pole=curve.pole,
            )
        windowed.append(curve)
    first, second = windowed[0], windowed[1]
    for hit in result.hits:
        params = {first.name: first.params(hit.s), second.name: second.params(hit.t)}
        found.hits.append(_Hit(hit.x, hit.y, params, hit.tangent))
    walks = ((first, result.first_pieces, result.spacing[0]), (second, result.second_pieces, result.spacing[1]))
    ends = [curve.point(value) for curve in (first, second) for value in (curve.t_min, curve.t_max)]
    for curve, pieces, spacing in walks:
        for low, high, span in _joined_at_seam(curve, pieces, (curve.t_min, curve.t_max), size):
            start, end = _snapped_to(ends, curve.point(low), size), _snapped_to(ends, curve.point(high), size)
            if not _same_point(start, end, size):
                found.overlaps.append({"kind": "curve", "start": list(start), "end": list(end)})
            elif span >= spacing:
                # Once round a closed curve: the whole curve is shared
                found.overlaps.append({"kind": "curve"})
    found.overlaps = _chained_overlaps(found.overlaps, size)
    if not result.complete:
        found.notes.append(
            f"The search for where {first.name} and {second.name} meet stopped at its work limit, so these results "
            "may be incomplete: intersections and overlaps may be missing. (Very long parameter ranges, very many "
            "crossings and curves running very close together over long stretches take the most work.)"
        )
    else:
        # Sampling cannot guarantee every crossing: reviews found rare single misses on long, intricate curves
        found.notes.append(CURVE_PAIR_SAMPLING_NOTE)
    return found


def _chained_overlaps(overlaps: List[Overlap], size: float) -> List[Overlap]:
    """Overlaps with ends that meet (stretches found from either curve) joined into one."""
    chained: List[Overlap] = []
    for overlap in overlaps:
        if "start" not in overlap or "end" not in overlap:
            chained.append(overlap)
            continue
        start, end = (overlap["start"][0], overlap["start"][1]), (overlap["end"][0], overlap["end"][1])
        for index, other in enumerate(chained):
            if "start" not in other or "end" not in other:
                continue
            first = (other["start"][0], other["start"][1])
            last = (other["end"][0], other["end"][1])
            if _same_point(last, start, size, _ABSORB_TOLERANCE):
                chained[index] = {"kind": "curve", "start": list(first), "end": list(end)}
                break
            if _same_point(end, first, size, _ABSORB_TOLERANCE):
                chained[index] = {"kind": "curve", "start": list(start), "end": list(last)}
                break
        else:
            chained.append(overlap)
    return chained


def _snapped_to(ends: List[Point2], point: Point2, size: float) -> Point2:
    """An overlap end bisected to within tolerance of a curve's end point, moved onto it."""
    for end in ends:
        if all(math.isfinite(value) for value in end) and _same_point(end, point, size, _ABSORB_TOLERANCE):
            return end
    return point


# ---------------------------------------------------------------------------
# Polygons
# ---------------------------------------------------------------------------

# Fractions of an edge (from a vertex) where the side of the other object is probed
# (the larger ones only when the nearer probes are lost in rounding: a tiny polygon far from
# the origin)
_PROBE_FRACTIONS = (1e-6, 1e-4, 1e-2, 0.1, 0.5)
# Angle (radians) within which a probe direction lies along a polygon's edge
_SECTOR_SLACK = 1e-9


class _PolygonHit:
    """A hit on polygon edges: the edges (index -> t) and vertex of each polygon, merged by location."""

    def __init__(self, hit: _Hit) -> None:
        self.x = hit.x
        self.y = hit.y
        self.tangent = hit.tangent
        self.params = hit.params
        self.on_edges: Dict[str, Dict[int, float]] = {}
        self.at_vertex: Dict[str, int] = {}


def _polygon_hits(first: Shape, second: Shape) -> _Found:
    """Intersect each polygon edge with the other object (or its edges) and merge the results."""
    polygon, other = (first, second) if isinstance(first, PolygonShape) else (second, first)
    assert isinstance(polygon, PolygonShape)
    if isinstance(other, PolygonShape) and other.name < polygon.name:
        polygon, other = other, polygon
    size = _pair_size(polygon, other)
    polygons = [polygon] + ([other] if isinstance(other, PolygonShape) else [])
    found = _Found()
    merged: List[_PolygonHit] = []
    for i, edge in enumerate(polygon.edges):
        if edge is None:
            continue
        if isinstance(other, PolygonShape):
            for j, other_edge in enumerate(other.edges):
                if other_edge is not None:
                    edge_found = _line_line(edge, other_edge)
                    _collect_edge_hits(edge_found, {polygon.name: i, other.name: j}, polygons, size, found, merged)
        else:
            _collect_edge_hits(_ordered_dispatch(edge, other), {polygon.name: i}, polygons, size, found, merged)
    for record in merged:
        if record.at_vertex:
            touching = _corner_touch(record, polygon, other)
            if touching is not None:
                record.tangent = touching
        found.hits.append(_polygon_hit(record, polygons))
    return found


def _collect_edge_hits(
    edge_found: _Found,
    edge_of: Dict[str, int],
    polygons: List[PolygonShape],
    size: float,
    found: _Found,
    merged: List[_PolygonHit],
) -> None:
    """Add one edge pair's hits (snapped to a vertex within tolerance, merged by location) and
    overlaps; its notes (parallel edges and the like) are about single edges and are dropped."""
    found.overlaps.extend(edge_found.overlaps)
    for hit in edge_found.hits:
        record = _PolygonHit(hit)
        for shape in polygons:
            index = edge_of[shape.name]
            record.on_edges[shape.name] = {index: hit.params.get(shape.name, {}).get("t", 0.0)}
            vertex = _vertex_at(shape, index, (record.x, record.y), size)
            if vertex is not None:
                record.at_vertex[shape.name] = vertex
                if len(record.at_vertex) == 1:
                    record.x, record.y = shape.vertices[vertex]
        same = [m for m in merged if _same_point((m.x, m.y), (record.x, record.y), size)]
        if not same:
            merged.append(record)
            continue
        target = same[0]
        target.tangent = target.tangent or record.tangent
        for name, edges in record.on_edges.items():
            kept = target.on_edges.setdefault(name, {})
            for index, t in edges.items():
                # Not setdefault: Brython's dict.setdefault turns int keys into strings
                if index not in kept:
                    kept[index] = t
        for name, vertex in record.at_vertex.items():
            target.at_vertex.setdefault(name, vertex)


def _vertex_at(polygon: PolygonShape, edge: int, point: Point2, size: float) -> Optional[int]:
    """The vertex at either end of ``edge`` that ``point`` is (within tolerance), if any."""
    count = len(polygon.vertices)
    for k in (edge, (edge + 1) % count):
        if _same_point(polygon.vertices[k], point, size):
            return k
    return None


def _polygon_hit(record: _PolygonHit, polygons: List[PolygonShape]) -> _Hit:
    """The merged hit with each polygon's edge, t, edge names and vertex."""
    polygon_names = {polygon.name for polygon in polygons}
    params = {name: values for name, values in record.params.items() if name not in polygon_names}
    hit = _Hit(record.x, record.y, params, record.tangent)
    for polygon in polygons:
        vertex = record.at_vertex.get(polygon.name)
        if vertex is not None:
            outgoing = polygon.outgoing_edge(vertex)
            hit.params[polygon.name] = {"edge": outgoing, "t": 0.0}
            incoming = polygon.incoming_edge(vertex)
            hit.edges[polygon.name] = [polygon.edge_names[incoming], polygon.edge_names[outgoing]]
            hit.vertex[polygon.name] = polygon.vertex_names[vertex]
            continue
        edges = record.on_edges.get(polygon.name, {})
        if not edges:
            continue
        first = min(edges)
        hit.params[polygon.name] = {"edge": first, "t": edges[first]}
        hit.edges[polygon.name] = [polygon.edge_names[i] for i in sorted(edges)]
    return hit


def _corner_touch(record: _PolygonHit, polygon: PolygonShape, other: Shape) -> Optional[bool]:
    """At a vertex: True when the polygon's boundary stays on one side of the other object
    (touches it), False when it crosses, None when that cannot be told (an edge along it)."""
    corner = (record.x, record.y)
    vertex = record.at_vertex.get(polygon.name)
    if isinstance(other, PolygonShape):
        if vertex is None:
            # Only the other polygon has a corner here: probe this polygon's edge both ways
            return _same_sector(_local_directions(other, record, corner), _local_directions(polygon, record, corner))
        return _same_sector(_local_directions(polygon, record, corner), _local_directions(other, record, corner))
    if vertex is None:
        return None
    before, after = polygon.neighbours(vertex)
    if isinstance(other, ParametricShape):
        probes = _curve_probes(other, record, corner, (before, after))
        return None if probes is None else _same_sector((_minus(before, corner), _minus(after, corner)), probes)
    return _same_side(other, corner, before, after)


def _local_directions(polygon: PolygonShape, record: _PolygonHit, corner: Point2) -> Tuple[Point2, Point2]:
    """The two directions the polygon's boundary leaves ``corner`` in (along its edges)."""
    vertex = record.at_vertex.get(polygon.name)
    if vertex is not None:
        before, after = polygon.neighbours(vertex)
        return (_minus(before, corner), _minus(after, corner))
    edge = polygon.edges[min(record.on_edges[polygon.name])]
    assert edge is not None
    return ((edge.dx, edge.dy), (-edge.dx, -edge.dy))


def _curve_probes(
    curve: ParametricShape, record: _PolygonHit, corner: Point2, neighbours: Tuple[Point2, Point2]
) -> Optional[Tuple[Point2, Point2]]:
    """Directions from the corner to the curve a little before and after it.

    On a closed curve the probes wrap across its seam. Where an open curve ends at the
    corner, the curve is taken to run on straight (as a segment's line is), so the one probe
    there is and its opposite direction are used.
    """
    s = record.params.get(curve.name, {}).get(curve.parameter_name)
    if s is None:
        return None
    speed = math.hypot(*curve.derivative(s))
    if not math.isfinite(speed) or speed == 0.0:
        return None
    closed = _is_closed(curve, (curve.t_min, curve.t_max), max(curve.extent(), _EPS))
    span = curve.t_max - curve.t_min
    shortest = min(_distance(neighbours[0], corner), _distance(neighbours[1], corner))
    for fraction in _PROBE_FRACTIONS:
        step = fraction * shortest / speed
        directions: List[Optional[Point2]] = []
        for value in (s - step, s + step):
            if not curve.t_min <= value <= curve.t_max:
                if not closed or span <= 0.0:
                    directions.append(None)
                    continue
                value = curve.t_min + (value - curve.t_min) % span
            p = curve.point(value)
            far = all(math.isfinite(v) for v in p) and _distance(p, corner) > 0.0
            directions.append(_minus(p, corner) if far else None)
        before, after = directions
        if before is not None and after is not None:
            return (before, after)
        if before is not None or after is not None:
            known = before if before is not None else after
            assert known is not None
            if (s - step < curve.t_min) != (s + step > curve.t_max):
                # The curve ends at the corner: continue it straight
                return (known, (-known[0], -known[1]))
    return None


def _same_side(other: _OpenShape, corner: Point2, before: Point2, after: Point2) -> Optional[bool]:
    """Whether points a little along both edges from the corner lie on the same side of the other object."""
    if isinstance(other, (PointShape, ParametricShape)):
        return None
    for fraction in _PROBE_FRACTIONS:
        sides = []
        for neighbour in (before, after):
            x = corner[0] + fraction * (neighbour[0] - corner[0])
            y = corner[1] + fraction * (neighbour[1] - corner[1])
            value = other.implicit(x, y)
            if not math.isfinite(value):
                return None
            if abs(value) > other.noise(x, y):
                sides.append(value > 0.0)
        if len(sides) == 2:
            return sides[0] == sides[1]
    return None


def _same_sector(rays: Tuple[Point2, Point2], probes: Tuple[Point2, Point2]) -> Optional[bool]:
    """Whether both probe directions lie in the same one of the two sectors the rays cut the
    plane into (None when a probe runs along a ray)."""
    start = math.atan2(rays[0][1], rays[0][0])
    span = (math.atan2(rays[1][1], rays[1][0]) - start) % _TWO_PI

    def sector(direction: Point2) -> Optional[bool]:
        offset = (math.atan2(direction[1], direction[0]) - start) % _TWO_PI
        if offset < _SECTOR_SLACK or offset > _TWO_PI - _SECTOR_SLACK or abs(offset - span) < _SECTOR_SLACK:
            return None
        return offset < span

    first, second = sector(probes[0]), sector(probes[1])
    if first is None or second is None:
        return None
    return first == second


def _minus(p: Point2, q: Point2) -> Point2:
    return (p[0] - q[0], p[1] - q[1])


def _distance(p: Point2, q: Point2) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


# ---------------------------------------------------------------------------
# Merging, rounding and the report
# ---------------------------------------------------------------------------


def _report(found: _Found, max_results: int, size: float) -> IntersectionReport:
    """``size`` is the smaller object's size: it, not the distance from the origin, sets which
    points are one point and how many digits tell the points apart."""
    hits = [hit for hit in _merged_hits(found.hits, size) if not _is_overlap_end(hit, found.overlaps, size)]
    points = sorted((_rounded_point(hit, size) for hit in hits), key=lambda point: (point["x"], point["y"]))
    limit = max(0, int(max_results))
    overlaps = [_rounded_overlap(overlap, size) for overlap in found.overlaps]
    return {
        "points": points[:limit],
        "overlaps": overlaps,
        "total_found": len(points),
        "truncated": len(points) > limit,
        "notes": list(found.notes),
    }


def _add_shared_pole(found: _Found, first: Shape, second: Shape) -> None:
    """Add a polar curve's pole when the other object also passes through it and no hit is there yet.

    The sampled search often misses the pole: a polar curve reaches it at an end of its range
    (the spiral r = θ from 0), at a domain edge (the lobes of r = sqrt(sin(2θ)) and
    r = sqrt(cos(2θ))) or at a cusp (the cardioid 1 + cos(θ)), and another polar curve may
    reach it at a different θ.
    """
    if found.overlaps or isinstance(first, PolygonShape) or isinstance(second, PolygonShape):
        return
    polar = first if getattr(first, "pole", None) is not None else second
    pole = getattr(polar, "pole", None)
    if pole is None:
        return
    if any(math.hypot(hit.x - pole[0], hit.y - pole[1]) <= _pole_reach(polar, pole) for hit in found.hits):
        return
    params: Dict[str, Params] = {}
    # The cheap checks of a segment, circle or graph first; a curve is searched for its pole
    for shape in sorted((first, second), key=lambda shape: isinstance(shape, ParametricShape)):
        shape_params = _params_at_pole(shape, pole, _pole_reach(shape, pole))
        if shape_params is None:
            return
        if shape_params:
            params[shape.name] = shape_params
    found.hits.append(_Hit(float(pole[0]), float(pole[1]), params))


def _params_at_pole(shape: Shape, pole: Point2, reach: float) -> Optional[Params]:
    """The shape's parameters at the pole when it passes within ``reach`` of it, else None."""
    if isinstance(shape, ParametricShape):
        t = _pole_parameter(shape, pole, reach)
        return None if t is None else shape.params(t)
    implicit = getattr(shape, "implicit", None)
    if implicit is None:
        return None
    value = implicit(pole[0], pole[1])
    if not (math.isfinite(value) and abs(value) <= reach):
        return None
    params: Optional[Params] = shape.accepts(pole[0], pole[1])  # type: ignore[union-attr]
    return params


def _pole_parameter(curve: ParametricShape, pole: Point2, reach: float) -> Optional[float]:
    """A parameter where the curve is within ``reach`` of the pole, or None.

    The curve is sampled; each local minimum of the distance to the pole is refined by a
    golden-section search between its neighbours, and each domain edge by bisection.
    """
    count = _POLE_SAMPLES
    span = curve.t_max - curve.t_min
    ts = [curve.t_min + span * i / count for i in range(count + 1)]

    def distance(t: float) -> float:
        x, y = curve.point(t)
        value = math.hypot(x - pole[0], y - pole[1])
        return value if math.isfinite(value) else math.inf

    values = [distance(t) for t in ts]
    candidates: List[Tuple[float, float, float]] = []
    for i, value in enumerate(values):
        if not math.isfinite(value):
            continue
        left = values[i - 1] if i > 0 else math.inf
        right = values[i + 1] if i < count else math.inf
        if value <= left and value <= right:
            candidates.append((value, ts[max(i - 1, 0)], ts[min(i + 1, count)]))
        for neighbour in (i - 1, i + 1):
            if not 0 <= neighbour <= count or math.isfinite(values[neighbour]):
                continue
            # A domain edge between this sample and its neighbour: bisect toward the undefined side
            good, bad = ts[i], ts[neighbour]
            for _ in range(_POLE_BISECTIONS):
                middle = (good + bad) / 2.0
                if math.isfinite(distance(middle)):
                    good = middle
                else:
                    bad = middle
            if distance(good) <= reach:
                return good
    for _, low, high in sorted(candidates)[:_POLE_CANDIDATES]:
        t = _golden_minimum(distance, low, high)
        if distance(t) <= reach:
            return t
    return None


def _golden_minimum(f: Callable[[float], float], low: float, high: float) -> float:
    """Where f is least on [low, high] (golden-section search; f is unimodal there)."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = low, high
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(_POLE_BISECTIONS * 2):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = f(d)
    candidates = [(f(a), a), (fc, c), (fd, d), (f(b), b)]
    return min(candidates)[1]


def _snap_to_poles(found: _Found, first: Shape, second: Shape) -> None:
    """Put hits within _POLE_TOLERANCE (of the polar curve's size) of its pole exactly on it.

    A polar curve whose r is a square root reaches the pole at the edge of its domain, where
    a rounding unit of θ moves the point by about the square root of one: the lobes of
    r = sqrt(4cos(2θ)) meet a line through the origin at points 1e-8 apart, which would be
    reported as several points instead of one.
    """
    if not found.hits:
        return
    poles: List[Tuple[Point2, float]] = []
    for shape in (first, second):
        pole: Optional[Point2] = getattr(shape, "pole", None)
        if pole is not None:
            poles.append((pole, _pole_reach(shape, pole)))
    for hit in found.hits:
        for (px, py), reach in poles:
            if math.hypot(hit.x - px, hit.y - py) <= reach:
                hit.x, hit.y = float(px), float(py)
                break


def _pole_reach(shape: Shape, pole: Point2) -> float:
    """How close to the pole a point of this object is on it: _POLE_TOLERANCE of its typical size.

    A curve's size is its median distance from the pole over a coarse sampling, not its
    extent, which a sample next to an asymptote (r = sec(θ) at θ = π/2) makes huge. The error
    near the pole comes from the polar curve (about 1e-8 of its size), however small the
    other object is.
    """
    if isinstance(shape, ParametricShape):
        distances = []
        for i in range(_POLE_SCALE_SAMPLES + 1):
            x, y = shape.point(shape.t_min + (shape.t_max - shape.t_min) * i / _POLE_SCALE_SAMPLES)
            distance = math.hypot(x - pole[0], y - pole[1])
            if math.isfinite(distance):
                distances.append(distance)
        distances.sort()
        size = distances[len(distances) // 2] if distances else 0.0
    else:
        size = _shape_size(shape)
    return _POLE_TOLERANCE * (size if math.isfinite(size) and size > 0.0 else 1.0)


def _merged_hits(hits: List[_Hit], size: float) -> List[_Hit]:
    """One hit per location (a root found from both ends of a closed curve's turn).

    Hits are filed by x in slots as wide as the largest merge distance, so each is compared
    only with the hits in its own and the neighbouring slots.
    """
    merged: List[_Hit] = []
    if not hits:
        return merged
    magnitude = max(max(abs(hit.x), abs(hit.y)) for hit in hits)
    width = _MERGE_TOLERANCE * size + _SAME_POINT_ULPS * _EPS * magnitude
    slots: Dict[int, List[int]] = {}
    for hit in hits:
        slot = int(math.floor(hit.x / width)) if width > 0.0 and math.isfinite(hit.x) else 0
        nearby = sorted(i for key in (slot - 1, slot, slot + 1) for i in slots.get(key, []))
        same = [merged[i] for i in nearby if _same_point((merged[i].x, merged[i].y), (hit.x, hit.y), size)]
        if same:
            same[0].tangent = same[0].tangent or hit.tangent
            for name, edges in hit.edges.items():
                kept = same[0].edges.setdefault(name, [])
                kept.extend(edge for edge in edges if edge not in kept)
            for name, vertex in hit.vertex.items():
                same[0].vertex.setdefault(name, vertex)
            continue
        # Not setdefault: Brython's dict.setdefault turns int keys into strings
        if slot in slots:
            slots[slot].append(len(merged))
        else:
            slots[slot] = [len(merged)]
        merged.append(hit)
    return merged


def _is_overlap_end(hit: _Hit, overlaps: List[Overlap], size: float) -> bool:
    """A point at (or within rounding of) the end of a reported overlap is part of it."""
    ends = [overlap["start"] for overlap in overlaps if "start" in overlap]
    ends += [overlap["end"] for overlap in overlaps if "end" in overlap]
    return any(_same_point((end[0], end[1]), (hit.x, hit.y), size, _ABSORB_TOLERANCE) for end in ends)


def _same_point(p: Point2, q: Point2, size: float, tolerance: float = _MERGE_TOLERANCE) -> bool:
    """p and q are one point: within ``tolerance`` of the objects' size, plus coordinate rounding."""
    magnitude = max(abs(p[0]), abs(p[1]), abs(q[0]), abs(q[1]))
    limit = tolerance * size + _SAME_POINT_ULPS * _EPS * magnitude
    return math.hypot(p[0] - q[0], p[1] - q[1]) <= limit


def _shape_size(shape: Union[Shape, _EllipseCurve]) -> float:
    """The object's own size (length, radius, extent), which tolerances are relative to."""
    if isinstance(shape, LineShape):
        return shape.length
    if isinstance(shape, CircleShape):
        return shape.r
    if isinstance(shape, EllipseShape):
        return max(shape.rx, shape.ry)
    if isinstance(shape, _EllipseCurve):
        return max(shape.ellipse.rx, shape.ellipse.ry)
    if isinstance(shape, FunctionShape):
        return shape.right - shape.left
    if isinstance(shape, ParametricShape):
        return shape.extent()
    if isinstance(shape, PolygonShape):
        return shape.size()
    return 0.0


def _pair_size(a: Union[Shape, _EllipseCurve], b: Union[Shape, _EllipseCurve]) -> float:
    """The smaller positive size of the two objects (1 when neither has one)."""
    sizes = [size for size in (_shape_size(a), _shape_size(b)) if math.isfinite(size) and size > 0.0]
    return min(sizes) if sizes else 1.0


def _rounded_point(hit: _Hit, size: float) -> IntersectionPoint:
    x, y = _round_pair((hit.x, hit.y), size)
    point: IntersectionPoint = {"x": x, "y": y}
    params = {name: _rounded_params(values) for name, values in hit.params.items() if values}
    if params:
        point["params"] = params
    if hit.edges:
        point["edges"] = {name: list(edges) for name, edges in hit.edges.items()}
    if hit.vertex:
        point["vertex"] = dict(hit.vertex)
    if hit.tangent:
        point["tangent"] = True
    return point


def _rounded_params(values: Params) -> Params:
    rounded: Params = {}
    for key, value in values.items():
        if key == "edge":
            rounded[key] = int(value)
        elif key == "angle":
            angle = _round(value % _TWO_PI, _TWO_PI)
            rounded[key] = 0.0 if angle >= _round(_TWO_PI) else angle
        else:
            rounded[key] = _round(value)
    return rounded


def _rounded_overlap(overlap: Overlap, size: float) -> Overlap:
    result: Overlap = {"kind": overlap["kind"]}
    if "start" in overlap:
        result["start"] = _round_pair(overlap["start"], size)
    if "end" in overlap:
        result["end"] = _round_pair(overlap["end"], size)
    return result


def _round_pair(pair: Sequence[float], size: float) -> List[float]:
    """Round a point's coordinates to 10 significant digits of the object's size.

    Near the origin that is 10 significant digits; a small object far from it keeps more,
    so points a radius apart stay apart, but never digits below the rounding of the
    coordinates themselves (1000000.000005, not 1000000.0000049999). Values within rounding
    of zero, or within 1e-12 of the size, are 0.
    """
    magnitude = max(1.0, abs(pair[0]), abs(pair[1]))
    digits = _REPORT_DIGITS
    if 0.0 < size < magnitude:
        digits = min(_MAX_DIGITS, _REPORT_DIGITS + int(math.ceil(math.log10(magnitude / size))))
    resolution = _ROUNDING_UNITS * _EPS * magnitude
    floor = max(_ZERO_FLOOR * min(magnitude, size), resolution)
    return [_round_digits(value, digits, floor, resolution) for value in pair[:2]]


def _round_digits(value: float, digits: int, floor: float, resolution: float) -> float:
    """``digits`` significant digits, but no decimal finer than ``resolution``."""
    if not math.isfinite(value):
        return value
    if abs(value) <= floor:
        return 0.0
    significant_decimals = digits - 1 - int(math.floor(math.log10(abs(value))))
    resolved_decimals = -int(math.floor(math.log10(resolution)))
    if 0 <= resolved_decimals < significant_decimals:
        return float(f"{value:.{resolved_decimals}f}") + 0.0
    return float(f"{value:.{digits}g}") + 0.0


def _round(value: float, size: float = 1.0) -> float:
    """10 significant digits; values within 1e-12 of ``size`` of zero (and -0.0) are 0.0."""
    if not math.isfinite(value):
        return value
    if abs(value) <= _ZERO_FLOOR * size:
        return 0.0
    return float(f"{value:.{_REPORT_DIGITS}g}") + 0.0


def _safe_float(f: Callable[[float], float], x: float) -> float:
    """f(x) as a real float; NaN when f fails or is complex."""
    try:
        value = f(x)
    except Exception:
        return math.nan
    if isinstance(value, complex):
        if value.imag != 0:
            return math.nan
        value = value.real
    try:
        return float(value)
    except Exception:
        return math.nan
