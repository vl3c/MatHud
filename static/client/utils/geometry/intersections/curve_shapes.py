"""Curves given by functions, the unions of shapes, and the size of a shape."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

from utils.calculus.function_features.sampling import MAX_SAMPLES, sample_count
from utils.geometry.intersections.intersection_types import Params
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape, PolygonShape
from utils.geometry.intersections.tolerances import EPS, NOISE_FACTOR, TWO_PI, Point2, same_point

# Samples of one turn of an ellipse, and the minimum / estimate count for parametric curves
CONIC_SAMPLES = 1024
_MIN_CURVE_SAMPLES = 1000
_CURVE_PROBE_SAMPLES = 256
_SAMPLES_PER_PIXEL = 2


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
        return NOISE_FACTOR * EPS * (abs(x) + abs(y) + (abs(value) if math.isfinite(value) else 0.0))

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
    edge of its domain; hits that close to it are the pole itself (see snap_to_poles).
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


Shape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape, ParametricShape, PolygonShape]
OpenShape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape, ParametricShape]
ImplicitShape = Union[PointShape, LineShape, CircleShape, EllipseShape, FunctionShape]


class EllipseCurve:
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
        return {"angle": angle % TWO_PI}

    def samples(self, span: float) -> int:
        return CONIC_SAMPLES


Curve = Union[FunctionShape, ParametricShape, EllipseCurve]


def is_closed(curve: Curve, domain: Tuple[float, float], size: float) -> bool:
    start, end = curve.point(domain[0]), curve.point(domain[1])
    if not all(math.isfinite(value) for value in start + end):
        return False
    return same_point(start, end, size)


def shape_size(shape: Union[Shape, EllipseCurve]) -> float:
    """The object's own size (length, radius, extent), which tolerances are relative to."""
    if isinstance(shape, LineShape):
        return shape.length
    if isinstance(shape, CircleShape):
        return shape.r
    if isinstance(shape, EllipseShape):
        return max(shape.rx, shape.ry)
    if isinstance(shape, EllipseCurve):
        return max(shape.ellipse.rx, shape.ellipse.ry)
    if isinstance(shape, FunctionShape):
        return shape.right - shape.left
    if isinstance(shape, ParametricShape):
        return shape.extent()
    if isinstance(shape, PolygonShape):
        return shape.size()
    return 0.0


def pair_size(a: Union[Shape, EllipseCurve], b: Union[Shape, EllipseCurve]) -> float:
    """The smaller positive size of the two objects (1 when neither has one)."""
    sizes = [size for size in (shape_size(a), shape_size(b)) if math.isfinite(size) and size > 0.0]
    return min(sizes) if sizes else 1.0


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
