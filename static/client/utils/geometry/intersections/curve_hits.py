"""Points and stretches where a curve given by functions meets another shape."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Tuple

from utils.calculus.curve_pair_intersections import intersect_curves
from utils.calculus.function_features.find_features import scan_roots
from utils.geometry.intersections.curve_shapes import (
    Curve,
    FunctionShape,
    ImplicitShape,
    OpenShape,
    ParametricShape,
    is_closed,
    pair_size,
)
from utils.geometry.intersections.intersection_types import Found, Hit, Overlap, Params
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PointShape
from utils.geometry.intersections.tolerances import (
    ABSORB_TOLERANCE,
    TWO_PI,
    Point2,
    coincidence_tolerance,
    round_reported,
    same_point,
)

# Always given for two parametric curves whose search finished: they are intersected by
# sampling, which cannot guarantee every crossing
CURVE_PAIR_SAMPLING_NOTE = (
    "Two parametric or polar curves are intersected by sampling them: on long or intricate curves a crossing "
    "can occasionally be missed. Narrow a curve's t (or θ) range to check a region."
)
# Sine of the angle between two curves at a numeric crossing below which they are tangent
_TANGENT_ANGLE = 1e-7
# Padding of a function's search range beyond the other object's x extent
_EXTENT_PADDING = 1e-3
_BISECTION_STEPS = 60


def function_hits(function: FunctionShape, other: ImplicitShape) -> Found:
    """Search along the function, over the other object's x extent (padded) within its range."""
    left, right = function.left, function.right
    extent = other.x_extent()
    if extent is not None:
        pad = _EXTENT_PADDING * (extent[1] - extent[0]) + 1e-9 * max(1.0, abs(extent[0]), abs(extent[1]))
        left, right = max(left, extent[0] - pad), min(right, extent[1] + pad)
    if not left < right:
        found = Found()
        found.notes.append(f"{function.name} is not plotted where {other.name} is.")
        return found
    return curve_hits(function, other, left, right)


def curve_hits(curve: Curve, other: ImplicitShape, low: float, high: float, runs_touch: bool = False) -> Found:
    """Roots of the other object's implicit value along the curve, filtered to both objects.

    A run where the value is zero is an overlap, or with ``runs_touch`` one tangent point.
    """
    found = Found()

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
    size = pair_size(curve, other)
    for first, last, span in _joined_at_seam(curve, pieces, (low, high), size):
        _add_piece(found, curve, other, (first, last), span >= spacing, size)
    return found


def _polished_tangency(curve: Curve, other: ImplicitShape, s: float, spacing: float) -> float:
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


def _raw_gap(curve: Curve, other: ImplicitShape, s: float) -> float:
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


def _curve_hit(curve: Curve, other: ImplicitShape, s: float, touching: bool) -> Optional[Hit]:
    x, y = curve.point(s)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    other_params = other.accepts(x, y)
    if other_params is None:
        return None
    params = {curve.name: curve.params(s), other.name: other_params}
    tangent = touching or _runs_parallel(curve.derivative(s), other.tangent_at(x, y))
    return Hit(x, y, params, tangent)


def _runs_parallel(first: Point2, second: Optional[Point2]) -> bool:
    if second is None:
        return False
    sizes = math.hypot(*first) * math.hypot(*second)
    if not math.isfinite(sizes) or sizes == 0.0:
        return False
    return abs(first[0] * second[1] - first[1] * second[0]) <= _TANGENT_ANGLE * sizes


def _run_pieces(
    curve: Curve,
    other: ImplicitShape,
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
    curve: Curve, pieces: List[Tuple[float, float]], domain: Tuple[float, float], size: float
) -> List[Tuple[float, float, float]]:
    """Pieces as (first, last, parameter span); on a closed curve, the pieces at both ends of
    its parameter range are one piece running across the seam."""
    spans = [(first, last, last - first) for first, last in sorted(pieces)]
    if len(spans) < 2 or not is_closed(curve, domain, size):
        return spans
    head, tail = spans[0], spans[-1]
    if head[0] != domain[0] or tail[1] != domain[1]:
        return spans
    return [(tail[0], head[1], tail[2] + head[2])] + spans[1:-1]


def _add_piece(
    found: Found,
    curve: Curve,
    other: ImplicitShape,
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
    if not same_point(start, end, size):
        found.overlaps.append({"kind": "curve", "start": list(start), "end": list(end)})
    elif long_run:
        found.overlaps.append({"kind": _closed_overlap_kind(other)})
    else:
        hit = _curve_hit(curve, other, first, False)
        if hit is not None:
            found.hits.append(hit)


def _closed_overlap_kind(other: ImplicitShape) -> str:
    if isinstance(other, CircleShape) and not other.is_arc:
        return "circle"
    if isinstance(other, EllipseShape):
        return "ellipse"
    return "curve"


def _snapped_end(other: ImplicitShape, point: Point2) -> Point2:
    """An overlap end that bisection left just past a segment's end or an arc's end, moved onto it."""
    if isinstance(other, LineShape) and other.bounded:
        t = other.parameter_of(*point)
        if t < 0.0 or t > 1.0:
            return other.point_at(min(max(t, 0.0), 1.0))
    if isinstance(other, CircleShape) and other.arc_start is not None and other.arc_sweep is not None:
        offset = (other.angle_of(*point) - other.arc_start) % TWO_PI
        if offset > other.arc_sweep:
            end = other.arc_sweep if offset - other.arc_sweep < TWO_PI - offset else 0.0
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


def point_hits(point: PointShape, other: OpenShape) -> Found:
    """A degenerate object: the point itself, when it lies on the other object."""
    if isinstance(other, ParametricShape):
        found = curve_hits(other, point, other.t_min, other.t_max)
        for hit in found.hits:
            # The distance to a point only touches zero (no tangency); report the point itself
            hit.x, hit.y, hit.tangent = point.x, point.y, False
        return found
    found = Found()
    if isinstance(other, PointShape):
        on_object = other.implicit(point.x, point.y) <= other.noise(point.x, point.y)
        params: Optional[Params] = {} if on_object else None
    else:
        value = other.implicit(point.x, point.y)
        tolerance = _on_object_tolerance(other, point.x, point.y)
        params = other.accepts(point.x, point.y) if abs(value) <= tolerance else None
    if params is not None:
        found.hits.append(Hit(point.x, point.y, {point.name: {}, other.name: params}))
    return found


def _on_object_tolerance(shape: ImplicitShape, x: float, y: float) -> float:
    """How far (in the shape's implicit value) a point may be off the shape and still lie on it."""
    if isinstance(shape, LineShape):
        return coincidence_tolerance(shape.length, x, y, *shape.coordinates())
    if isinstance(shape, CircleShape):
        return coincidence_tolerance(shape.r, x, y, shape.cx, shape.cy)
    if isinstance(shape, EllipseShape):
        # The implicit value is relative to the radii
        return coincidence_tolerance(max(shape.rx, shape.ry), x, y, shape.cx, shape.cy) / min(shape.rx, shape.ry)
    if isinstance(shape, FunctionShape):
        return coincidence_tolerance(max(1.0, abs(y)), x, y)
    return shape.noise(x, y)


def parametric_pair(a: ParametricShape, b: ParametricShape) -> Found:
    """Two parametric curves (walked in name order, so the result does not depend on argument order)."""
    first, second = (a, b) if a.name <= b.name else (b, a)
    size = pair_size(first, second)
    found = Found()
    result = intersect_curves(first, second, size, (first.extent(), second.extent()))
    windowed = []
    for curve, period in zip((first, second), result.periods):
        if period is not None:
            end = curve.t_min + period
            symbol = "θ" if curve.parameter_name == "theta" else curve.parameter_name
            found.notes.append(
                f"{curve.name} retraces itself every {round_reported(period)} in {symbol} (checked at every sample of its "
                f"range), so one period, {symbol} in [{round_reported(curve.t_min)}, {round_reported(end)}], was searched; its "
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
        found.hits.append(Hit(hit.x, hit.y, params, hit.tangent))
    walks = ((first, result.first_pieces, result.spacing[0]), (second, result.second_pieces, result.spacing[1]))
    ends = [curve.point(value) for curve in (first, second) for value in (curve.t_min, curve.t_max)]
    for curve, pieces, spacing in walks:
        for low, high, span in _joined_at_seam(curve, pieces, (curve.t_min, curve.t_max), size):
            start, end = _snapped_to(ends, curve.point(low), size), _snapped_to(ends, curve.point(high), size)
            if not same_point(start, end, size):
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
            if same_point(last, start, size, ABSORB_TOLERANCE):
                chained[index] = {"kind": "curve", "start": list(first), "end": list(end)}
                break
            if same_point(end, first, size, ABSORB_TOLERANCE):
                chained[index] = {"kind": "curve", "start": list(start), "end": list(last)}
                break
        else:
            chained.append(overlap)
    return chained


def _snapped_to(ends: List[Point2], point: Point2, size: float) -> Point2:
    """An overlap end bisected to within tolerance of a curve's end point, moved onto it."""
    for end in ends:
        if all(math.isfinite(value) for value in end) and same_point(end, point, size, ABSORB_TOLERANCE):
            return end
    return point
