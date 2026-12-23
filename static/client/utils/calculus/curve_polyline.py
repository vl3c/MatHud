"""A curve sampled adaptively as a polyline, the segments of two polylines that come close, and repeats."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Protocol, Tuple


Point2 = Tuple[float, float]

EPS = 2.220446049250313e-16
ROUNDING_UNITS = 16.0
# An interval is halved while its midpoint is farther than this fraction of the chord from
# the chord's midpoint (about 0.4 radians of turning)
_DEVIATION_RATIO = 0.05
_REFINE_PASSES = 8
# Segments this many of their lengths apart are near (the polylines' error is far smaller)
NEAR_FACTOR = 0.12
# Slack of a segment parameter beyond [0, 1] when two polyline segments cross
_SEGMENT_SLACK = 1e-9
_LEAF_SIZE = 2
# Periods 2*pi*p/q tried for a curve that retraces itself (q up to this), checked at this many
# points within this fraction of its extent (times 1 + |t| + period, for rounding)
_PERIOD_DENOMINATOR = 12
_PERIOD_CHECKS = 12
_PERIOD_TOLERANCE = 1e-9
# Periods that pass the spot checks but are then checked at every sample, at most
_PERIOD_FULL_CHECKS = 2
# First grid of a curve (its own sample count, at most this many) and most samples after
# refinement by turning
_PROBE_SAMPLES = 1500
_MAX_SAMPLES = 32000
# Work allowed for the whole search, sampling included (about 0.1 s in CPython, 2.5 s in the
# browser), in curve evaluations: a derivative counts two, a pair of tree nodes or polyline
# segments compared one, a crossing pair kept _CROSSING_PAIR_WORK (a near one
# _NEAR_PAIR_WORK) and a crossing pair checked against the points found _CHECK_WORK
# (curve_pair_intersections.py). Long
# ranges of curves that do not retrace themselves (incommensurate frequencies) stop there, the
# result marked incomplete; the first curve's segments are visited in order.
WORK_BUDGET = 150000
_CROSSING_PAIR_WORK = 5
_NEAR_PAIR_WORK = 2
# Shares of the budget by which refining the samples, the search for close segment pairs,
# and then the search for shared stretches must be done (_WALK_SHARE in
# curve_pair_intersections.py; the rest refines the crossings).
# Sampling comes first: a well-sampled curve keeps the later stages cheap
_SAMPLE_SHARE = 0.25
_PAIR_SHARE = 0.8


class Curve(Protocol):
    """What the search needs of a parametric curve (``ParametricShape`` provides it)."""

    t_min: float
    t_max: float

    def point(self, t: float) -> Point2: ...

    def derivative(self, t: float) -> Point2: ...

    def samples(self, span: float) -> int: ...


def repeat_period(line: Polyline, extent: float) -> Optional[float]:
    """The smallest period 2*pi*p/q (p, q up to 12) after which the curve retraces itself all
    along its range, when the range covers at least two of them; None otherwise.

    A period that holds at 12 points spread over the range is then checked at every sample the
    search took of the whole range (refined by its turning): each must match its counterpart
    shifted back into the first period, within 1e-9 of the curve's ``extent`` (more at large
    parameters). A change anywhere the samples see (a radius that grows late in the range, a
    bump) rules it out, and so does sampling cut short (the search is then incomplete anyway).
    """
    curve, low, high = line.curve, line.low, line.high
    span = high - low
    if line.cut_short or not span > 0.0 or not extent > 0.0:
        return None
    candidates = sorted({2.0 * math.pi * p / q for q in range(1, _PERIOD_DENOMINATOR + 1) for p in range(1, 13)})
    full_checks = 0
    for period in candidates:
        if 2.0 * period > span:
            break
        spot_checks = (low + (span - period) * (k + 0.5) / _PERIOD_CHECKS for k in range(_PERIOD_CHECKS))
        if not all(_repeats(curve, t, period, extent) for t in spot_checks):
            continue
        if _repeats_at_every_sample(line, period, extent):
            return period
        full_checks += 1
        if full_checks >= _PERIOD_FULL_CHECKS:
            break
    return None


def _repeats(curve: Curve, t: float, period: float, extent: float) -> bool:
    here, later = curve.point(t), curve.point(t + period)
    if not (finite(here) and finite(later)):
        return False
    return distance_between(here, later) <= _PERIOD_TOLERANCE * extent * (1.0 + abs(t) + period)


def _repeats_at_every_sample(line: Polyline, period: float, extent: float) -> bool:
    curve, low = line.curve, line.low
    for t, point in zip(line.ts, line.points):
        turns = math.floor((t - low) / period)
        if turns <= 0:
            continue
        base = curve.point(t - turns * period)
        if finite(point) != finite(base):
            return False
        if finite(point) and distance_between(point, base) > _PERIOD_TOLERANCE * extent * (1.0 + abs(t) + period):
            return False
    return True


def first_period(line: Polyline, period: float, work: List[int]) -> Polyline:
    """The polyline cut down to the curve's first period (its range narrowed to match)."""
    curve = line.curve
    end = line.low + period
    keep = 0
    while keep < len(line.ts) and line.ts[keep] < end:
        keep += 1
    ts, points, measured = line.ts[:keep], line.points[:keep], line.measured[: max(keep - 1, 0)]
    if keep:
        ts.append(end)
        points.append(curve.point(end))
        measured.append(-1.0)
    curve.t_max = end
    return Polyline(curve, work, (ts, points, measured, False))


def finite(point: Point2) -> bool:
    return math.isfinite(point[0]) and math.isfinite(point[1])


class Polyline:
    """Samples of a curve, the segments between consecutive finite samples, and a box tree."""

    def __init__(
        self,
        curve: Curve,
        work: List[int],
        samples: Optional[Tuple[List[float], List[Point2], List[float], bool]] = None,
    ) -> None:
        self.curve = curve
        self.low, self.high = float(curve.t_min), float(curve.t_max)
        if samples is None:
            # A first grid of the curve's own sample count (at most _PROBE_SAMPLES), then refined
            # by its turning: the samples follow the curve's complexity, not its length on screen
            count = max(2, min(int(curve.samples(self.high - self.low)), _PROBE_SAMPLES))
            samples = _adaptive_samples(curve, self.low, self.high, count, work)
        self.ts, self.points, measured, self.cut_short = samples
        self.measured = measured
        # The mean sample step
        self.spacing = (self.high - self.low) / (len(self.ts) - 1)
        # Segment k joins sample k and sample k + 1
        self.segments = [k for k in range(len(self.ts) - 1) if finite(self.points[k]) and finite(self.points[k + 1])]
        self.lengths: Dict[int, float] = {}
        # Each segment's bounding box (low x, low y, high x, high y)
        self.boxes: Dict[int, Tuple[float, float, float, float]] = {}
        # How far each segment's curve strays from it (its midpoint's distance; the segment's
        # length where that was not measured)
        self.devs: Dict[int, float] = {}
        for k in self.segments:
            (x0, y0), (x1, y1) = self.points[k], self.points[k + 1]
            self.lengths[k] = math.hypot(x1 - x0, y1 - y0)
            self.devs[k] = measured[k] if measured[k] >= 0.0 else self.lengths[k]
            self.boxes[k] = (x0 if x0 < x1 else x1, y0 if y0 < y1 else y1, x1 if x0 < x1 else x0, y1 if y0 < y1 else y0)
        self.tree = _BoxTree(self)

    def speed(self) -> float:
        """Typical speed: the polyline's length per unit of parameter (1 when undefined)."""
        length = sum(self.lengths.values())
        span = self.high - self.low
        return length / span if span > 0.0 and length > 0.0 else 1.0

    def magnitude(self) -> float:
        values = [abs(c) for p in self.points if finite(p) for c in p]
        return max(values) if values else 1.0


def _adaptive_samples(
    curve: Curve, low: float, high: float, count: int, work: List[int], limit: float = _SAMPLE_SHARE * WORK_BUDGET
) -> Tuple[List[float], List[Point2], List[float], bool]:
    """``count`` uniform steps, each halved (depth first, so the samples stay in order) while its
    midpoint leaves the chord, up to _REFINE_PASSES times, _MAX_SAMPLES samples in all and the
    ``limit`` of the work (the sampling share). Also returns each interval's measured deviation of its midpoint
    from the chord (-1 where it was not measured) and whether refinement ran into those limits
    of work."""
    ts = [low]
    points = [curve.point(low)]
    devs: List[float] = []
    extra_left = _MAX_SAMPLES - count
    cut_short = False
    for i in range(1, count + 1):
        right_t = high if i == count else low + (high - low) * i / count
        # Pending right ends (parameter, point, depth of the interval ending there)
        stack = [(right_t, curve.point(right_t), 0)]
        left_t, left_p = ts[-1], points[-1]
        while stack:
            end_t, end_p, depth = stack[-1]
            middle = 0.5 * (left_t + end_t)
            dev = -1.0
            # (the checks are inlined: this loop runs once per sample)
            isfinite = math.isfinite
            if (
                depth < _REFINE_PASSES
                and middle != left_t
                and middle != end_t
                and isfinite(left_p[0])
                and isfinite(left_p[1])
                and isfinite(end_p[0])
                and isfinite(end_p[1])
            ):
                if extra_left <= 0 or work[0] > limit:
                    cut_short = True
                else:
                    mid_p = curve.point(middle)
                    off_x = mid_p[0] - 0.5 * (left_p[0] + end_p[0])
                    off_y = mid_p[1] - 0.5 * (left_p[1] + end_p[1])
                    chord_x, chord_y = end_p[0] - left_p[0], end_p[1] - left_p[1]
                    rounding = ROUNDING_UNITS * EPS * (abs(mid_p[0]) + abs(mid_p[1]) + 1.0)
                    allowed = _DEVIATION_RATIO * math.sqrt(chord_x * chord_x + chord_y * chord_y) + rounding
                    # (NaN compares false: a midpoint off the curve's domain is not a split)
                    if off_x * off_x + off_y * off_y > allowed * allowed:
                        extra_left -= 1
                        stack[-1] = (end_t, end_p, depth + 1)
                        stack.append((middle, mid_p, depth + 1))
                        continue
                    if off_x * off_x + off_y * off_y <= allowed * allowed:
                        dev = math.sqrt(off_x * off_x + off_y * off_y)
            stack.pop()
            ts.append(end_t)
            points.append(end_p)
            devs.append(dev)
            left_t, left_p = end_t, end_p
    return ts, points, devs, cut_short


class _BoxTree:
    """A binary tree of bounding boxes over runs of a polyline's segments (built bottom up:
    leaves of _LEAF_SIZE consecutive segments, then neighbouring nodes paired, so a node's
    children are in the polyline's order)."""

    def __init__(self, line: Polyline) -> None:
        self.boxes: List[Tuple[float, float, float, float]] = []
        self.reach: List[float] = []
        self.children: List[Optional[Tuple[int, int]]] = []
        self.spans: List[Tuple[int, int]] = []
        segments, points, lengths = line.segments, line.points, line.lengths
        level: List[int] = []
        for lo in range(0, len(segments), _LEAF_SIZE):
            hi = min(lo + _LEAF_SIZE, len(segments))
            first = points[segments[lo]]
            low_x = high_x = first[0]
            low_y = high_y = first[1]
            longest = 0.0
            for k in segments[lo:hi]:
                for x, y in (points[k], points[k + 1]):
                    if x < low_x:
                        low_x = x
                    elif x > high_x:
                        high_x = x
                    if y < low_y:
                        low_y = y
                    elif y > high_y:
                        high_y = y
                if lengths[k] > longest:
                    longest = lengths[k]
            level.append(self._node((low_x, low_y, high_x, high_y), NEAR_FACTOR * longest, None, (lo, hi)))
        while len(level) > 1:
            paired: List[int] = []
            for index in range(0, len(level) - 1, 2):
                left, right = level[index], level[index + 1]
                a, b = self.boxes[left], self.boxes[right]
                box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                reach = max(self.reach[left], self.reach[right])
                paired.append(self._node(box, reach, (left, right), (self.spans[left][0], self.spans[right][1])))
            if len(level) % 2:
                paired.append(level[-1])
            level = paired
        self.root = level[0] if level else -1

    def _node(
        self,
        box: Tuple[float, float, float, float],
        reach: float,
        children: Optional[Tuple[int, int]],
        span: Tuple[int, int],
    ) -> int:
        self.boxes.append(box)
        self.reach.append(reach)
        self.children.append(children)
        self.spans.append(span)
        return len(self.boxes) - 1


class Pair:
    """Two polyline segments that cross (gap 0) or come near; u, v locate their closest points."""

    def __init__(self, i: int, j: int, gap: float, u: float, v: float, crossing: bool) -> None:
        self.i = i
        self.j = j
        self.gap = gap
        self.u = u
        self.v = v
        self.crossing = crossing


def segment_pair(p0: Point2, p1: Point2, q0: Point2, q1: Point2) -> Tuple[float, float, float, bool]:
    """(gap, u, v, crossing) of segments p0-p1 and q0-q1, u and v their closest points' parameters."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ex, ey = q1[0] - q0[0], q1[1] - q0[1]
    wx, wy = q0[0] - p0[0], q0[1] - p0[1]
    cross = dx * ey - dy * ex
    if abs(cross) > 1e-12 * math.hypot(dx, dy) * math.hypot(ex, ey):
        u = (wx * ey - wy * ex) / cross
        v = (wx * dy - wy * dx) / cross
        if -_SEGMENT_SLACK <= u <= 1.0 + _SEGMENT_SLACK and -_SEGMENT_SLACK <= v <= 1.0 + _SEGMENT_SLACK:
            return (0.0, min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0), True)
    best = (math.inf, 0.0, 0.0)
    for u_end, point in ((0.0, p0), (1.0, p1)):
        v_at, gap = _foot(point, q0, ex, ey)
        if gap < best[0]:
            best = (gap, u_end, v_at)
    for v_end, point in ((0.0, q0), (1.0, q1)):
        u_at, gap = _foot(point, p0, dx, dy)
        if gap < best[0]:
            best = (gap, u_at, v_end)
    return (best[0], best[1], best[2], False)


def _foot(point: Point2, start: Point2, dx: float, dy: float) -> Tuple[float, float]:
    """Parameter (clamped to [0, 1]) of the closest point of a segment to ``point``, and the distance."""
    length2 = dx * dx + dy * dy
    u = 0.0
    if length2 > 0.0:
        u = min(max(((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2, 0.0), 1.0)
    return u, math.hypot(start[0] + u * dx - point[0], start[1] + u * dy - point[1])


def close_pairs(a: Polyline, b: Polyline, work: List[int]) -> Tuple[List[Pair], bool]:
    """Segment pairs that cross or come within reach, from both box trees walked together
    (the first curve's segments in order), and whether the walk finished within its budget."""
    pairs: List[Pair] = []
    ta, tb = a.tree, b.tree
    if ta.root < 0 or tb.root < 0:
        return pairs, True
    # The hottest loop of the search: plain comparisons, no tuples or builtins per visit
    limit = _PAIR_SHARE * WORK_BUDGET
    boxes_a, boxes_b, reach_a, reach_b = ta.boxes, tb.boxes, ta.reach, tb.reach
    children_a, children_b, spans_a, spans_b = ta.children, tb.children, ta.spans, tb.spans
    stack_a, stack_b = [ta.root], [tb.root]
    while stack_a:
        if work[0] > limit:
            return pairs, False
        na, nb = stack_a.pop(), stack_b.pop()
        work[0] += 1
        box_a, box_b = boxes_a[na], boxes_b[nb]
        reach = reach_a[na]
        if reach_b[nb] > reach:
            reach = reach_b[nb]
        gap_x = box_a[0] - box_b[2]
        if box_b[0] - box_a[2] > gap_x:
            gap_x = box_b[0] - box_a[2]
        gap_y = box_a[1] - box_b[3]
        if box_b[1] - box_a[3] > gap_y:
            gap_y = box_b[1] - box_a[3]
        if gap_x > reach or gap_y > reach:
            continue
        if gap_x > 0.0 and gap_y > 0.0 and gap_x * gap_x + gap_y * gap_y > reach * reach:
            continue
        ca, cb = children_a[na], children_b[nb]
        if ca is None and cb is None:
            _leaf_pairs(a, b, spans_a[na], spans_b[nb], pairs, work)
        elif cb is None or (ca is not None and spans_a[na][1] - spans_a[na][0] >= spans_b[nb][1] - spans_b[nb][0]):
            assert ca is not None
            stack_a.extend((ca[1], ca[0]))
            stack_b.extend((nb, nb))
        else:
            stack_a.extend((na, na))
            stack_b.extend((cb[1], cb[0]))
    return pairs, True


def _leaf_pairs(
    a: Polyline,
    b: Polyline,
    span_a: Tuple[int, int],
    span_b: Tuple[int, int],
    pairs: List[Pair],
    work: List[int],
) -> None:
    work[0] += (span_a[1] - span_a[0]) * (span_b[1] - span_b[0])
    boxes_a, boxes_b, lengths_a, lengths_b = a.boxes, b.boxes, a.lengths, b.lengths
    segments_b = b.segments[span_b[0] : span_b[1]]
    for i in a.segments[span_a[0] : span_a[1]]:
        box_a, length_a = boxes_a[i], lengths_a[i]
        for j in segments_b:
            box_b, length_b = boxes_b[j], lengths_b[j]
            reach = NEAR_FACTOR * (length_a if length_a > length_b else length_b)
            if (
                box_b[0] - box_a[2] > reach
                or box_a[0] - box_b[2] > reach
                or box_b[1] - box_a[3] > reach
                or box_a[1] - box_b[3] > reach
            ):
                continue
            gap, u, v, crossing = segment_pair(a.points[i], a.points[i + 1], b.points[j], b.points[j + 1])
            if crossing or gap <= reach:
                pairs.append(Pair(i, j, gap, u, v, crossing))
                work[0] += _CROSSING_PAIR_WORK if crossing else _NEAR_PAIR_WORK


def distance_between(p: Point2, q: Point2) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])
