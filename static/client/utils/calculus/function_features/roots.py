"""Roots of the sampled pieces: sign changes, touching zeros, endpoints and domain edges."""

from __future__ import annotations

import bisect
import math
from typing import Callable, List, Optional

from utils.calculus.function_features.brent import brent_root
from utils.calculus.function_features.feature_types import Extremum, Piece, Root
from utils.calculus.function_features.numeric_noise import EPS, ZERO_EXTREMUM_RATIO, changes_sign, is_near

# A refined root must have |f| below this fraction of the bracket's end values (loose
# enough for a vertical tangent: cbrt(x) is 8e-6 at Brent's x resolution of 6e-16)...
_ROOT_RESIDUAL_RATIO = 1e-3
# ...plus the change of f to the next float, when that is below this fraction of those values
_FLOAT_STEP_SHARE = 0.1
# ...and |f| must shrink towards it: at _ROOT_PROBE_OFFSET of the interval width (at least
# _ROOT_PROBE_ULPS units in the last place of x) from the point it must be at most
# _ROOT_SHRINK_RATIO of |f| ten times further out. Near a pole |f| grows instead, and
# across a jump it stays level; a steep root (cbrt(x), tanh(1e5 x)) still shrinks.
_ROOT_PROBE_OFFSET = 1e-7
_ROOT_PROBE_ULPS = 64.0
_ROOT_PROBE_FACTOR = 10.0
_ROOT_SHRINK_RATIO = 0.95
# The probes stay inside the root's bracket: the offset is at most this fraction of the
# distance to its nearer end, so another root just past it ((x - 1e-4)(x + 1e-4) on a wide
# interval) is not mistaken for |f| growing away from this one
_ROOT_PROBE_BRACKET_SHARE = 0.05
# A domain edge (f defined on one side, undefined on the other, as sqrt(x - 0.3) at 0.3)
# is a root when |f| there, located to the float, is below this fraction of |f| at the
# sample inside and shrinks towards the edge
_DOMAIN_EDGE_ZERO_RATIO = 1e-3
# Bisections that locate a domain edge (enough to reach adjacent floats from any sample step)
_DOMAIN_EDGE_MAX_BISECTIONS = 1100
# An interval endpoint whose |f| is below this fraction of the largest |f| sampled is a root
# that rounding moved off zero (sin(2*pi) is -2.4e-16)...
_ENDPOINT_ZERO_RATIO = 1e-12
# ...provided f rises away from it like a root: the next sample inwards is at least this many
# times larger (exp(x) at x = -40 is tiny but not a root: its neighbour is about as small)
_ENDPOINT_RISE_FACTOR = 1e6


def cut_roots(evaluate: Callable[[float], float], pieces: List[Piece]) -> List[Root]:
    """Discontinuities where f itself is zero: {x for x <= 0; x + 1 for x > 0} has a root at 0.

    The pieces stop short of each discontinuity, so no sample sees f there; it counts as
    a root when f is zero or, like an interval end, within rounding of zero next to the
    largest |f| sampled on either side.
    """
    roots: List[Root] = []
    for i, piece in enumerate(pieces):
        cut = piece.cut_after
        if cut is None:
            continue
        value = evaluate(cut)
        if not math.isfinite(value):
            continue
        neighbours = [piece] + ([pieces[i + 1]] if i + 1 < len(pieces) else [])
        scale = max((abs(y) for p in neighbours for y in p.ys if math.isfinite(y)), default=0.0)
        if value == 0.0 or abs(value) <= _ENDPOINT_ZERO_RATIO * scale:
            roots.append(Root(cut))
    return roots


def domain_edge_roots(evaluate: Callable[[float], float], xs: List[float], ys: List[float]) -> List[Root]:
    """Roots where f's domain ends between two samples and f shrinks to zero there.

    sqrt(1 - x^2) ends at x = 1 with f(1) = 0, but unless a sample lands on 1 exactly, the
    samples either side are a positive value and an undefined one, with no sign change
    between them. The edge is located by bisection (to adjacent floats) and counts as a
    root when |f| there is a small fraction of |f| at the inner sample and still shrinking
    towards the edge. An isolated undefined point (a hole) is no domain edge.
    """
    roots: List[Root] = []
    for i in range(len(xs) - 1):
        defined_a, defined_b = math.isfinite(ys[i]), math.isfinite(ys[i + 1])
        if defined_a == defined_b:
            continue
        if defined_a:
            edge = _domain_edge_root(evaluate, xs[i], ys[i], xs[i + 1])
        else:
            edge = _domain_edge_root(evaluate, xs[i + 1], ys[i + 1], xs[i])
        if edge is not None:
            roots.append(Root(edge))
    return roots


def _domain_edge_root(
    evaluate: Callable[[float], float], inside: float, inside_value: float, outside: float
) -> Optional[float]:
    """The domain edge between inside (f defined) and outside (undefined) if f is zero there, else None."""
    if inside_value == 0.0:
        return None  # already a root at the sample itself
    defined, value, undefined = inside, inside_value, outside
    for _ in range(_DOMAIN_EDGE_MAX_BISECTIONS):
        middle = 0.5 * (defined + undefined)
        if middle == defined or middle == undefined:
            break
        middle_value = evaluate(middle)
        if math.isfinite(middle_value):
            defined, value = middle, middle_value
        else:
            undefined = middle
    beyond = undefined + (undefined - defined)
    if math.isfinite(evaluate(beyond)):
        return None  # f is undefined at a single point only: a hole, not the end of its domain
    if value != 0.0 and abs(value) > _DOMAIN_EDGE_ZERO_RATIO * abs(inside_value):
        return None
    between = defined + (inside - defined) * _DOMAIN_EDGE_ZERO_RATIO
    between_value = evaluate(between)
    if value != 0.0 and not (math.isfinite(between_value) and abs(value) <= abs(between_value)):
        return None  # |f| does not shrink towards the edge
    return defined


def find_segment_roots(evaluate: Callable[[float], float], xs: List[float], ys: List[float], span: float) -> List[Root]:
    roots = _zero_sample_roots(xs, ys)
    for i in range(len(xs) - 1):
        ya, yb = ys[i], ys[i + 1]
        if not (math.isfinite(ya) and math.isfinite(yb)) or ya == 0.0 or yb == 0.0:
            continue
        if (ya < 0.0) == (yb < 0.0):
            continue
        root = _refine_root(evaluate, xs[i], xs[i + 1], ya, yb, span)
        if root is not None:
            roots.append(Root(root))
    roots.sort(key=lambda root: root.x)
    return roots


def roots_beside_extrema(
    evaluate: Callable[[float], float],
    xs: List[float],
    ys: List[float],
    extrema: List[Extremum],
    span: float,
) -> List[Root]:
    """The two roots either side of an extremum that dips across the axis between two samples.

    Samples on the same side of the axis hide two close roots ((x - 0.5)(x - 0.5001), x^2 - 1e-10)
    when the extremum between them lies on the other side; it splits their step into two
    sign-change brackets. An extremum on the axis within rounding is a touching root instead.
    """
    roots: List[Root] = []
    for extremum in extrema:
        x_m, y_m = extremum.x, extremum.y
        if not math.isfinite(y_m) or extremum.is_on_axis():
            continue
        k = bisect.bisect_right(xs, x_m) - 1
        if k < 0 or k >= len(xs) - 1 or xs[k] == x_m:
            continue
        for a, b, fa, fb in ((xs[k], x_m, ys[k], y_m), (x_m, xs[k + 1], y_m, ys[k + 1])):
            if not changes_sign(fa, fb):
                continue
            root = _refine_root(evaluate, a, b, fa, fb, span)
            if root is not None:
                roots.append(Root(root))
    return roots


def endpoint_roots(xs: List[float], ys: List[float], at_left: bool, at_right: bool) -> List[Root]:
    """Roots at the ends of the search interval that rounding moved slightly off zero.

    No sign change brackets them (cos(x) on [0, pi/2] ends at 6e-17), so an end sample
    counts as a root when |f| there is at rounding level next to the largest |f| sampled
    and f rises away from it. Exact zeros are already found by ``_zero_sample_roots``;
    near-duplicates are merged later.
    """
    finite = [abs(y) for y in ys if math.isfinite(y)]
    scale = max(finite) if finite else 0.0
    if scale == 0.0 or len(ys) < 2:
        return []
    roots: List[Root] = []
    for wanted, index, inner in ((at_left, 0, 1), (at_right, len(ys) - 1, len(ys) - 2)):
        y, neighbour = ys[index], ys[inner]
        if not wanted or not (math.isfinite(y) and math.isfinite(neighbour)) or y == 0.0:
            continue
        if abs(y) <= _ENDPOINT_ZERO_RATIO * scale and abs(y) * _ENDPOINT_RISE_FACTOR <= abs(neighbour):
            roots.append(Root(xs[index]))
    return roots


def _zero_sample_roots(xs: List[float], ys: List[float]) -> List[Root]:
    """Samples where f is exactly zero; a run of them is one root spanning an interval."""
    roots: List[Root] = []
    i = 0
    while i < len(ys):
        if ys[i] != 0.0:
            i += 1
            continue
        j = i
        while j + 1 < len(ys) and ys[j + 1] == 0.0:
            j += 1
        roots.append(Root(xs[i], end=xs[j] if j > i else None))
        i = j + 1
    return roots


def _refine_root(
    evaluate: Callable[[float], float], a: float, b: float, fa: float, fb: float, span: float
) -> Optional[float]:
    """Refine a sign-change bracket with Brent's method; None for a pole or a jump."""
    x, fx = brent_root(evaluate, a, b, fa, fb, xtol=EPS * span)
    if not math.isfinite(fx):
        return None
    scale = max(abs(fa), abs(fb))
    if abs(fx) > _ROOT_RESIDUAL_RATIO * scale + _float_step_change(evaluate, x, fx, scale):
        return None
    if not _shrinks_towards(evaluate, x, _root_probe_offset(x, a, b, span)):
        return None
    return x


def _root_probe_offset(x: float, a: float, b: float, span: float) -> float:
    """How far from a refined root x in [a, b] _shrinks_towards probes.

    A fixed share of the interval width, but small enough that the probes (up to
    _ROOT_PROBE_FACTOR times further out) stay well inside the bracket; never below a few
    units in the last place of x, where rounding would decide.
    """
    inside = _ROOT_PROBE_BRACKET_SHARE * min(abs(x - a), abs(b - x))
    return max(min(_ROOT_PROBE_OFFSET * span, inside), _ROOT_PROBE_ULPS * EPS * abs(x))


def _float_step_change(evaluate: Callable[[float], float], x: float, fx: float, scale: float) -> float:
    """How much f changes from x to the next float either side, if small next to ``scale``.

    Far from 0 the floats are coarse (1.2e-4 apart at 1e12), so no x makes f smaller than
    that change; beside a pole the change is huge, and counts as nothing.
    """
    offset = 0.75 * EPS * abs(x)
    change = 0.0
    for value in (evaluate(x - offset), evaluate(x + offset)):
        if math.isfinite(value):
            change = max(change, abs(value - fx))
    return change if change <= _FLOAT_STEP_SHARE * scale else 0.0


def _shrinks_towards(evaluate: Callable[[float], float], x: float, offset: float) -> bool:
    """True if |f| gets smaller approaching x from both sides (a root), not larger (a pole) or level (a jump)."""
    for side in (-1.0, 1.0):
        near = evaluate(x + side * offset)
        far = evaluate(x + side * offset * _ROOT_PROBE_FACTOR)
        if not (math.isfinite(near) and math.isfinite(far)):
            return False
        if abs(near) > _ROOT_SHRINK_RATIO * abs(far):
            return False
    return True


def close_crossing_pairs(
    evaluate: Callable[[float], float], roots: List[Root], extrema: List[Extremum], span: float
) -> List[Root]:
    """The two roots of each extremum that dips across zero between two samples of one sign.

    No sign change between samples brackets such a pair; the refined extremum does, with
    each end of its sample bracket. An extremum within rounding of zero is a touching
    root instead (``with_touching_roots``).
    """
    pairs: List[Root] = []
    for extremum in extrema:
        if abs(extremum.y) <= ZERO_EXTREMUM_RATIO * extremum.depth:
            continue
        low, high = extremum.bracket
        f_low, f_high = evaluate(low), evaluate(high)
        if not (changes_sign(f_low, extremum.y) and changes_sign(extremum.y, f_high)):
            continue
        if any(low <= root.x <= high for root in roots):
            continue
        for a, b, fa, fb in ((low, extremum.x, f_low, extremum.y), (extremum.x, high, extremum.y, f_high)):
            root = _refine_root(evaluate, a, b, fa, fb, span)
            if root is not None:
                pairs.append(Root(root))
    return pairs


def with_touching_roots(roots: List[Root], extrema: List[Extremum], span: float) -> List[Root]:
    """Add (or mark) the roots where an extremum sits on the x-axis, then merge near-equal roots."""
    result = list(roots)
    for extremum in extrema:
        if not extremum.is_on_axis():
            continue
        nearby = [root for root in result if is_near(root.x, extremum.x, span, extremum.radius)]
        if nearby:
            for root in nearby:
                root.touching = True
            continue
        low, high = extremum.bracket
        if any(low <= root.x <= high for root in result):
            # f crosses zero inside the bracket: two close simple roots, not a touching one
            continue
        result.append(Root(extremum.x, touching=True))
    return _merged_roots(result, span)


def _merged_roots(roots: List[Root], span: float) -> List[Root]:
    merged: List[Root] = []
    for root in sorted(roots, key=lambda item: item.x):
        if merged and merged[-1].end is None and root.end is None and is_near(merged[-1].x, root.x, span):
            merged[-1].touching = merged[-1].touching or root.touching
            continue
        merged.append(root)
    return merged
