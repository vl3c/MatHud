"""Numeric roots, local extrema and intersections of plotted functions y = f(x).

This module has no browser/Brython dependencies so it can be validated by the
server-side pytest suites as well as the Brython test runner.

Method:
    The interval is split at the known breakpoints (vertical asymptotes and point
    discontinuities) and each piece is sampled on a uniform grid. Where the grid does not
    resolve the curve (the fourth difference of the samples is comparable to their
    second differences: close or steep features), finer samples are added, at most
    three levels of eight times finer steps, within a budget of one extra evaluation
    per sample.

    - Roots: sign changes between consecutive finite samples are refined with
      Brent's method. A bracket whose refined point is not a true zero (|f| does not
      shrink there, or f blows up right beside it) is a pole or a jump and is dropped,
      so 1/x and tan(x) report no false roots. Samples that are exactly zero are roots
      as they stand; a run of them means f vanishes on a whole interval. An extremum
      that dips across the axis between two samples on the same side splits their step
      into two sign-change brackets ((x - 0.5)(x - 0.5001), x^2 - 1e-10).
    - Extrema: sign changes of the slope between samples are refined with Brent's
      bounded minimizer. A refined value that runs far past the samples, or one beside a
      pole (f is clearly better nearby, or changes as much over one float as over a
      wider offset), is dropped.
    - A local extremum whose value is zero (x^2 at 0) is also reported as a touching
      root, which no sign change can find.
    - Inflection points (only when asked for): sign changes of the second difference
      between samples, above rounding noise, are refined with Brent's method on a
      numeric second derivative, then confirmed: the second derivative must have
      opposite signs on both sides and f must be continuous there, so poles and jumps
      are not inflections. The numeric derivatives use the steps actually taken, so
      rounding x -/+ step costs no accuracy at a large |x| (an inflection at 1e8 is found).
    - Intersections of f and g are the roots of f - g on the shared interval.
    - ``scan_roots`` returns the raw roots for callers that map them to points
      (utils/geometry/object_intersections.py), splitting an extremum that dips across zero
      between two samples into its two roots.

Results closer than the sampling can resolve are merged, values are rounded to the
accuracy the methods reach, and at most ``max_results`` features are returned (the
report's ``truncated`` flag says when more were found).
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from utils.calculus.function_features.extrema import find_segment_extrema
from utils.calculus.function_features.feature_report import (
    build_report,
    extremum_feature,
    inflection_feature,
    root_feature,
)
from utils.calculus.function_features.feature_types import (
    DEFAULT_FEATURES,
    FEATURE_EXTREMA,
    FEATURE_INFLECTIONS,
    FEATURE_ROOTS,
    KIND_INTERSECTION,
    KIND_ROOT,
    SUPPORTED_FEATURES,
    Extremum,
    FeatureReport,
    FunctionFeature,
    Piece,
    RawRoot,
    Root,
)
from utils.calculus.function_features.inflections import scan_inflections
from utils.calculus.function_features.roots import (
    close_crossing_pairs,
    cut_roots,
    domain_edge_roots,
    endpoint_roots,
    find_segment_roots,
    roots_beside_extrema,
    with_touching_roots,
)
from utils.calculus.function_features.sampling import checked_interval, safe_evaluator, sample_count, sampled_segments

DEFAULT_MAX_RESULTS = 50


def find_function_features(
    f: Callable[[float], float],
    left: float,
    right: float,
    features: Sequence[str] = DEFAULT_FEATURES,
    breakpoints: Iterable[float] = (),
    samples: Optional[int] = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> FeatureReport:
    """Find the roots, local extrema and/or inflection points of f on [left, right].

    Args:
        f: The function; exceptions, NaN, infinities and complex values count as undefined.
        left, right: The interval (left < right, both finite).
        features: Any of "roots", "extrema" and "inflections".
        breakpoints: x values where f is not continuous (vertical asymptotes, holes, jumps).
        samples: Total sample count; defaults to ``sample_count`` of the interval width.
        max_results: Maximum number of features returned.
    """
    left, right = checked_interval(left, right)
    wanted = _checked_features(features)
    evaluate = safe_evaluator(f)
    total_samples = samples if samples is not None else sample_count(right - left)
    pieces = sampled_segments(evaluate, left, right, breakpoints, total_samples)
    span = right - left
    found: List[FunctionFeature] = []
    if FEATURE_ROOTS in wanted or FEATURE_EXTREMA in wanted:
        # Extrema are always scanned: a touching root is found as an extremum on the x-axis
        roots, extrema = _scan(evaluate, left, right, pieces)
        if FEATURE_ROOTS in wanted:
            roots = with_touching_roots(roots, extrema, span)
            found.extend(root_feature(root, KIND_ROOT, 0.0, span) for root in roots)
        if FEATURE_EXTREMA in wanted:
            found.extend(extremum_feature(extremum, span) for extremum in extrema)
    if FEATURE_INFLECTIONS in wanted:
        inflections = scan_inflections(evaluate, span, pieces)
        found.extend(inflection_feature(evaluate, x, radius, span) for x, radius in inflections)
    return build_report(found, max_results, total_samples)


def find_intersections(
    f: Callable[[float], float],
    g: Callable[[float], float],
    left: float,
    right: float,
    breakpoints: Iterable[float] = (),
    samples: Optional[int] = None,
    max_results: int = DEFAULT_MAX_RESULTS,
) -> FeatureReport:
    """Find where f and g meet on [left, right]: the roots of f - g, each with y = f(x).

    A tangency (f - g touches zero, e.g. x^2 and 0) is found like a touching root.
    ``breakpoints`` should hold the breakpoints of both functions.
    """
    left, right = checked_interval(left, right)
    evaluate_f = safe_evaluator(f)
    evaluate_g = safe_evaluator(g)

    def difference(x: float) -> float:
        return evaluate_f(x) - evaluate_g(x)

    total_samples = samples if samples is not None else sample_count(right - left)
    span = right - left
    pieces = sampled_segments(difference, left, right, breakpoints, total_samples)
    roots, extrema = _scan(difference, left, right, pieces)
    roots = with_touching_roots(roots, extrema, span)
    found = [root_feature(root, KIND_INTERSECTION, evaluate_f(root.x), span) for root in roots]
    return build_report(found, max_results, total_samples)


def scan_roots(
    f: Callable[[float], float],
    left: float,
    right: float,
    breakpoints: Iterable[float] = (),
    samples: Optional[int] = None,
) -> List[RawRoot]:
    """Unrounded, uncapped roots of f on [left, right], for callers that map them to points.

    Finds what ``find_function_features`` finds as roots (sign changes, exact zeros and runs
    of them, touching roots) and, in addition, two crossings closer together than the sample
    spacing: a local extremum whose refined value has the other sign than the samples beside
    it is split into its two roots.
    """
    left, right = checked_interval(left, right)
    evaluate = safe_evaluator(f)
    total_samples = samples if samples is not None else sample_count(right - left)
    span = right - left
    pieces = sampled_segments(evaluate, left, right, breakpoints, total_samples)
    roots, extrema = _scan(evaluate, left, right, pieces)
    roots.extend(close_crossing_pairs(evaluate, roots, extrema, span))
    return [RawRoot(root.x, root.end, root.touching) for root in with_touching_roots(roots, extrema, span)]


def _checked_features(features: Sequence[str]) -> Tuple[str, ...]:
    wanted = tuple(dict.fromkeys(str(feature).strip().lower() for feature in features))
    if not wanted:
        raise ValueError("Ask for at least one feature: 'roots', 'extrema' or 'inflections'.")
    unknown = [feature for feature in wanted if feature not in SUPPORTED_FEATURES]
    if unknown:
        raise ValueError(f"Unknown feature(s) {unknown}; use 'roots', 'extrema' and/or 'inflections'.")
    return wanted


def _scan(
    evaluate: Callable[[float], float],
    left: float,
    right: float,
    pieces: List[Piece],
) -> Tuple[List[Root], List[Extremum]]:
    """Collect the roots and extrema of every sampled continuous piece of [left, right]."""
    span = right - left
    roots: List[Root] = []
    extrema: List[Extremum] = []
    for piece in pieces:
        xs, ys = piece.xs, piece.ys
        segment_extrema = find_segment_extrema(evaluate, xs, ys, span, piece.flat_limit())
        roots.extend(find_segment_roots(evaluate, xs, ys, span))
        roots.extend(roots_beside_extrema(evaluate, xs, ys, segment_extrema, span))
        roots.extend(endpoint_roots(xs, ys, piece.a == left, piece.b == right))
        roots.extend(domain_edge_roots(evaluate, xs, ys))
        extrema.extend(segment_extrema)
    roots.extend(cut_roots(evaluate, pieces))
    return roots, extrema
