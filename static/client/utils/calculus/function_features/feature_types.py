"""The features find_function_features reports, and the roots, extrema and pieces behind them."""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple, TypedDict

# Neighbouring steps that differ by less than this fraction (rounding of x) are equal
UNIFORM_STEP_TOLERANCE = 1e-6

FEATURE_ROOTS = "roots"
FEATURE_EXTREMA = "extrema"
FEATURE_INFLECTIONS = "inflections"
SUPPORTED_FEATURES = (FEATURE_ROOTS, FEATURE_EXTREMA, FEATURE_INFLECTIONS)
# Found when no features are named; inflection points are only found on request
DEFAULT_FEATURES = (FEATURE_ROOTS, FEATURE_EXTREMA)

KIND_ROOT = "root"
KIND_LOCAL_MIN = "local_min"
KIND_LOCAL_MAX = "local_max"
KIND_INTERSECTION = "intersection"
KIND_INFLECTION = "inflection"
# Slope sign changes separated by more flat steps than this are plateaus, not extrema
MAX_FLAT_STEPS = 3


class _FunctionFeatureBase(TypedDict):
    x: float
    y: float
    kind: str


class FunctionFeature(_FunctionFeatureBase, total=False):
    """One feature of a function.

    ``touching`` marks a root where f touches zero without crossing it (an extremum on
    the x-axis). ``zero_interval`` is set when f (or f - g) is zero on a whole interval
    [a, b] of samples; ``x`` is then its left end. ``point_name`` is added by callers
    that place a point at the feature.
    """

    touching: bool
    zero_interval: List[float]
    point_name: str


class FeatureReport(TypedDict):
    """Features sorted by x, whether the list was cut at max_results, and the work done."""

    features: List[FunctionFeature]
    total_found: int
    truncated: bool
    samples: int


class RawRoot(NamedTuple):
    """An unrounded root from ``scan_roots``.

    ``end`` is set when f is zero on the whole interval [x, end] of samples; ``touching``
    when f touches zero there without crossing it.
    """

    x: float
    end: Optional[float]
    touching: bool


class Root:
    """A raw root found in one segment; ``end`` is set for a run of zero samples."""

    def __init__(self, x: float, end: Optional[float] = None, touching: bool = False) -> None:
        self.x = x
        self.end = end
        self.touching = touching


class Extremum:
    """A raw local extremum: its sample bracket, bump depth, the radius within which x is
    uncertain and the largest |y| that still counts as on the x-axis."""

    def __init__(
        self,
        x: float,
        y: float,
        kind: str,
        bracket: Tuple[float, float],
        depth: float,
        radius: float,
        zero_tolerance: float,
    ) -> None:
        self.x = x
        self.y = y
        self.kind = kind
        self.bracket = bracket
        self.depth = depth
        self.radius = radius
        self.zero_tolerance = zero_tolerance

    def is_on_axis(self) -> bool:
        return abs(self.y) <= self.zero_tolerance


class Piece:
    """A continuous piece [a, b] of the interval: its samples and the step of its uniform grid.

    The samples are the uniform grid plus finer ones where it did not resolve the curve.
    """

    def __init__(
        self, a: float, b: float, xs: List[float], ys: List[float], step: float, cut_after: Optional[float] = None
    ) -> None:
        self.a = a
        self.b = b
        self.xs = xs
        self.ys = ys
        self.step = step
        # The discontinuity that ends this piece (None at the end of the interval)
        self.cut_after = cut_after

    def flat_limit(self) -> float:
        """Sign changes further apart than this are separated by a plateau (MAX_FLAT_STEPS grid steps)."""
        return (MAX_FLAT_STEPS + 1) * self.step * (1.0 + UNIFORM_STEP_TOLERANCE)
