"""The sign of lhs - rhs along the real line, for one sign of an equation or inequality.

A step of a derivation (check_steps) holds or not at a number according to the sign of
lhs - rhs there: SignReading gives that sign at a point and between points. Between two
neighbouring breakpoints it does not change. The breakpoints are found:

- for a relation without the variable (6/2 = 3), nowhere: it is true or false;
- for x = c, x > c and the like, at c;
- for a ratio of polynomials, at the real roots of its numerator and denominator;
- for anything else, by the numeric sign chart (real_sets.chart), lhs <= rhs and lhs >= rhs
  apart for an equation, so that every sign change is bisected.

The sides are evaluated with math.js (through InequalitySolver and SymbolicChecks, imported
when first used, so pytest covers the module with stand-ins).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

from utils.cas.real_sets import (
    _NEAR,
    _UNKNOWN,
    Piece,
    SignChartFailure,
    Window,
    _code,
    _end_reading,
    _middle,
    _value,
    chart,
)
from utils.cas.real_sets import Relation as SignedDifference

# A sign: -1, 0 or 1, None where lhs - rhs is undefined, UNKNOWN where rounding or overflow hides it
Sign = Optional[int]
UNKNOWN = 3

# Two breakpoints this close (relative) are one: a touching root is found to about 1e-8
SAME_BREAKPOINT = 1e-7
# A value this small is 0 beside breakpoints of ordinary size
ZERO_BREAKPOINT = 1e-12
# Two constants this close (relative) are equal
SAME_CONSTANT = 1e-9
# How far beside a point a sign change shows that the point is a root (relative)
BESIDE = 1e-6
# Nearer 0 than this, powers of the variable underflow
UNDERFLOW = 1e-100
# Sign changes are looked for from FAR_START to FAR_END, two points to a power of ten; more than
# FAR_ROOTS on a side are those of a periodic function
FAR_START = 1e4
FAR_END = 1e28
FAR_ROOTS = 4


class Unreadable(ValueError):
    """A step whose solutions cannot be compared; the message says why."""


class Clock:
    """The time left for the sign charts of one derivation."""

    def __init__(self, seconds: float) -> None:
        self._end = time.time() + seconds

    def check(self) -> None:
        if time.time() > self._end:
            raise Unreadable("the time for this check ran out; check a shorter derivation")


def same_breakpoint(first: float, second: float) -> bool:
    if math.isinf(first) or math.isinf(second):
        return first == second
    return abs(first - second) <= SAME_BREAKPOINT * max(abs(first), abs(second))


class SignReading:
    """The sign of left - right as a function of variable.

    Attributes:
        breakpoints: where it can change, sorted.
        exact: True when the breakpoints are complete by algebra, not by sampling.
        constant: the value c of x = c, x > c, ..., else None.
        window: the interval the breakpoints were looked for in, None for the whole line.
        difference: left - right at a point (None where undefined).
    """

    def __init__(self, left: str, right: str, sign: str, variable: str, window: Optional[Window], clock: Clock) -> None:
        self.left = left
        self.right = right
        self.variable = variable
        self.breakpoints: List[float] = []
        self.exact = True
        self.constant: Optional[float] = None
        self.window: Optional[Window] = None
        self._zeros: List[float] = []
        self._undefined: List[float] = []
        self._everywhere: Optional[Tuple[Sign]] = None
        self._equal: List[Piece] = []
        self._signed = self._signed_difference()
        self.difference = self._signed.difference
        if self._read_constant() or self._read_solved() or self._read_rational():
            return
        self._read_chart(sign, window, clock)

    # ----- finding the breakpoints --------------------------------------------------------

    def _signed_difference(self) -> SignedDifference:
        """left - right with its magnitude, each value computed once: the chart reads the same
        points for <= and for >=."""
        from utils.cas.inequality_solver import InequalitySolver

        parts = [self.left, self.right]
        try:
            self._seeds: List[float] = list(InequalitySolver._seeds(parts, ["<="], self.variable))
            relation = InequalitySolver._relations(parts, ["<="], self.variable, self._seeds)[0]
        except ValueError as error:
            raise Unreadable(f"it cannot be read ({str(error).rstrip('.')})") from None
        values: Dict[float, Optional[float]] = {}
        sizes: Dict[float, Optional[float]] = {}

        def difference(point: float) -> Optional[float]:
            if point not in values:
                values[point] = relation.difference(point)
            return values[point]

        def magnitude(point: float, value: float) -> Optional[float]:
            if point not in sizes:
                sizes[point] = relation.magnitude(point, value) if relation.magnitude is not None else None
            return sizes[point]

        return SignedDifference(difference, "<=", magnitude)

    def _has_variable(self, text: str) -> bool:
        from utils.cas.inequality_solver import _names

        return self.variable in _names(text)

    def _constant_value(self, text: str) -> float:
        """The value of a side without the variable.

        Raises:
            Unreadable: when it is not a real number.
        """
        from utils.cas.symbolic_checks import SymbolicChecks

        value = SymbolicChecks.numeric_value(text)
        if value is None:
            hint = "; write cbrt(...) for the real cube root of a negative number" if "^(" in text else ""
            raise Unreadable(f"{text} is not a real number, and only real solutions are compared{hint}")
        return float(value)

    def _read_constant(self) -> bool:
        if self._has_variable(self.left) or self._has_variable(self.right):
            return False
        left, right = self._constant_value(self.left), self._constant_value(self.right)
        size = max(abs(left), abs(right))
        equal = abs(left - right) <= SAME_CONSTANT * size or (min(abs(left), abs(right)) == 0 and size < 1e-12)
        self._everywhere = (0 if equal else 1 if left > right else -1,)
        return True

    def _read_solved(self) -> bool:
        """x = c, x > c, c < x."""
        for alone, other in ((self.left, self.right), (self.right, self.left)):
            if alone.strip("() ") == self.variable and not self._has_variable(other):
                self.constant = self._constant_value(other)
                self.breakpoints = [self.constant]
                self._zeros = [self.constant]
                return True
        for side in (self.left, self.right):
            if not self._has_variable(side):
                self._constant_value(side)  # x^2 = sqrt(-4) is no real equation
        return False

    def _read_rational(self) -> bool:
        from utils.algebra.polynomial_roots import ratio_of_difference, real_roots

        ratio = ratio_of_difference(self.left, self.right, self.variable)
        if ratio is None:
            return False
        top, bottom = ratio
        # the seeds hold the roots of every denominator written in the step, cancelled or not
        undefined = [seed for seed in self._seeds if self.difference(seed) is None]
        self._undefined = sorted(set(real_roots(bottom) + undefined))
        self._zeros = real_roots(top)
        self.breakpoints = sorted(set(self._zeros + self._undefined))
        if len(top) == 1 and top[0] == 0:
            self._everywhere = (0,)
        return True

    def _read_chart(self, sign: str, window: Optional[Window], clock: Clock) -> None:
        self.exact = False
        self.window = window
        if window is None:
            self._seeds = self._seeds + self._far_roots()
        self._undefined = [seed for seed in self._seeds if self.difference(seed) is None]
        if sign not in ("=", "!="):
            ends = self._chart_ends(self._charted(sign, window, self._seeds, clock))
        else:
            below = self._charted("<=", window, self._seeds, clock)
            above = self._charted(">=", window, self._seeds, clock)
            self._equal = _common(below, above)
            ends = self._chart_ends(below) + self._chart_ends(above)
            if window is None and not self._equal and not any(self._reads_zero(end) for end in ends):
                ends += self._far_ends(clock)
        self.breakpoints = sorted(set(ends + self._undefined))

    def _charted(self, sign: str, window: Optional[Window], seeds: Sequence[float], clock: Clock) -> List[Piece]:
        clock.check()
        relation = SignedDifference(self._signed.difference, sign, self._signed.magnitude)
        try:
            return [_from_zero(piece) for piece in chart([relation], window, seeds)[0]]
        except SignChartFailure as error:
            if "cannot be evaluated" in str(error):
                return []  # undefined everywhere: ln(x-5) + ln(2-x)
            raise

    @staticmethod
    def _chart_ends(pieces: Sequence[Piece]) -> List[float]:
        return [end for piece in pieces for end in (piece.lower, piece.upper) if math.isfinite(end)]

    def _far_roots(self) -> List[float]:
        """Roots near and beyond the end of the usual grid, as of ln(x) = 20."""
        roots: List[float] = []
        points = [FAR_START]
        while points[-1] < FAR_END:
            points.append(points[-1] * 3.1)
        for side in (-1.0, 1.0):
            read = [(side * point, _value(self.difference, side * point)) for point in points]
            known = [(point, value) for point, value in read if value is not None and value == value and value != 0]
            changes = [
                (before[0], after[0]) for before, after in zip(known, known[1:]) if (before[1] > 0) != (after[1] > 0)
            ]
            if len(changes) <= FAR_ROOTS:
                roots += [self._bisected(first, second) for first, second in changes]
        return [root for root in roots if self._changes_sign_at(root)]

    def _far_ends(self, clock: Clock) -> List[float]:
        """Roots found on a grid out to FAR_END, for two that _far_roots steps over: |x - 1e8| = 5e4."""
        try:
            ends = self._chart_ends(self._charted("<=", None, self._seeds + [FAR_END], clock))
        except SignChartFailure:
            return []
        return [end for end in ends if self._changes_sign_at(end)]

    def _bisected(self, first: float, second: float) -> float:
        """Where lhs - rhs changes sign between two points at which it differs in sign."""
        above = (_value(self.difference, first) or 0.0) > 0
        for _ in range(60):
            middle = (first + second) / 2
            if ((_value(self.difference, middle) or 0.0) > 0) == above:
                first = middle
            else:
                second = middle
        return second

    # ----- the sign -----------------------------------------------------------------------

    def at(self, value: float, own: Sequence[float]) -> Sign:
        """The sign at a breakpoint of the derivation: value, own being this reading's own
        breakpoints there (its reading of a point it found itself is the safe one)."""
        if self._everywhere is not None and not own:
            return self._everywhere[0]
        if any(point in self._undefined for point in own):
            return None
        if any(point in self._zeros for point in own):
            return 0
        if self.constant is not None:
            return 1 if (value > self.constant) == (self._sign_of_variable() > 0) else -1
        if own:
            readings = [self._sign_beside_gap(point, self._sign_at(point)) for point in own]
            for wanted in (0, None):
                if wanted in readings:
                    return wanted
            return readings[0]
        sign = self._sign_at(value)
        if sign != 0 and not self.exact and not self._has_breakpoint_beside(value) and self._changes_sign_at(value):
            return 0
        return sign

    def _sign_beside_gap(self, point: float, sign: Sign) -> Sign:
        """sign, or the one that lhs - rhs tends to when point is the end of its domain but for
        rounding: sqrt(3x - 0.7) is 0 at 0.7/3, and undefined or 1e-8 at the float beside it."""
        if self.exact or point == 0 or sign == 0:
            return sign
        step = 1e-12 * abs(point)
        for side in (-1, 1):
            if _value(self.difference, point - side * step) is not None:
                continue
            far, near = (_value(self.difference, point + side * step * size) for size in (1.0, 1e-3))
            if far is None or near is None or not abs(far - near) < 1e-3 * (1 + abs(far)):  # ln(x) and 1/x go on
                return sign
            if abs(near) < 1e-6 and abs(near) < abs(far) / 10:
                return 0
            return 1 if near > 0 else -1
        return sign

    def _has_breakpoint_beside(self, value: float) -> bool:
        return any(abs(point - value) <= 2 * BESIDE * abs(value) for point in self.breakpoints)

    def _sign_of_variable(self) -> int:
        return 1 if self.left.strip("() ") == self.variable else -1

    def _sign_at(self, point: float) -> Sign:
        reading = _end_reading(self._signed, point)
        if reading is None:
            value = _value(self.difference, point)
            return UNKNOWN if value is not None and value != value else None
        value, tolerance = reading
        if abs(value) <= tolerance:
            return 0
        return 1 if value > 0 else -1

    def _reads_zero(self, point: float) -> bool:
        return self._sign_at(point) == 0

    def _changes_sign_at(self, point: float) -> bool:
        """Whether lhs - rhs crosses 0 within BESIDE of point (and has no pole there)."""
        step = BESIDE * abs(point)
        if step == 0:
            return False
        below, middle, above = (_value(self.difference, point + k * step) for k in (-1, 0, 1))
        if below is None or middle is None or above is None:
            return False
        if not (math.isfinite(below) and math.isfinite(above) and (below < 0 < above or above < 0 < below)):
            return False
        return bool(abs(middle) <= max(abs(below), abs(above)))

    def between(self, low: float, high: float) -> Set[Sign]:
        """The signs read at points strictly between two neighbouring breakpoints: one, as a
        rule; {UNKNOWN} when rounding or overflow hides it at all of them."""
        if self._everywhere is not None:
            return {self._everywhere[0]}
        if self.constant is not None:
            inside = _samples(low, high)[0]
            return {1 if (inside > self.constant) == (self._sign_of_variable() > 0) else -1}
        signs: Set[Sign] = set()
        near = 0
        samples = _samples(low, high)
        for point in samples:
            sign = _code(self._signed, point, _value(self.difference, point))
            if sign == _NEAR:
                near += 1
            elif sign != _UNKNOWN:
                signs.add(sign)
        if signs:
            return signs
        if near == len(samples) and (self.exact or any(p.contains(samples[0]) for p in self._equal)):
            return {0}
        return {UNKNOWN}


def _from_zero(piece: Piece) -> Piece:
    """The piece with an end below UNDERFLOW as 0: ln(x^2) = 2ln(x) is read from x = 9e-157 on
    only because x^2 is 0 before."""
    ends = [0.0 if 0 < abs(end) < UNDERFLOW else end for end in (piece.lower, piece.upper)]
    if ends == [piece.lower, piece.upper] or ends[0] == ends[1]:
        return piece
    closed = [piece.lower_closed and ends[0] == piece.lower, piece.upper_closed and ends[1] == piece.upper]
    return Piece(ends[0], ends[1], closed[0], closed[1])


def _common(first: Sequence[Piece], second: Sequence[Piece]) -> List[Piece]:
    """The stretches in both sets: where lhs <= rhs and lhs >= rhs, so lhs = rhs."""
    found: List[Piece] = []
    for one in first:
        for other in second:
            low, high = max(one.lower, other.lower), min(one.upper, other.upper)
            if low < high and not same_breakpoint(low, high):
                found.append(Piece(low, high, False, False))
    return found


def _samples(low: float, high: float) -> List[float]:
    """Points strictly between low and high (either may be infinite), a readable one first."""
    if math.isinf(low) and math.isinf(high):
        return [0.0, 1.0, -1.0, 2.7, -3.1]
    if math.isinf(high):
        return [low + step * max(1.0, abs(low)) for step in (1.0, 0.1, 5.0, 100.0)]
    if math.isinf(low):
        return [high - step * max(1.0, abs(high)) for step in (1.0, 0.1, 5.0, 100.0)]
    points = [low + (high - low) * part for part in (0.5, 0.25, 0.75, 0.05, 0.95)]
    return points + ([_middle(low, high)] if low != 0 and high != 0 else [])
