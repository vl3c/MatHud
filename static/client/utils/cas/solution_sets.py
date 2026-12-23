"""The solution sets of the steps of a derivation, compared cell by cell (check_steps).

The breakpoints of the sets being compared cut the real line into cells: the breakpoints
themselves and the open stretches between them. A StepSet says for each cell whether its
statement holds there, so two sets differ exactly in the cells where one holds and the other
does not. Breakpoints closer than SAME_BREAKPOINT (relative) are one cell, so ln(2) found by
sampling and ln(2) written as such are the same point.

Pure but for the sign readings (relation_readings), which ask math.js.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

from utils.cas.cas_text import find_closing_parenthesis
from utils.cas.real_sets import (
    Piece,
    SignChartFailure,
    Window,
    _holds_code,
    _piece_inequality,
    interval_notation,
    nice_number,
    number_text,
)
from utils.cas.relation_readings import UNKNOWN, ZERO_BREAKPOINT, Clock, Sign, SignReading, Unreadable, same_breakpoint
from utils.cas.step_relations import Relation, Statement, relations_of

# Whether a statement holds in a cell; None when that cannot be read
Holds = Optional[bool]

# A stretch narrower than this (relative) between two breakpoints may be their rounding
THIN_STRETCH = 1e-5


class Cell(NamedTuple):
    """A breakpoint (low == high; own holds every breakpoint merged into it) or an open stretch."""

    low: float
    high: float
    own: Tuple[float, ...]

    @property
    def is_point(self) -> bool:
        return self.low == self.high

    @property
    def is_thin(self) -> bool:
        size = max(abs(self.low), abs(self.high))
        return not self.is_point and math.isfinite(size) and self.high - self.low <= THIN_STRETCH * size


class Reach:
    """Where a derivation's solutions are compared.

    Attributes:
        window: for relations with trig functions of the unknown, None when there are none.
        cut: True when the window is the default one, so solutions beyond it exist.
    """

    def __init__(self, window: Optional[Window] = None, cut: bool = False) -> None:
        self.window = window
        self.cut = cut

    @staticmethod
    def of(statements: Sequence[Statement], variable: str, low: float, high: float) -> Reach:
        """The reach of a derivation whose given conditions hold only between low and high."""
        arguments = [
            argument
            for statement in statements
            for relation in relations_of(statement)
            for part in relation.parts
            for argument in _trig_arguments(part, variable)
        ]
        if not arguments:
            return Reach()
        if math.isfinite(low) and math.isfinite(high) and low < high:
            return Reach(Window(low, high, True, True, point_text(low), point_text(high)))
        size = _slowest_period(arguments, variable)
        low, high = max(low, -size), min(high, size)
        if low >= high:
            low, high = -size, size
        return Reach(Window(low, high, True, True, point_text(low), point_text(high)), cut=True)

    def repeats(self, parts: Sequence[str], variable: str) -> bool:
        from utils.cas.inequality_solver import only_in_trig_calls

        return bool(only_in_trig_calls(parts, variable))


def _trig_arguments(text: str, variable: str) -> List[str]:
    from utils.cas.inequality_solver import _TRIG_CALL, _closing_parenthesis, _has_name

    found = [text[match.end() : _closing_parenthesis(text, match.end() - 1)] for match in _TRIG_CALL.finditer(text)]
    return [argument for argument in found if _has_name(argument, variable)]


def _slowest_period(arguments: Sequence[str], variable: str) -> float:
    """2*pi/|k| for the smallest |k| among the arguments k*x + c; 2*pi for other arguments."""
    from utils.cas.symbolic_checks import SymbolicChecks

    slopes: List[float] = []
    for argument in arguments:
        function = SymbolicChecks.real_function(argument, variable)
        values = [function(point) for point in (1.0, 2.0, 5.0)] if function is not None else []
        if len(values) < 3 or any(value is None or not math.isfinite(value) for value in values):
            continue
        first, second, third = (float(value or 0.0) for value in values)
        slope = second - first
        if slope != 0 and abs(third - first - 4 * slope) <= 1e-9 * (abs(third) + abs(first)):
            slopes.append(abs(slope))
    return 2 * math.pi / min(slopes) if slopes else 2 * math.pi


class StepSet:
    """The solutions of one statement in one variable.

    Attributes:
        statement: with prepared expressions.
        readings: the sign readings of each relation, in relations_of order.
        breakpoints: all of theirs.
        window: the interval some reading was limited to, else None.
    """

    def __init__(self, statement: Statement, variable: str, reach: Reach, clock: Clock) -> None:
        self.statement = statement
        self.readings: List[List[SignReading]] = []
        self.window: Optional[Window] = None
        for relation in relations_of(statement):
            row = self._read(relation, variable, reach, clock)
            self.readings.append(row)
            for reading in row:
                self.window = self.window or reading.window
        self.breakpoints = sorted({point for row in self.readings for one in row for point in one.breakpoints})

    @staticmethod
    def _read(relation: Relation, variable: str, reach: Reach, clock: Clock) -> List[SignReading]:
        """The readings of a relation: on the whole line, or on reach's window when it repeats
        for ever (sin(x) = 1/2) or cannot be followed that far (x*sin(x) = 1)."""

        def readings(window: Optional[Window]) -> List[SignReading]:
            return [
                SignReading(relation.parts[index], relation.parts[index + 1], sign, variable, window, clock)
                for index, sign in enumerate(relation.signs)
            ]

        repeats = reach.window is not None and reach.repeats(relation.parts, variable)
        try:
            return readings(reach.window if repeats else None)
        except SignChartFailure as error:
            if reach.window is None or repeats:
                raise Unreadable(f"its solutions cannot be found reliably ({error})") from None
        try:
            return readings(reach.window)
        except SignChartFailure as error:
            raise Unreadable(f"its solutions cannot be found reliably ({error})") from None

    @property
    def exact(self) -> bool:
        return all(reading.exact for row in self.readings for reading in row)

    @property
    def constants(self) -> List[Tuple[float, str]]:
        """(value, text) of each c in x = c, x > c, ...: the exact text of an end."""
        found: List[Tuple[float, str]] = []
        for row in self.readings:
            for reading in row:
                if reading.constant is not None:
                    alone = reading.left.strip("() ") == reading.variable
                    found.append((reading.constant, reading.right if alone else reading.left))
        return found

    def holds(self, cell: Cell) -> Holds:
        index = [0]

        def held(statement: Statement) -> Holds:
            if isinstance(statement, Relation):
                row = self.readings[index[0]]
                index[0] += 1
                return _all([_sign_holds(reading, sign, cell) for reading, sign in zip(row, statement.signs)])
            values = [held(part) for part in statement.parts]
            return _any(values) if statement.word == "or" else _all(values)

        return held(self.statement)


class PieceSet:
    """A solution set given as intervals."""

    window: Optional[Window] = None

    def __init__(self, pieces: Sequence[Piece]) -> None:
        self.pieces = list(pieces)
        self.breakpoints = sorted(
            {end for piece in self.pieces for end in (piece.lower, piece.upper) if math.isfinite(end)}
        )

    def holds(self, cell: Cell) -> Holds:
        if cell.is_point:
            own = [point for point in cell.own if point in self.breakpoints] or [cell.low]
        else:
            own = [_inside(cell.low, cell.high)]
        return any(piece.contains(point) for piece in self.pieces for point in own)


AnySet = Union[StepSet, PieceSet]


def _sign_holds(reading: SignReading, sign: str, cell: Cell) -> Holds:
    if cell.is_point:
        own = [point for point in cell.own if point in reading.breakpoints]
        return _holds(reading.at(cell.low, own), sign)
    found = {_holds(value, sign) for value in reading.between(cell.low, cell.high)}
    return found.pop() if len(found) == 1 else None


def _holds(value: Sign, sign: str) -> Holds:
    if value is None:
        return False  # undefined there
    if value == UNKNOWN:
        return None
    if sign == "=":
        return bool(value == 0)
    if sign == "!=":
        return bool(value != 0)
    return bool(_holds_code(value, sign))


def _all(values: Sequence[Holds]) -> Holds:
    if any(value is False for value in values):
        return False
    return None if any(value is None for value in values) else True


def _any(values: Sequence[Holds]) -> Holds:
    if any(value is True for value in values):
        return True
    return None if any(value is None for value in values) else False


# ----- cells -----------------------------------------------------------------------------


class Comparison:
    """Two sets, before and after a step, beside a reference set and under given conditions.

    Attributes:
        cells: the cells of all four.
        before, after, reference: the cells where each holds (and the conditions do).
        lost, gained: the cells where only before, or only after, holds.
        unclear: True when some cell cannot be read or a difference may be rounding.
    """

    def __init__(
        self,
        before: AnySet,
        after: AnySet,
        reference: AnySet,
        given: Optional[AnySet],
        window: Optional[Window],
        preferred: Sequence[float] = (),
    ) -> None:
        breakpoints = [
            point for one in (before, after, reference, given) if one is not None for point in one.breakpoints
        ]
        self.cells = cells_of(breakpoints, preferred, window)
        self.before: List[Cell] = []
        self.after: List[Cell] = []
        self.reference: List[Cell] = []
        self.lost: List[Cell] = []
        self.gained: List[Cell] = []
        self.unclear = False
        self._considered = 0
        thin = {end for cell in self.cells if cell.is_thin for end in (cell.low, cell.high)}
        for cell in self.cells:
            if given is not None and not given.holds(cell):
                continue
            self._considered += 1
            first, second = before.holds(cell), after.holds(cell)
            if first:
                self.before.append(cell)
            if second:
                self.after.append(cell)
            if reference.holds(cell):
                self.reference.append(cell)
            if (
                first is None
                or second is None
                or (first != second and (cell.is_thin or (cell.is_point and cell.low in thin)))
            ):
                self.unclear = True
            elif first and not second:
                self.lost.append(cell)
            elif second and not first:
                self.gained.append(cell)

    @property
    def lost_from_reference(self) -> List[Cell]:
        return [cell for cell in self.lost if cell in self.reference]

    @property
    def new(self) -> List[Cell]:
        """The gained cells that are not in the reference set either."""
        return [cell for cell in self.gained if cell not in self.reference]

    @property
    def covers_everything(self) -> bool:
        return not self.lost and not self.gained and len(self.before) == self._considered


def cells_of(breakpoints: Sequence[float], preferred: Sequence[float], window: Optional[Window]) -> List[Cell]:
    """The cells the breakpoints cut, in order. A merged breakpoint is given as one of the
    preferred values (the c of x = c) or a nice number when it holds one. With a window, only
    the stretches inside it are cells, but every breakpoint is one."""
    clusters: List[List[float]] = []
    values = sorted(set(breakpoints))
    ordinary = any(abs(value) > 1e-3 for value in values)
    for value in values:
        if ordinary and abs(value) < ZERO_BREAKPOINT:
            if clusters and abs(clusters[-1][-1]) < ZERO_BREAKPOINT:
                clusters[-1].append(value)
                continue
        elif clusters and same_breakpoint(clusters[-1][-1], value):
            clusters[-1].append(value)
            continue
        clusters.append([value])
    points = [_representative(cluster, preferred, ordinary) for cluster in clusters]
    edges = [-math.inf] + points + [math.inf]
    cells: List[Cell] = []
    for index in range(len(edges) - 1):
        low, high = edges[index], edges[index + 1]
        if window is not None:
            low, high = max(low, window.lower), min(high, window.upper)
        if low < high:
            cells.append(Cell(low, high, ()))
        if index < len(points):
            cells.append(Cell(points[index], points[index], tuple(clusters[index])))
    return cells


def _representative(cluster: Sequence[float], preferred: Sequence[float], ordinary: bool) -> float:
    for value in cluster:
        if value in preferred:
            return value
    for value in cluster:
        nice = nice_number(value)
        if nice is not None and nice[1] == value:
            return value
    if ordinary and abs(cluster[0]) < ZERO_BREAKPOINT:
        return 0.0
    return 0.0 if cluster[0] <= 0 <= cluster[-1] else cluster[len(cluster) // 2]


def _inside(low: float, high: float) -> float:
    if math.isinf(low) and math.isinf(high):
        return 0.0
    if math.isinf(high):
        return low + max(1.0, abs(low))
    if math.isinf(low):
        return high - max(1.0, abs(high))
    return (low + high) / 2


def pieces_of(cells: Sequence[Cell]) -> List[Piece]:
    """Cells, in order, as intervals: neighbours joined."""
    pieces: List[Piece] = []
    run: List[Cell] = []
    for cell in list(cells) + [None]:
        if cell is not None and (not run or _touch(run[-1], cell)):
            run.append(cell)
            continue
        if run:
            pieces.append(Piece(run[0].low, run[-1].high, run[0].is_point, run[-1].is_point))
        run = [cell] if cell is not None else []
    return pieces


def _touch(first: Cell, second: Cell) -> bool:
    return first.high == second.low and first.is_point != second.is_point


# ----- text ------------------------------------------------------------------------------


class Notation(NamedTuple):
    """How the numbers of a derivation are written.

    Attributes:
        constants: (value, text) of the constants in its steps, such as sqrt(2).
        decimals: the steps are written with decimals, so 6867/10 is 686.7.
    """

    constants: Sequence[Tuple[float, str]] = ()
    decimals: bool = False


def set_text(pieces: Sequence[Piece], variable: str, notation: Notation = Notation(), limit: int = 6) -> str:
    """x = 2 or x > 5; an end with a known exact text (sqrt(2)) is written with it."""
    if not pieces:
        return "no real solution"
    if interval_notation(pieces) == "(-Infinity, Infinity)":
        return "all real numbers"
    texts: List[str] = []
    for piece in list(pieces)[:limit]:
        named = Piece(
            piece.lower,
            piece.upper,
            piece.lower_closed,
            piece.upper_closed,
            point_text(piece.lower, notation),
            point_text(piece.upper, notation),
        )
        texts.append(str(_piece_inequality(named, variable)))
    if len(pieces) > limit:
        texts.append("...")
    return " or ".join(texts)


def point_text(value: float, notation: Notation = Notation()) -> str:
    """A number as an answer writes it: 2, 1/3, pi/6, the constant's own text (sqrt(2)), or 6 digits."""
    nice = nice_number(value)
    if nice is not None and nice[1] == 0 and value != 0:
        nice = None  # 3.3e-19 is not 0
    if abs(value) >= 1e15:
        nice = None  # not 1203999999999999991611392
    if nice is not None and not (notation.decimals and "/" in nice[0] and "pi" not in nice[0]):
        return str(nice[0])
    for constant, text in notation.constants:
        if same_breakpoint(constant, value) and len(text) <= 40:
            return _bare(text.replace(" ", ""))
    return str(number_text(value, 6))


def _bare(text: str) -> str:
    """text without a pair of parentheses around all of it."""
    while text.startswith("(") and find_closing_parenthesis(text, 0) == len(text) - 1:
        text = text[1:-1]
    return text


def six_digits(value: float) -> float:
    """value to 6 significant digits, as reasons write it."""
    return float(format(value, ".6g"))


def witness(cell: Cell) -> float:
    """A number in the cell: its point, or a readable one (an integer near 0, a half) inside."""
    if cell.is_point:
        return cell.low
    candidates = [0.0]
    for whole in range(1, 11):
        candidates += [float(whole), -float(whole)]
    candidates += [half for whole in range(0, 5) for half in (whole + 0.5, -whole - 0.5)]
    for candidate in candidates:
        if cell.low < candidate < cell.high:
            return candidate
    if math.isinf(cell.high):
        return float(math.floor(cell.low) + 1)
    if math.isinf(cell.low):
        return float(math.ceil(cell.high) - 1)
    middle = (cell.low + cell.high) / 2
    short = six_digits(middle)
    return short if cell.low < short < cell.high else middle
