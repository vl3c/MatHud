"""Walking along one of two objects, past the places where it crosses the other.

Following an intersection needs an order and a direction: along a graph its crossings with a line
go up, down, up, down. A walk gives every place on one object a parameter ``s`` (x on a graph, the
length along a segment, the angle on a circle) and tells on which side of the other object the
place is. A crossing's ``sign`` is the side that the walk comes to there; two neighbouring
crossings of a continuous curve have opposite signs, and only such a pair can meet and vanish.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

from utils.geometry.intersections.curve_shapes import FunctionShape, Shape
from utils.geometry.intersections.shapes import CircleShape, EllipseShape, LineShape, PolygonShape
from utils.geometry.intersections.tolerances import EPS, TWO_PI, Point2, distance_between

# How far beside a crossing its two sides are looked up, for the length of the walk, and for the
# distance to the next crossing
_SIDE_STEP = 1e-5
_SIDE_STEP_TO_NEXT = 0.25
# The least part of a graph's length that counts for this: an upright line leaves no stretch of it
_LEAST_STRETCH = 1e-3
# Steps of the secant method, its first one, and when two of its places are one, for the size of s
_SECANT_STEPS = 25
_FIRST_STEP = 1e-6
_SAME_PARAMETER = 1e-13
# How often a step that went past the end of the graph is halved
_STEPS_BACK = 8
# How large the gap between the objects may be where the secant method ends
_GAP_LEFT = 1e-9


class Crossing:
    """A place where the walked object meets the other one."""

    def __init__(self, s: float, x: float, y: float, sign: int) -> None:
        self.s = s
        self.x = x
        self.y = y
        self.sign = sign  # -1 or 1; 0 where the curve has no two sides (at a pole, or its end)


class Walk:
    """One object walked along, the other one crossed.

    Attributes:
        low, high: Where the walk can cross the other object at all
        first_end, last_end: Where a crossing can leave or come in by itself, as one that slides
            over the end of a segment does. A closed figure has no such place: at the ends of its
            stretch of x only two crossings can meet
        length: How long the stretch is on which it can
        period: The length of a walk round a closed figure, 0 for any other
        direction: The way the crossed line points, which tells its two sides apart; None if the
            other object is no line, or the walk goes along the line itself
        may_turn_over: Whether a change can turn every crossing round, as one of a graph's sign does
    """

    period = 0.0
    direction: Optional[Point2] = None
    may_turn_over = False

    def __init__(self, walked: Any, other: Shape, low: float, high: float) -> None:
        self.walked = walked
        self.other = other
        self.low = low
        self.high = high
        self.length = high - low
        self.first_end = low
        self.last_end = high

    # Subclasses: the parameter of a place on the walked object, and the place of a parameter
    def parameter_of(self, x: float, y: float) -> float:
        raise NotImplementedError

    def point(self, s: float) -> Point2:
        raise NotImplementedError

    def distance(self, first: Any, second: Any) -> float:
        """How far one crossing is from another, or a tracked one from its place."""
        return distance_between((first.x, first.y), (second.x, second.y))

    def side(self, s: float) -> int:
        """1 or -1 for the two sides of the other object; 0 on it, or where the walk has no place."""
        return _side_of(self.other, *self.point(s))

    def crossings(self, places: Sequence[Point2]) -> List[Crossing]:
        """The places in the order of the walk; one where the objects only touch counts double."""
        ordered = sorted((self.parameter_of(x, y), x, y) for x, y in places)
        found: List[Crossing] = []
        for index, (s, x, y) in enumerate(ordered):
            step = self._side_step(ordered, index)
            before, after = self.side(s - step), self.side(s + step)
            if before and before == after:
                found.append(Crossing(s, x, y, -before))
                found.append(Crossing(s, x, y, before))
            else:
                found.append(Crossing(s, x, y, after or -before))
        return found

    def _side_step(self, ordered: Sequence[Tuple[float, float, float]], index: int) -> float:
        s, step = ordered[index][0], _SIDE_STEP * self.length
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(ordered) and ordered[neighbour][0] != s:
                step = min(step, _SIDE_STEP_TO_NEXT * abs(ordered[neighbour][0] - s))
        return step

    def crossing_near(self, last: Any, reach: float) -> Optional[Crossing]:
        """The crossing that the secant method finds from the last place, no farther than reach; None without."""
        other = self._part_near(last)
        if other is None:
            return None
        scale = max(1.0, abs(last.s))
        before, here = last.s + _FIRST_STEP * scale, last.s
        gap_before, gap = self._gap(other, before), self._gap(other, here)
        slope = 0.0
        for _ in range(_SECANT_STEPS):
            if not gap != gap_before or gap != gap or gap_before != gap_before:
                return None
            slope = (gap - gap_before) / (here - before)
            before, gap_before, here = here, gap, here - gap / slope
            if abs(here - last.s) > reach:
                return None
            gap = self._gap(other, here)
            for _ in range(_STEPS_BACK):
                if gap == gap:
                    break
                here = (here + before) / 2  # past the end of the graph: a shorter step
                gap = self._gap(other, here)
            if gap == 0 or abs(here - before) <= _SAME_PARAMETER * scale:
                break
        x, y = self.point(here)
        if not abs(gap) <= _GAP_LEFT * scale or not self._is_on_both(other, here, x, y):
            return None
        return Crossing(here, x, y, 0 if isinstance(self.other, PolygonShape) else (1 if slope > 0 else -1))

    def crosses_at(self, s: float) -> bool:
        """Whether the walk changes sides there, and is not only near the other object."""
        step = _FIRST_STEP * max(1.0, abs(s))
        return self.side(s - step) * self.side(s + step) < 0

    def _gap(self, other: Any, s: float) -> float:
        x, y = self.point(s)
        value: float = other.implicit(x, y) if math.isfinite(y) else math.nan
        return value if math.isfinite(value) else math.nan

    def _part_near(self, last: Any) -> Any:
        """What the secant method looks for: the other object, or the side of a polygon next to the place."""
        if not isinstance(self.other, PolygonShape):
            return self.other
        edges = [edge for edge in self.other.edges if edge is not None]
        return min(edges, key=lambda edge: _distance_to_edge(edge, last.x, last.y), default=None)

    def _is_on_both(self, other: Any, s: float, x: float, y: float) -> bool:
        return self.low <= s <= self.high and other.accepts(x, y) is not None


class GraphWalk(Walk):
    """Along the graph of a function, by x."""

    def __init__(self, graph: FunctionShape, other: Shape) -> None:
        low, high = graph.left, graph.right
        extent = _x_extent(other)
        if extent is not None:
            low, high = max(low, extent[0]), min(high, extent[1])
        super().__init__(graph, other, low, max(low, high))
        if isinstance(other, (CircleShape, EllipseShape, PolygonShape)):
            self.first_end, self.last_end = graph.left, graph.right
        self.length = max(self.length, _LEAST_STRETCH * (graph.right - graph.left))
        self.may_turn_over = isinstance(other, (LineShape, FunctionShape))
        if isinstance(other, LineShape):
            self.direction = ((other.x2 - other.x1) / other.length, (other.y2 - other.y1) / other.length)

    def parameter_of(self, x: float, y: float) -> float:
        return x

    def point(self, s: float) -> Point2:
        place: Point2 = self.walked.point(s)
        return place

    def distance(self, first: Any, second: Any) -> float:
        # Not the height: where the graph is steep, a place hardly moves and its height does
        return abs(float(first.s - second.s))


class LineWalk(Walk):
    """Along a segment or a whole line, by the length from its first point."""

    def __init__(self, line: LineShape, other: Shape) -> None:
        low, high = (0.0, line.length) if line.bounded else (-math.inf, math.inf)
        super().__init__(line, other, low, high)

    def parameter_of(self, x: float, y: float) -> float:
        return float(self.walked.parameter_of(x, y) * self.walked.length)

    def point(self, s: float) -> Point2:
        place: Point2 = self.walked.point_at(s / self.walked.length)
        return place

    def _side_step(self, ordered: Sequence[Tuple[float, float, float]], index: int) -> float:
        return min(_SIDE_STEP * self.walked.length, super()._side_step(ordered, index))


class RoundWalk(Walk):
    """Counter-clockwise round a circle, an arc's circle or an ellipse, by the angle."""

    period = TWO_PI

    def __init__(self, conic: Union[CircleShape, EllipseShape], other: Shape) -> None:
        super().__init__(conic, other, 0.0, TWO_PI)

    def parameter_of(self, x: float, y: float) -> float:
        if isinstance(self.walked, CircleShape):
            return self.walked.angle_of(x, y)
        return float((self.walked.accepts(x, y) or {})["angle"])

    def point(self, s: float) -> Point2:
        place: Point2 = self.walked.point_at_angle(s)
        return place

    def _is_on_both(self, other: Any, s: float, x: float, y: float) -> bool:
        return self.walked.accepts(x, y) is not None and other.accepts(x, y) is not None


class PolygonWalk(Walk):
    """Round a polygon, by the length from its first corner."""

    def __init__(self, polygon: PolygonShape, other: Shape) -> None:
        self.starts: List[float] = []
        total = 0.0
        for edge in polygon.edges:
            self.starts.append(total)
            total += edge.length if edge is not None else 0.0
        self.period = total
        super().__init__(polygon, other, 0.0, total)

    def parameter_of(self, x: float, y: float) -> float:
        edges = [index for index, edge in enumerate(self.walked.edges) if edge is not None]
        nearest = min(edges, key=lambda index: _distance_to_edge(self.walked.edges[index], x, y))
        edge = self.walked.edges[nearest]
        return float(self.starts[nearest] + min(max(edge.parameter_of(x, y), 0.0), 1.0) * edge.length)

    def point(self, s: float) -> Point2:
        along = s % self.period
        for start, edge in zip(reversed(self.starts), reversed(self.walked.edges)):
            if edge is not None and along >= start:
                place: Point2 = edge.point_at((along - start) / edge.length)
                return place
        corner: Point2 = self.walked.vertices[0]
        return corner


def walk_of(first: Shape, second: Shape) -> Walk:
    """The walk for two objects: along a graph if there is one, else along the line, else round one."""
    for walked, other in ((first, second), (second, first)):
        if isinstance(walked, FunctionShape):
            return GraphWalk(walked, other)
    for walked, other in ((first, second), (second, first)):
        if isinstance(walked, LineShape):
            return LineWalk(walked, other)
    for walked, other in ((first, second), (second, first)):
        if isinstance(walked, (EllipseShape, CircleShape)):
            return RoundWalk(walked, other)
    if isinstance(first, PolygonShape):
        return PolygonWalk(first, second)
    raise ValueError("one of them has no size")


def _side_of(other: Any, x: float, y: float) -> int:
    if not math.isfinite(y):
        return 0
    if isinstance(other, PolygonShape):
        return 1 if _is_inside(other.vertices, x, y) else -1
    value = other.implicit(x, y)
    return 1 if value > 0 else -1 if value < 0 else 0


def _is_inside(vertices: Sequence[Point2], x: float, y: float) -> bool:
    inside = False
    x1, y1 = vertices[-1]
    for x2, y2 in vertices:
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _x_extent(shape: Any) -> Optional[Tuple[float, float]]:
    if isinstance(shape, PolygonShape):
        xs = [x for x, _ in shape.vertices]
        return min(xs), max(xs)
    extent: Optional[Tuple[float, float]] = shape.x_extent()
    if extent is None:
        return None
    slack = EPS * max(1.0, abs(extent[0]), abs(extent[1]))
    return extent[0] - slack, extent[1] + slack


def _distance_to_edge(edge: LineShape, x: float, y: float) -> float:
    return distance_between(edge.point_at(min(max(edge.parameter_of(x, y), 0.0), 1.0)), (x, y))
