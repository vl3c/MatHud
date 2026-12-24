"""Marks in pixels: their lines, arcs and fills, and where their texts go.

A text has several places it can stand at, the best first. Texts keep clear of each other and of the
names on the drawing; a name that is still in the way moves (``SharedLabelLayout.obstacles``).

No browser imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

from explanation.drawn_places import ends_beyond
from explanation.mark_shapes import MarkShape
from explanation.places import Place
from view.content_extent import TRACED_CLASSES, extent_points_of, is_finite

Pixel = Tuple[float, float]
Box = Tuple[float, float, float, float]  # left, right, top, bottom, as in the label layout

TEXT_HEIGHT = 20.0
RING_RADIUS = 12.0
_TEXT_GAP = 7.0
_POINT_GAP = 10.0  # between an arrow and the point it is about
_ARROW_LENGTH = 70.0  # of an arrow that is given only the place it points at
_HEAD_LENGTH = 13.0
_HEAD_HALF_WIDTH = 5.5
_ARC_RADIUS = 34.0
_ARC_STEP = 9.0  # between the arcs of angles that lie over each other
_ARC_SHARE = 0.45  # of the shorter arm, at most
_LEAST_ARC = 10.0
_SQUARE_SHARE = 0.55  # the side of a square corner, as a share of the arc's radius
_BAR_PLOTS = ("BarsPlot", "DiscretePlot")  # known by their bars, not by themselves
_NEARLY_FLAT = math.radians(165.0)  # from here the two arms lie on the line between their ends
_ALONG_ARM = math.radians(8.0)
_ARC_COST = 0.25  # of covering an arc, as a share of covering another text
_EDGE = 6.0  # kept free between a text and the edge of the view


@dataclass
class MarkDrawing:
    """One mark in pixels.

    Attributes:
        color: A CSS color
        rings: Centers of rings around points
        dots: Places that a text beside them is about
        arms: Thin lines along the sides of an angle, where the drawing has none or a faded one
        lines: Lines with whether they are dashed
        heads: Arrowheads as triangles
        fills: Tinted polygons
        arcs: Center, radius, start and end angle, clockwise on the screen
        corners: The two sides of a square corner, as three places
        vertex: Where the arms of an angle meet
        text: What is written
        spots: Where its middle can be, the best first
    """

    color: str
    rings: List[Pixel] = field(default_factory=list)
    dots: List[Pixel] = field(default_factory=list)
    arms: List[Tuple[Pixel, Pixel]] = field(default_factory=list)
    lines: List[Tuple[Pixel, Pixel, bool]] = field(default_factory=list)
    heads: List[List[Pixel]] = field(default_factory=list)
    fills: List[List[Pixel]] = field(default_factory=list)
    arcs: List[Tuple[Pixel, float, float, float]] = field(default_factory=list)
    corners: List[List[Pixel]] = field(default_factory=list)
    vertex: Optional[Pixel] = None
    text: str = ""
    spots: List[Pixel] = field(default_factory=list)


class MarkLayout:
    """Lays out the marks of one step in one view."""

    def __init__(
        self,
        to_screen: Callable[[float, float], Pixel],
        sight: Box,
        center: Pixel,
        measure: Callable[[str], float],
        places_on: Callable[[Any], List[Tuple[float, float]]],
        is_drawn_at: Callable[[float, float], bool] = lambda _x, _y: False,
        is_bright_at: Callable[[float, float], bool] = lambda _x, _y: False,
        lines_from: Callable[[float, float], List[Tuple[float, float]]] = lambda _x, _y: [],
    ) -> None:
        """
        Args:
            to_screen: Math coordinates to pixels
            sight: The part of the stage that nothing covers
            center: The middle of what the step shows, in pixels; texts rather stand outside of it
            measure: The width of a text in pixels
            places_on: Places on a curve that is drawn, in math coordinates
            is_drawn_at: Whether a line, a curve or a point is drawn at math coordinates
            is_bright_at: Whether one is drawn there that is not faded
            lines_from: The far ends of the straight lines that leave a place, all in math coordinates
        """
        self._is_bright_at = is_bright_at
        self._is_drawn_at = is_drawn_at
        self._lines_from = lines_from
        self._marked_lines: List[Tuple[Pixel, Pixel]] = []  # that the marks of the step draw
        self._places_on = places_on
        self._to_screen = to_screen
        self._sight = sight
        self._center = center
        self._measure = measure
        self._angles: List[Tuple[Pixel, float, float]] = []  # corner, start and sweep of those laid out

    def lay_out_all(self, shapes: Sequence[MarkShape]) -> List[MarkDrawing]:
        """The marks of a step, each knowing the lines that the others draw."""
        for shape in shapes:
            places = [self._at(place) for place in shape.places]
            if shape.kind in ("line", "length"):
                self._marked_lines.append((places[0], places[1]))
            elif shape.kind == "angle":
                self._marked_lines += [(places[1], places[0]), (places[1], places[2])]
        return [self.lay_out(shape) for shape in shapes]

    def lay_out(self, shape: MarkShape) -> MarkDrawing:
        drawing = MarkDrawing(shape.color, text=shape.text)
        lay_out: Callable[[MarkDrawing, MarkShape], None] = {
            "highlight": self._highlight,
            "arrow": self._arrow,
            "label": self._label,
            "line": self._line,
            "length": self._line,
            "area": self._area,
            "angle": self._angle,
        }[shape.kind]
        lay_out(drawing, shape)
        return drawing

    # ------------------- One of each type -------------------

    def _highlight(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        """Rings around points; the outlines of other objects are drawn by the highlighter layer."""
        for drawable in shape.objects:
            if drawable.get_class_name() == "Point":
                drawing.rings.append(self._to_screen(drawable.x, drawable.y))
        drawing.rings += [self._at(place) for place in shape.places]
        if shape.text and shape.objects:
            drawing.spots = self._spots_at_object(shape.objects[0], shape.text)
        elif shape.text:
            drawing.spots = self._spots_at_point(drawing.rings[0], shape.text, RING_RADIUS + 4)

    def _arrow(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        place = shape.places[-1]
        tip = self._at(place)
        if len(shape.places) == 2:
            tail = self._at(shape.places[0])
            along = _unit(tail, tip)
            start = _moved(tail, along, _POINT_GAP / 2 if shape.places[0].point is not None else 0.0)
        else:
            along = self._direction_to(tip, place.point is not None)
            tail = start = _moved(tip, along, -_ARROW_LENGTH)
        end = _moved(tip, along, -(_POINT_GAP if place.point is not None else 2.0))
        neck = _moved(end, along, -_HEAD_LENGTH)
        side = (-along[1], along[0])
        drawing.lines.append((start, _moved(neck, along, 2.0), False))
        drawing.heads.append([end, _moved(neck, side, _HEAD_HALF_WIDTH), _moved(neck, side, -_HEAD_HALF_WIDTH)])
        if shape.text:
            backwards = (-along[0], -along[1])
            drawing.spots = [
                self._beside(tail, direction, shape.text, _TEXT_GAP)
                for direction in (backwards, side, (-side[0], -side[1]))
            ]

    def _label(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        """Beside a point, or beside a dot where it would cover a line; elsewhere right at its place."""
        place = shape.places[0]
        at = self._at(place)
        drawing.spots = self._spots_at_point(at, shape.text, _POINT_GAP)
        if place.point is not None:
            return
        if self._is_drawn_at(place.x, place.y):
            drawing.dots.append(at)
        else:
            drawing.spots.insert(0, at)

    def _line(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        start, end = self._at(shape.places[0]), self._at(shape.places[1])
        drawing.lines.append((start, end, shape.kind == "line"))
        if shape.text:
            drawing.spots = self._spots_along(start, end, shape.text)

    def _area(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        corners = [self._at(place) for place in shape.places]
        drawing.fills.append(corners)
        if shape.text:
            middle = _centroid(corners)
            drawing.spots = [middle, *(_moved(middle, way, TEXT_HEIGHT * 1.5) for way in ((0, 1), (0, -1)))]

    def _angle(self, drawing: MarkDrawing, shape: MarkShape) -> None:
        first, corner, last = (self._at(place) for place in shape.places)
        drawing.vertex = corner
        for place, end in ((shape.places[0], first), (shape.places[2], last)):
            if not self._is_bright_between(shape.places[1], place):
                drawing.arms.append((corner, end))
        start, sweep = _start_and_sweep(corner, first, last)
        radius = self._arc_radius(corner, start, sweep, min(math.dist(corner, first), math.dist(corner, last)))
        middle = start + sweep / 2
        if shape.is_square:
            side = radius * _SQUARE_SHARE
            one, other = _toward(start), _toward(start + sweep)
            foot = _moved(corner, one, side)
            drawing.corners.append([foot, _moved(foot, other, side), _moved(corner, other, side)])
            radius = side * math.sqrt(2.0)
        else:
            drawing.arcs.append((corner, radius, start, start + sweep))
        if shape.text:
            room = math.inf
            if sweep < _NEARLY_FLAT and self._is_drawn_between(shape.places[0], shape.places[2]):
                room = _depth(math.dist(corner, first), math.dist(corner, last), sweep)
            is_open = not self._has_line_outside(shape.places[1], start, sweep)
            drawing.spots = self._spots_at_angle(corner, middle, sweep, radius, room, is_open, shape.text)
            if is_open and room < math.inf:  # a triangle, whose other corners may have sizes of their own
                drawing.spots = [
                    spot
                    for spot in drawing.spots
                    if math.dist(spot, corner) < min(math.dist(spot, first), math.dist(spot, last))
                ] or drawing.spots

    def _spots_at_angle(
        self, corner: Pixel, middle: float, sweep: float, radius: float, room: float, is_open: bool, text: str
    ) -> List[Pixel]:
        """Behind the arc where there is room before the opposite side, else outside of the corner.

        On the far side of a small triangle the size would seem to belong to another corner. Outside of a
        corner that is not open, where other lines leave it too, it would seem to belong to another angle.
        """
        inwards = _toward(middle)
        gaps = [radius + _TEXT_GAP + more * TEXT_HEIGHT for more in (0, 1, 2)]
        reach = math.dist(self._beside(corner, inwards, text, 0.0), corner)
        inside = [self._beside(corner, inwards, text, gap) for gap in gaps if gap + 2 * reach <= room]
        if not is_open:
            return inside or [self._beside(corner, inwards, text, gap) for gap in gaps]
        aside = (2 * math.pi - sweep) / 4
        ways = [_toward(middle + math.pi + turn) for turn in (0.0, aside, -aside)]
        return inside + [self._beside(corner, way, text, _POINT_GAP) for way in ways]

    # ------------------- Places -------------------

    def _at(self, place: Place) -> Pixel:
        return self._to_screen(place.x, place.y)

    def _is_bright_between(self, start: Place, end: Place) -> bool:
        """Whether a line that is not faded already joins two places."""
        return all(
            self._is_bright_at(start.x + (end.x - start.x) * share, start.y + (end.y - start.y) * share)
            for share in (0.3, 0.7)
        )

    def _has_line_outside(self, corner: Place, start: float, sweep: float) -> bool:
        """Whether a straight line leaves the corner of an angle outside of the angle."""
        at = self._at(corner)
        ends = [self._to_screen(x, y) for x, y in self._lines_from(corner.x, corner.y)]
        ends += [end for one, other in self._marked_lines for end in ends_beyond(at, one, other)]
        ahead = [(math.atan2(end[1] - at[1], end[0] - at[0]) - start) % (2 * math.pi) for end in ends]
        return any(sweep + _ALONG_ARM < angle < 2 * math.pi - _ALONG_ARM for angle in ahead)

    def _is_drawn_between(self, start: Place, end: Place) -> bool:
        """Whether a line joins two places, faded or not."""
        return all(
            self._is_drawn_at(start.x + (end.x - start.x) * share, start.y + (end.y - start.y) * share)
            for share in (0.3, 0.7)
        )

    def _arc_radius(self, corner: Pixel, start: float, sweep: float, arm: float) -> float:
        """Smaller between short arms, and larger than the arcs that already are on the same part of the corner."""
        under = [
            1
            for other, its_start, its_sweep in self._angles
            if math.dist(corner, other) < 1.0 and _is_overlapping(start, sweep, its_start, its_sweep)
        ]
        self._angles.append((corner, start, sweep))
        return max(min(_ARC_RADIUS + _ARC_STEP * len(under), arm * _ARC_SHARE), _LEAST_ARC)

    def _direction_to(self, tip: Pixel, is_point: bool) -> Pixel:
        """Which way an arrow comes from when only its tip is given: from outside, and from where there is room.

        The name of a point stands to its upper right, so an arrow to a point comes from there last.
        """
        outside = (tip[0] - self._center[0], tip[1] - self._center[1])

        def badness(way: Pixel) -> Tuple[bool, bool, float]:
            tail = _moved(tip, way, _ARROW_LENGTH)
            left, right, top, bottom = self._sight
            is_out = not (left + 20 <= tail[0] <= right - 20 and top + 20 <= tail[1] <= bottom - 20)
            is_over_name = is_point and way[0] > 0 > way[1]
            return is_out, is_over_name, -(way[0] * outside[0] + way[1] * outside[1])

        half = math.sqrt(0.5)
        from_where = min([(-half, -half), (-half, half), (half, half), (half, -half)], key=badness)
        return -from_where[0], -from_where[1]

    def _beside(self, at: Pixel, direction: Pixel, text: str, gap: float) -> Pixel:
        """The middle of a text that begins a gap away from a place, whatever the direction."""
        half_width, half_height = self._measure(text) / 2, TEXT_HEIGHT / 2
        reach = min(
            half_width / max(abs(direction[0]), 1e-9),
            half_height / max(abs(direction[1]), 1e-9),
        )
        return _moved(at, direction, gap + reach)

    def _spots_at_point(self, at: Pixel, text: str, gap: float) -> List[Pixel]:
        """Around a point, whose name stands to its upper right."""
        return [self._beside(at, way, text, gap) for way in ((0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0))]

    def _spots_along(self, start: Pixel, end: Pixel, text: str) -> List[Pixel]:
        """Beside a line: at its middle, then nearer to its ends, on the outside first."""
        along = _unit(start, end)
        normal = (-along[1], along[0])
        middle = _between(start, end, 0.5)
        if (middle[0] - self._center[0]) * normal[0] + (middle[1] - self._center[1]) * normal[1] < 0:
            normal = (-normal[0], -normal[1])
        sides = (normal, (-normal[0], -normal[1]))
        return [self._off_line(_between(start, end, share), side, text) for share in (0.5, 0.3, 0.7) for side in sides]

    def _off_line(self, at: Pixel, normal: Pixel, text: str) -> Pixel:
        """The middle of a text that touches a line only with a corner, a small gap away."""
        half_width, half_height = self._measure(text) / 2, TEXT_HEIGHT / 2
        return _moved(at, normal, abs(normal[0]) * half_width + abs(normal[1]) * half_height + _TEXT_GAP / 2)

    def _spots_at_object(self, drawable: Any, text: str) -> List[Pixel]:
        """Where the text of a highlight stands: at a point, along a segment, on top of anything else."""
        class_name = drawable.get_class_name()
        corners = [
            self._to_screen(x, y)
            for x, y in extent_points_of(drawable, class_name, 32)
            if is_finite(x) and is_finite(y)
        ]
        if class_name in _BAR_PLOTS:
            corners = [self._to_screen(x, y) for x, y in self._places_on(drawable)]
        if not corners or class_name in TRACED_CLASSES:
            return self._spots_at_curve(drawable, text)
        if class_name == "Point":
            return self._spots_at_point(corners[0], text, RING_RADIUS + 4)
        if class_name in ("Segment", "Vector"):
            return self._spots_along(corners[0], corners[1], text)
        xs, ys = [x for x, _ in corners], [y for _, y in corners]
        middle = (min(xs) + max(xs)) / 2
        return [
            self._beside((middle, min(ys)), (0.0, -1.0), text, _TEXT_GAP),
            self._beside((middle, max(ys)), (0.0, 1.0), text, _TEXT_GAP),
        ]

    def _spots_at_curve(self, drawable: Any, text: str) -> List[Pixel]:
        """Above or below the place on a curve that is nearest to the middle of the view."""
        left, right, top, bottom = self._sight
        middle = ((left + right) / 2, (top + bottom) / 2)
        places = [self._to_screen(x, y) for x, y in self._places_on(drawable)]
        if not places:
            return [(middle[0], top + 2 * TEXT_HEIGHT)]
        nearest = min(places, key=lambda place: math.dist(place, middle))
        ways = ((0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0))
        return [self._beside(nearest, way, text, _TEXT_GAP) for way in ways]


def place_texts(
    drawings: Sequence[MarkDrawing], taken: Sequence[Box], sight: Box, measure: Callable[[str], float]
) -> List[Tuple[MarkDrawing, Pixel]]:
    """Where each text goes: its first free spot, else the one that covers the least of the others.

    Args:
        drawings: The marks of the step
        taken: What the names on the drawing cover
        sight: The part of the view that nothing covers; a text is pushed back into it
        measure: The width of a text in pixels
    """
    placed: List[Tuple[MarkDrawing, Pixel]] = []
    boxes = list(taken)
    arcs = [(drawing.vertex, box) for drawing in drawings for box in _arc_boxes(drawing)]
    for drawing in drawings:
        if not drawing.text or not drawing.spots:
            continue
        width = measure(drawing.text)
        spots = [_pushed_into(spot, width, sight) for spot in drawing.spots]
        # Moving away from its own place counts too: a pushed spot can cover the mark itself
        others = [box for vertex, box in arcs if vertex != drawing.vertex]
        cost = [
            (
                sum(_overlap(text_box(spot, width), box) for box in boxes)
                + sum(_overlap(text_box(spot, width), box) for box in others) * _ARC_COST
                + 20 * math.dist(spot, wanted),
                order,
            )
            for order, (spot, wanted) in enumerate(zip(spots, drawing.spots))
        ]
        best = spots[min(cost)[1]]
        boxes.append(text_box(best, width))
        placed.append((drawing, best))
    return placed


def _arc_boxes(drawing: MarkDrawing) -> List[Box]:
    """What the arcs and square corners of a mark cover."""
    around = [
        [center, *(_moved(center, _toward(start + (end - start) * share), radius) for share in (0.0, 0.5, 1.0))]
        for center, radius, start, end in drawing.arcs
    ]
    return [
        (min(x for x, _ in places), max(x for x, _ in places), min(y for _, y in places), max(y for _, y in places))
        for places in [*around, *drawing.corners]
    ]


def text_box(middle: Pixel, width: float) -> Box:
    x, y = middle
    return x - width / 2 - 2, x + width / 2 + 2, y - TEXT_HEIGHT / 2, y + TEXT_HEIGHT / 2


def _pushed_into(spot: Pixel, width: float, sight: Box) -> Pixel:
    left, right, top, bottom = sight
    x = max(min(spot[0], right - width / 2 - _EDGE), left + width / 2 + _EDGE)
    y = max(min(spot[1], bottom - TEXT_HEIGHT / 2 - _EDGE), top + TEXT_HEIGHT / 2 + _EDGE)
    return x, y


def _overlap(one: Box, other: Box) -> float:
    across = min(one[1], other[1]) - max(one[0], other[0])
    up = min(one[3], other[3]) - max(one[2], other[2])
    return across * up if across > 0 and up > 0 else 0.0


def _start_and_sweep(corner: Pixel, first: Pixel, last: Pixel) -> Tuple[float, float]:
    """The arc between two arms, clockwise on the screen, the smaller one of the two."""
    one = math.atan2(first[1] - corner[1], first[0] - corner[0])
    other = math.atan2(last[1] - corner[1], last[0] - corner[0])
    sweep = (other - one) % (2 * math.pi)
    return (one, sweep) if sweep <= math.pi else (other, 2 * math.pi - sweep)


def _depth(one_arm: float, other_arm: float, sweep: float) -> float:
    """How far it is from the corner of a triangle to the opposite side, along the middle of the angle."""
    return 2 * one_arm * other_arm * math.cos(sweep / 2) / max(one_arm + other_arm, 1e-9)


def _is_overlapping(start: float, sweep: float, its_start: float, its_sweep: float) -> bool:
    """Whether two arcs of one corner share more than an arm."""
    slack = 0.02
    ahead = (its_start - start) % (2 * math.pi)
    behind = (start - its_start) % (2 * math.pi)
    return ahead < sweep - slack or behind < its_sweep - slack


def _toward(angle: float) -> Pixel:
    return math.cos(angle), math.sin(angle)


def _unit(start: Pixel, end: Pixel) -> Pixel:
    length = math.dist(start, end) or 1.0
    return (end[0] - start[0]) / length, (end[1] - start[1]) / length


def _moved(at: Pixel, direction: Pixel, by: float) -> Pixel:
    return at[0] + direction[0] * by, at[1] + direction[1] * by


def _between(start: Pixel, end: Pixel, share: float) -> Pixel:
    return start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share


def _centroid(corners: Sequence[Pixel]) -> Pixel:
    """The middle of a polygon's area; of its corners when it has none."""
    twice_area, x, y = 0.0, 0.0, 0.0
    origin = corners[0]
    for (x0, y0), (x1, y1) in zip(corners, [*corners[1:], origin]):
        ax, ay, bx, by = x0 - origin[0], y0 - origin[1], x1 - origin[0], y1 - origin[1]
        cross = ax * by - bx * ay
        twice_area += cross
        x += (ax + bx) * cross
        y += (ay + by) * cross
    if abs(twice_area) < 1e-6:
        return sum(x for x, _ in corners) / len(corners), sum(y for _, y in corners) / len(corners)
    return origin[0] + x / (3 * twice_area), origin[1] + y / (3 * twice_area)
