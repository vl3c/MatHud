"""The points of the drawing that stand on intersections without following them.

``find_intersections`` reuses a point that is already where two objects meet: the origin for
``x^2`` and ``m*x``, a corner of a triangle on its circumcircle. Such a point marks its intersection,
so the points that follow the same two objects have to go on marking the others.

No browser imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from utils.geometry.constructions import input_values
from utils.geometry.followed_intersections import both_places, figure_signature, is_at, is_told_by_position
from utils.geometry.intersections.tolerances import Point2

if TYPE_CHECKING:
    from drawables.construction import Construction
    from managers.drawables_container import DrawablesContainer


class StandingPoints:
    """Looks up the points that are on the canvas now."""

    def __init__(self, drawables: "DrawablesContainer") -> None:
        self.drawables = drawables

    def place_of(self, name: str) -> Optional[Point2]:
        """Where the point of that name is; None if it is hidden or gone."""
        for point in self.drawables.Points:
            if point.name == name:
                return None if getattr(point, "undefined", False) else (float(point.x), float(point.y))
        return None

    def visible_except(self, following: Sequence[Any]) -> List[Any]:
        """The points that are shown, without the given ones."""
        left_out = {id(point) for point in following}
        return [
            point
            for point in self.drawables.Points
            if id(point) not in left_out and not getattr(point, "undefined", False)
        ]

    @staticmethod
    def name_at(points: Sequence[Any], place: Point2, size: float) -> str:
        """The first of these points that is at the place, by its name; "" without one."""
        for point in points:
            if is_at(place, (point.x, point.y), size):
                return str(point.name)
        return ""

    # ------------------- The other one of two intersections -------------------

    def take_the_other(self, record: "Construction") -> None:
        """Let the point of an intersection told by position be the one where the point beside it is not.

        A line through the point P of a circle meets it in P and in one other place; which of the two
        comes first along the line changes as the line turns. While the two objects stay as they are, P
        may move on its own, along the circle, and the other point has nothing to do with it.
        """
        now = _signature(record)
        changed, record.beside_from = now != record.beside_from, now
        place = self.place_of(record.beside) if record.beside else None
        if place is None:
            record.beside = ""
            return
        places = both_places(input_values(record.inputs), record.params)
        there = [which for which, found in places.items() if is_at(found, place, _size(places))]
        if len(there) == 1 and changed:
            record.params["which"] = 1 - there[0]
        elif places and 1 - int(record.params.get("which") or 0) not in there:
            record.beside = ""

    def note_beside(self, record: "Construction", records: Sequence["Construction"]) -> None:
        """Remember the point that marks the other intersection, unless a point follows that one."""
        if record.beside or len(record.inputs) == 4 or not is_told_by_position(input_values(record.inputs)):
            return
        which = int(record.params.get("which") or 0)
        places = both_places(input_values(record.inputs), record.params)
        size = _size(places)
        if len(places) < 2 or is_at(places[0], places[1], size):
            return
        pair = [other for other in records if is_same_pair(other, record)]
        if any(other.live_outputs() and int(other.params.get("which") or 0) != which for other in pair):
            return
        following = [output for other in pair for output in other.live_outputs()]
        record.beside_from = _signature(record)
        record.beside = self.name_at(self.visible_except(following), places[1 - which], size)


def is_same_pair(first: "Construction", second: "Construction") -> bool:
    """Whether two records are intersections of the same two objects."""
    return first.op == second.op and is_intersection_of(first, second.inputs, second.params.get("extended"))


def is_intersection_of(record: "Construction", inputs: Sequence[Any], extended: Optional[Sequence[int]]) -> bool:
    """Whether a record is an intersection of these objects, taken as the same lines or segments."""
    if record.op != "intersection" or len(record.inputs) != len(inputs):
        return False
    same_objects = all(a is b for a, b in zip(record.inputs, inputs))
    return same_objects and list(record.params.get("extended") or ()) == list(extended or ())


def _signature(record: "Construction") -> str:
    return repr([figure_signature(value) for value in input_values(record.inputs)])


def _size(places: Dict[int, Point2]) -> float:
    return max((abs(value) for place in places.values() for value in place), default=0.0)
