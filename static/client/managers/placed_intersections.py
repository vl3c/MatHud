"""Makes the points that find_intersections places follow the two objects.

Each new point gets a construction record (ConstructionFollower) with the two objects as its
inputs. When the same two objects had points before, the new ones join them: they are tracked
together, so no two of them end up on one intersection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from managers.standing_points import is_intersection_of
from utils.geometry.constructions import input_values
from utils.geometry.followed_intersections import (
    FOLLOWED_FIGURES,
    intersection_identity,
    intersection_place,
    is_at,
    is_told_by_position,
)
from utils.geometry.intersections.intersection_types import IntersectionPoint

if TYPE_CHECKING:
    from drawables.construction import Construction
    from drawables.point import Point
    from managers.point_manager import PointManager
    from view.canvas import Canvas

LINE_KINDS = ("segment", "vector")
FUNCTION_KINDS = ("function", "piecewise_function")

# An object that find_intersections looked up, and its kind
Found = Tuple[Any, str]


class PlacedIntersections:
    """Records which intersection of which two objects a placed point is.

    Attributes:
        canvas: The Canvas (its visible range, and the ConstructionFollower)
        point_manager: Looks up the placed points
    """

    def __init__(self, canvas: "Canvas", point_manager: "PointManager") -> None:
        self.canvas = canvas
        self.point_manager = point_manager

    def use_followed_places(
        self, found: Sequence[Found], points: Sequence[IntersectionPoint], size: float, extend_lines: bool
    ) -> None:
        """Give each intersection the very coordinates of the point that follows it already, so that
        a point which was rounded otherwise is found there and not placed again.

        Args:
            size: The size of the two objects, for how near is the same place
        """
        construction = self._construction_of(found, extend_lines)
        if construction is None:
            return
        _, _, earlier = construction
        following = [output for record in earlier for output in record.live_outputs() if not output.undefined]
        for point in points:
            for output in following:
                if is_at((output.x, output.y), (point["x"], point["y"]), size):
                    point["x"], point["y"] = output.x, output.y
                    break

    def let_follow(self, found: Sequence[Found], placed: Sequence[IntersectionPoint], extend_lines: bool) -> str:
        """Record what the new points are the intersections of; the note that says which follow."""
        staying = []
        for point in placed:
            drawable = self.point_manager.get_point_by_name(point["point_name"])
            if drawable is None or not self._let_point_follow(drawable, point, found, extend_lines):
                staying.append(point["point_name"])
        both = " and ".join(str(drawable.name) for drawable, _ in found)
        if not staying:
            return f"The created points follow {both} from now on."
        return f"{', '.join(staying)} will not follow when {both} change; find the intersections again then."

    def _let_point_follow(
        self, drawable: "Point", point: IntersectionPoint, found: Sequence[Found], extend_lines: bool
    ) -> bool:
        """Whether the point follows: it does not on a parametric or polar curve."""
        construction = self._construction_of(found, extend_lines)
        if construction is None:
            return False
        inputs, params, earlier = construction
        ranges = [record.params["x_range"] for record in earlier if "x_range" in record.params]
        if "x_range" in params:
            params["x_range"] = _joined([params["x_range"], *ranges])
        values = input_values(inputs)
        identity = intersection_identity(values, params, (point["x"], point["y"]))
        if identity is None:
            return False
        if is_told_by_position(values):
            drawable.update_position(*intersection_place(values, identity))
        else:
            self._join(earlier, identity)
        self.canvas.drawable_manager.construction_follower.add("intersection", inputs, [drawable], identity)
        return True

    @staticmethod
    def _join(earlier: Sequence["Construction"], identity: Dict[str, Any]) -> None:
        """Give the point a number of its own among the earlier ones, and all of them the same range."""
        numbers = [record.params.get("which") for record in earlier]
        while identity["which"] in numbers:
            identity["which"] += 1
        for record in earlier:
            if "x_range" in identity:
                record.params["x_range"] = list(identity["x_range"])

    def _construction_of(
        self, found: Sequence[Found], extend_lines: bool
    ) -> Optional[Tuple[List[Any], Dict[str, Any], List["Construction"]]]:
        """The inputs and parameters for the two objects, and the records of the points that follow
        them already; None if no point can follow them. The objects may have been named the other
        way round before, and are then taken in that order.
        """
        records = self.canvas.drawable_manager.construction_follower.records
        for figures in (found, found[::-1]):
            taken = self._inputs_and_params(figures, extend_lines)
            if taken is None:
                return None
            earlier = [record for record in records if is_intersection_of(record, taken[0], taken[1].get("extended"))]
            if earlier:
                return taken[0], taken[1], earlier
        taken = self._inputs_and_params(found, extend_lines)
        return None if taken is None else (taken[0], taken[1], [])

    def _inputs_and_params(
        self, found: Sequence[Found], extend_lines: bool
    ) -> Optional[Tuple[List[Any], Dict[str, Any]]]:
        inputs: List[Any] = []
        params: Dict[str, Any] = {}
        for position, (figure, kind) in enumerate(found):
            parts = self._parts(figure, kind)
            if parts is None:
                return None
            inputs.extend(parts)
            if extend_lines and kind in LINE_KINDS:
                params["extended"] = [*params.get("extended", []), position]
            if kind in FUNCTION_KINDS:
                params["x_range"] = self._followed_range()
        return inputs, params

    @staticmethod
    def _parts(figure: Any, kind: str) -> Optional[List[Any]]:
        """An object as a construction takes it: a line by its points; None for a curve that no point follows."""
        if kind == "segment":
            return [figure.point1, figure.point2]
        if kind == "vector":
            return [figure.origin, figure.tip]
        return [figure] if figure.get_class_name() in FOLLOWED_FIGURES else None

    def _followed_range(self) -> List[float]:
        """Where a function without bounds is searched for a followed point: a view wider to both sides."""
        mapper = self.canvas.coordinate_mapper
        left, right = float(mapper.get_visible_left_bound()), float(mapper.get_visible_right_bound())
        return [2 * left - right, 2 * right - left]


def _joined(ranges: Sequence[Sequence[float]]) -> List[float]:
    """The range for the views of all of these ranges together, each of which is a view and its width to both sides."""
    left = min((2 * low + high) / 3 for low, high in ranges)
    right = max((low + 2 * high) / 3 for low, high in ranges)
    return [2 * left - right, 2 * right - left]
