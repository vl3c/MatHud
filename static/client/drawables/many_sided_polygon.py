"""
MatHud Many-Sided Polygon Base Class

Shared behaviour of the polygons with five sides or more (Pentagon to Decagon and
GenericPolygon). Ensures the segments form a closed loop and exposes mutually exclusive
regular/irregular type flags.

Dependencies:
    - drawables.segment_polygon: Vertices, segments and state of a polygon made of segments
    - utils.geometry.geometry_utils: Loop checks and polygon classification
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, cast

from constants import default_color
from drawables.drawable import Drawable
from drawables.point import Point
from drawables.segment import Segment
from drawables.segment_polygon import SegmentPolygon
from utils.geometry.geometry_utils import GeometryUtils

_NUMBER_WORDS = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


class ManySidedPolygon(SegmentPolygon):
    """Base class for polygons built from a list of five or more segments.

    Subclasses set SIDES (or override _check_side_count) and TYPE_LABEL, the name the
    polygon has in its types and error messages.
    """

    SIDES = 0
    TYPE_LABEL = ""

    def __init__(self, segments: List[Segment], *, color: str = default_color) -> None:
        self._check_side_count(segments)
        ordered_points = self._ordered_vertices(segments)
        name = "".join(point.name for point in ordered_points)

        self._segments = list(segments)
        self._points = list(ordered_points)
        self._set_base_type_labels([self.TYPE_LABEL])

        super().__init__(name=name, color=color, is_renderable=False)

    def _check_side_count(self, segments: List[Segment]) -> None:
        if len(segments) != self.SIDES:
            raise ValueError(f"{self.get_class_name()} requires exactly {_NUMBER_WORDS[self.SIDES]} segments")

    def _ordered_vertices(self, segments: List[Segment]) -> List[Point]:
        """The vertices in the order of the loop the segments form."""
        if not GeometryUtils.segments_form_polygon(segments):
            raise ValueError(f"Segments do not form a closed {self.TYPE_LABEL}")
        ordered_points = GeometryUtils.order_segments_into_loop(segments)
        if ordered_points is None or len(ordered_points) != len(segments):
            raise ValueError(f"Unable to determine {self.TYPE_LABEL} vertex order")
        return cast(List[Point], ordered_points)

    def is_regular(self) -> bool:
        return bool(self.get_type_flags().get("regular", False))

    def __deepcopy__(self, memo: Dict[int, Any]) -> ManySidedPolygon:
        if id(self) in memo:
            return cast(ManySidedPolygon, memo[id(self)])
        # Copy without the constructor's checks: an undo snapshot copies whatever is on the canvas.
        new_polygon = self.__class__.__new__(self.__class__)
        memo[id(self)] = new_polygon
        new_polygon._segments = [deepcopy(segment, memo) for segment in self._segments]
        new_polygon._points = [deepcopy(point, memo) for point in self._points]
        new_polygon._base_type_labels = list(self._base_type_labels)
        Drawable.__init__(new_polygon, name=self.name, color=self.color, is_renderable=self.is_renderable)
        return new_polygon
