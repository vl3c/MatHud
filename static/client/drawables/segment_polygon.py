"""
MatHud Segment Polygon Base Class

What the polygons that keep their vertices in loop order share: Quadrilateral, Rectangle and
the polygons with five sides or more. Subclasses set _segments and _points in their constructor.

Dependencies:
    - drawables.polygon: Base polygon behaviors
"""

from __future__ import annotations

from typing import Any, Dict, List

from drawables.point import Point
from drawables.polygon import Polygon
from drawables.segment import Segment


class SegmentPolygon(Polygon):
    """Base class for polygons made of a list of segments and their ordered vertices."""

    _segments: List[Segment]
    _points: List[Point]

    def get_vertices(self) -> List[Point]:
        return list(self._points)

    def get_segments(self) -> List[Segment]:
        return list(self._segments)

    def is_irregular(self) -> bool:
        return bool(self.get_type_flags().get("irregular", False))

    def get_state(self) -> Dict[str, Any]:
        """The vertex names in cyclic order (older saves stored a rectangle's sorted by name)."""
        state: Dict[str, Any] = {
            "name": self.name,
            "args": {f"p{index + 1}": point.name for index, point in enumerate(self._points)},
            "types": self.get_type_names(),
        }
        self._add_color_to_state(state)
        return state
