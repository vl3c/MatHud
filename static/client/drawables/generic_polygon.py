"""
MatHud GenericPolygon Geometric Object

Represents a polygon with 11 or more sides composed of connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from typing import List

from drawables.many_sided_polygon import ManySidedPolygon
from drawables.segment import Segment


class GenericPolygon(ManySidedPolygon):
    """Represents a polygon with 11+ sides with regular/irregular metadata."""

    MIN_SIDES = 11
    TYPE_LABEL = "polygon"

    def get_class_name(self) -> str:
        return "GenericPolygon"

    def _check_side_count(self, segments: List[Segment]) -> None:
        if len(segments) < self.MIN_SIDES:
            raise ValueError(f"GenericPolygon requires at least {self.MIN_SIDES} segments")
