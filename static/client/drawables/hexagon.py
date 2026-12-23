"""
MatHud Hexagon Geometric Object

Represents a six-sided polygon composed of six connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Hexagon(ManySidedPolygon):
    """Represents a six-sided polygon with regular/irregular metadata."""

    SIDES = 6
    TYPE_LABEL = "hexagon"

    def get_class_name(self) -> str:
        return "Hexagon"
