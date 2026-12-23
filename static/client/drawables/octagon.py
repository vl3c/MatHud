"""
MatHud Octagon Geometric Object

Represents an eight-sided polygon composed of eight connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Octagon(ManySidedPolygon):
    """Represents an eight-sided polygon with regular/irregular metadata."""

    SIDES = 8
    TYPE_LABEL = "octagon"

    def get_class_name(self) -> str:
        return "Octagon"
