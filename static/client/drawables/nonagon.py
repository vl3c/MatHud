"""
MatHud Nonagon Geometric Object

Represents a nine-sided polygon composed of nine connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Nonagon(ManySidedPolygon):
    """Represents a nine-sided polygon with regular/irregular metadata."""

    SIDES = 9
    TYPE_LABEL = "nonagon"

    def get_class_name(self) -> str:
        return "Nonagon"
