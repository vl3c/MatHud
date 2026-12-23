"""
MatHud Heptagon Geometric Object

Represents a seven-sided polygon composed of seven connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Heptagon(ManySidedPolygon):
    """Represents a seven-sided polygon with regular/irregular metadata."""

    SIDES = 7
    TYPE_LABEL = "heptagon"

    def get_class_name(self) -> str:
        return "Heptagon"
