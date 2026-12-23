"""
MatHud Decagon Geometric Object

Represents a ten-sided polygon composed of ten connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Decagon(ManySidedPolygon):
    """Represents a ten-sided polygon with regular/irregular metadata."""

    SIDES = 10
    TYPE_LABEL = "decagon"

    def get_class_name(self) -> str:
        return "Decagon"
