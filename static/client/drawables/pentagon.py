"""
MatHud Pentagon Geometric Object

Represents a five-sided polygon composed of five connected segments.

Dependencies:
    - drawables.many_sided_polygon: Loop checks, state, colour and type flags
"""

from __future__ import annotations

from drawables.many_sided_polygon import ManySidedPolygon


class Pentagon(ManySidedPolygon):
    """Represents a five-sided polygon with regular/irregular metadata."""

    SIDES = 5
    TYPE_LABEL = "pentagon"

    def get_class_name(self) -> str:
        return "Pentagon"
