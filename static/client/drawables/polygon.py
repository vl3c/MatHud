"""
MatHud Polygon Base Class

Abstract base class for polygonal shapes that support rotation around their geometric center.
Provides common rotation functionality for triangles, rectangles, and other multi-vertex shapes.

Key Features:
    - Center point calculation from vertex coordinates
    - Point rotation around arbitrary center using rotation matrices
    - Abstract vertex management interface
    - Mathematical coordinate preservation during transformations

Rotation Mathematics:
    - Uses standard 2D rotation matrix: [cos θ -sin θ; sin θ cos θ]
    - Rotates around calculated geometric center of shape
    - Preserves original mathematical coordinates during transformation

Dependencies:
    - drawables.drawable: Base class interface
    - math: Trigonometric functions for rotation calculations
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

from drawables.drawable import Drawable
from drawables.point import Point
from utils.geometry.geometry_utils import GeometryUtils


class Polygon(Drawable):
    """Abstract base class for polygons that can be rotated around their geometric center.

    Provides rotation capabilities for multi-vertex shapes using center-based rotation
    with mathematical coordinate transformations.

    Subclasses must implement:
        get_vertices(): Returns set of vertex Point objects for the polygon
    """

    def _get_shape_center(self, points: Set[Point]) -> Tuple[float, float]:
        """Calculate center point of a shape given its vertices"""
        x_coords: list[float] = [p.x for p in points]
        y_coords: list[float] = [p.y for p in points]
        return (sum(x_coords) / len(x_coords), sum(y_coords) / len(y_coords))

    def _rotate_point_around_center(self, point: Point, center_x: float, center_y: float, angle_rad: float) -> None:
        """Rotate a single point around a center by given angle in radians"""
        dx: float = point.x - center_x
        dy: float = point.y - center_y

        point.x = center_x + (dx * math.cos(angle_rad) - dy * math.sin(angle_rad))
        point.y = center_y + (dx * math.sin(angle_rad) + dy * math.cos(angle_rad))

    def get_vertices(self) -> Set[Point]:
        """Abstract method to be implemented by subclasses to return their vertices"""
        raise NotImplementedError("Subclasses must implement get_vertices()")

    def translate(self, x_offset: float, y_offset: float) -> None:
        """Translate polygon vertices by the provided offsets."""
        points = list(self.get_vertices())
        for point in points:
            point.translate(x_offset, y_offset)

    def reflect(self, axis: str, a: float = 0, b: float = 0, c: float = 0) -> None:
        """Reflect all polygon vertices across the specified axis."""
        for point in self.get_vertices():
            point.reflect(axis, a, b, c)

    def scale(self, sx: float, sy: float, cx: float, cy: float) -> None:
        """Scale all polygon vertices relative to center (cx, cy)."""
        for point in self.get_vertices():
            point.scale(sx, sy, cx, cy)

    def shear(self, axis: str, factor: float, cx: float, cy: float) -> None:
        """Shear all polygon vertices relative to center (cx, cy)."""
        for point in self.get_vertices():
            point.shear(axis, factor, cx, cy)

    def rotate_around(self, angle_deg: float, cx: float, cy: float) -> None:
        """Rotate all polygon vertices around an arbitrary center (cx, cy)."""
        for point in self.get_vertices():
            point.rotate_around(angle_deg, cx, cy)

    def update_color(self, color: str) -> None:
        """Update the polygon and its edge colors."""
        sanitized = str(color)
        self.color = sanitized
        for segment in getattr(self, "_segments", []):
            if hasattr(segment, "update_color") and callable(getattr(segment, "update_color")):
                segment.update_color(sanitized)
            else:
                segment.color = sanitized

    # ------------------------------------------------------------------
    # Type metadata
    # ------------------------------------------------------------------

    def _compute_type_flags(self) -> Dict[str, bool]:
        """Classify the current vertex positions (regular/irregular by default)."""
        return GeometryUtils.polygon_flags(getattr(self, "_points", []))

    def _type_flag_points(self) -> List[Point]:
        """The points whose positions determine the type flags."""
        return list(getattr(self, "_points", []))

    def get_type_flags(self) -> Dict[str, bool]:
        """Classification flags for the current vertex positions.

        Memoised on the vertex coordinates, so they are recomputed whenever a vertex
        moves (transforms, point moves) and never go stale. A degenerate polygon
        (overlapping vertices) has no flags.
        """
        key = tuple(coordinate for point in self._type_flag_points() for coordinate in (point.x, point.y))
        cached = getattr(self, "_type_flags_cache", None)
        if cached is not None and cached[0] == key:
            return dict(cached[1])
        try:
            flags = dict(self._compute_type_flags())
        except ValueError:
            flags = {}
        self._type_flags_cache: Tuple[Tuple[float, ...], Dict[str, bool]] = (key, flags)
        return dict(flags)

    def _set_base_type_labels(self, labels: Iterable[str]) -> None:
        sanitized: List[str] = []
        seen: Set[str] = set()
        for label in labels:
            normalized = str(label).strip().lower()
            if not normalized or normalized in seen:
                continue
            sanitized.append(normalized)
            seen.add(normalized)
        self._base_type_labels = sanitized

    def get_type_names(self) -> List[str]:
        """Return a list of active type labels for the polygon."""
        base_labels: List[str] = list(getattr(self, "_base_type_labels", []))
        flagged = [name for name, enabled in self.get_type_flags().items() if enabled]

        ordered: List[str] = []
        seen: Set[str] = set()
        for label in base_labels + flagged:
            normalized = str(label).strip().lower()
            if not normalized or normalized in seen:
                continue
            ordered.append(normalized)
            seen.add(normalized)
        return ordered

    def rotate(self, angle: float) -> Tuple[bool, Optional[str]]:
        """Rotate the polygon around its center by the given angle in degrees.
        Returns a tuple (should_proceed, message) where:
        - should_proceed is True if rotation can proceed, False if user should be asked
        - message is None or a message to show to the user"""

        # Math model no longer queries canvas; managers decide group-rotation policies

        points_to_rotate: Set[Point] = self.get_vertices()
        center_x: float
        center_y: float
        center_x, center_y = self._get_shape_center(points_to_rotate)
        angle_rad: float = math.radians(angle)

        for point in points_to_rotate:
            self._rotate_point_around_center(point, center_x, center_y, angle_rad)

        # No extra initialization needed in math-only model
        return True, None
