"""Points on circles, their equations, tangent slopes and crossings with segments."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.geometry.arcs import normalize_angle
from utils.geometry.points import EPSILON
from utils.geometry.segments import segment_endpoints

Number = Union[int, float]
PointLike = Any
SegmentLike = Any


def project_point_onto_circle(
    point: PointLike,
    center_x: Number,
    center_y: Number,
    radius: Number,
    *,
    tolerance: Optional[float] = None,
) -> None:
    """Project a point onto the circumference of a circle defined by a center and radius.

    If the point already lies on the circle (within tolerance) nothing happens. If the point
    coincides with the center (within tolerance) a ValueError is raised since projection
    would be undefined. Otherwise, the point is moved along the ray from the center through
    the point until it lies on the circle.

    Args:
        point: Point object with mutable x and y attributes.
        center_x: Circle center x-coordinate.
        center_y: Circle center y-coordinate.
        radius: Circle radius (must be positive).
        tolerance: Optional absolute tolerance override for near-zero comparisons.
    """
    if radius is None or float(radius) <= 0:
        raise ValueError("Circle radius must be a positive number.")

    dx = float(point.x) - float(center_x)
    dy = float(point.y) - float(center_y)
    distance = math.hypot(dx, dy)

    if tolerance is not None:
        radius_tol = float(tolerance)
    else:
        radius_value = abs(float(radius))
        radius_tol = EPSILON * max(1.0, radius_value)
        radius_tol = max(radius_tol, EPSILON)

    if math.isclose(distance, float(radius), abs_tol=radius_tol):
        return

    center_tol = max(EPSILON, 1e-12)
    if distance <= center_tol:
        raise ValueError("Cannot project a point that coincides with the circle center.")

    scale = float(radius) / distance
    point.x = float(center_x) + dx * scale
    point.y = float(center_y) + dy * scale


def point_on_circle(
    point: PointLike,
    *,
    center_x: Number,
    center_y: Number,
    radius: Number,
    tolerance: Optional[float] = None,
    strict: bool = True,
) -> bool:
    """Validate that a single point lies on a circle."""
    if tolerance is not None:
        tol = float(tolerance)
    else:
        radius_value = abs(float(radius))
        tol = EPSILON * max(1.0, radius_value)
        tol = max(tol, EPSILON)
    distance = math.hypot(point.x - float(center_x), point.y - float(center_y))
    if abs(distance - float(radius)) > tol:
        if strict:
            raise ValueError(f"Point '{getattr(point, 'name', '')}' is not on the expected circle.")
        return False
    return True


def circle_segment_intersections(
    cx: Number,
    cy: Number,
    radius: Number,
    segment: SegmentLike,
    *,
    epsilon: float = 1e-9,
) -> List[Dict[str, float]]:
    """
    Compute intersection points (if any) between a circle and a segment.
    Returns a list of dicts with x, y, and angle (radians from positive x-axis),
    ordered along the segment: two points, one where the segment touches the circle,
    or none.

    Delegates to ``lines_and_circles.segment_circle_points`` (the closed form of
    find_intersections), which works relative to the circle's centre and size, so
    tiny circles and tangent segments at any scale are handled. ``epsilon`` is
    kept for compatibility and unused.
    """
    from utils.geometry.intersections.lines_and_circles import segment_circle_points

    r = float(radius)
    if r <= 0:
        return []
    x1, y1, x2, y2 = segment_endpoints(segment)
    center_x, center_y = float(cx), float(cy)
    intersections: List[Dict[str, float]] = []
    for ix, iy in segment_circle_points((x1, y1), (x2, y2), (center_x, center_y), r):
        angle = math.atan2(iy - center_y, ix - center_x)
        intersections.append({"x": ix, "y": iy, "angle": normalize_angle(angle)})
    return intersections


def get_circle_formula(x: Number, y: Number, r: Number) -> str:
    # Return the algebraic expression
    return f"(x - {x})**2 + (y - {y})**2 = {r}**2"


def circle_tangent_slope_at_angle(
    center_x: float,
    center_y: float,
    radius: float,
    angle: float,
) -> Tuple[Tuple[float, float], Optional[float]]:
    """
    Calculate the tangent slope at a point on a circle specified by angle.

    Args:
        center_x: X-coordinate of circle center
        center_y: Y-coordinate of circle center
        radius: Circle radius
        angle: Angle in radians from positive x-axis

    Returns:
        Tuple of (tangent_point, slope) where tangent_point is (x, y)
        and slope is None for vertical tangent
    """
    # Point on circle
    px = center_x + radius * math.cos(angle)
    py = center_y + radius * math.sin(angle)

    # Tangent is perpendicular to radius
    # Radius direction: (cos(angle), sin(angle))
    # Tangent direction: (-sin(angle), cos(angle))
    # Slope = dy/dx = cos(angle) / (-sin(angle)) = -cos(angle)/sin(angle)

    sin_a = math.sin(angle)
    cos_a = math.cos(angle)

    if abs(sin_a) < EPSILON:
        # sin(angle) ≈ 0 means angle ≈ 0 or π, tangent is vertical
        slope: Optional[float] = None
    else:
        slope = -cos_a / sin_a

    return (px, py), slope
