"""Distances, products and orientation of points in the plane."""

from __future__ import annotations

import math
from typing import Any, Tuple, Union

Number = Union[int, float]
PointLike = Any

# Coordinates closer than this are equal
EPSILON = 1e-9


def point_matches_coordinates(point: PointLike, x: Number, y: Number) -> bool:
    """Check if a point matches given coordinates within tolerance.

    Uses global EPSILON tolerance for floating-point comparison to handle
    precision issues in coordinate matching.

    Args:
        point: Point object with x and y attributes
        x (float): Target x-coordinate to match
        y (float): Target y-coordinate to match

    Returns:
        bool: True if point coordinates match within tolerance, False otherwise
    """
    # Check if differences are within epsilon
    px = float(point.x)
    py = float(point.y)
    x_match = abs(px - float(x)) < EPSILON
    y_match = abs(py - float(y)) < EPSILON
    return bool(x_match and y_match)


def get_2D_distance(p1: PointLike, p2: PointLike) -> float:
    """Calculate Euclidean distance between two points in 2D space.

    Uses the standard distance formula: sqrt((x2-x1)² + (y2-y1)²)

    Args:
        p1: Point object with x and y attributes
        p2: Point object with x and y attributes

    Returns:
        float: Euclidean distance between the two points
    """
    dx = p1.x - p2.x
    dy = p1.y - p2.y
    distance = math.sqrt(dx**2 + dy**2)
    return float(distance)


def get_2D_midpoint(p1: PointLike, p2: PointLike) -> Tuple[float, float]:
    """Calculate the midpoint between two points in 2D space.

    Returns the point exactly halfway between the two input points.

    Args:
        p1: Point object with x and y attributes
        p2: Point object with x and y attributes

    Returns:
        tuple: (x, y) coordinates of the midpoint
    """
    x = (p1.x + p2.x) / 2
    y = (p1.y + p2.y) / 2
    return float(x), float(y)


def cross_product(origin: PointLike, p1: PointLike, p2: PointLike) -> float:
    """Calculate the 2D cross product of two vectors from an origin point.

    Computes the z-component of the cross product of vectors (origin->p1) and (origin->p2).
    Used for orientation testing and area calculations.

    Args:
        origin: Point object representing vector origin
        p1: Point object representing end of first vector
        p2: Point object representing end of second vector

    Returns:
        float: Cross product value (positive for counter-clockwise, negative for clockwise)
    """
    result = (p1.x - origin.x) * (p2.y - origin.y) - (p2.x - origin.x) * (p1.y - origin.y)
    return float(result)


def dot_product(origin: PointLike, p1: PointLike, p2: PointLike) -> float:
    """Calculate the dot product of two vectors from an origin point.

    Computes the dot product of vectors (origin->p1) and (origin->p2).
    Used for angle calculations and orthogonality testing.

    Args:
        origin: Point object representing vector origin
        p1: Point object representing end of first vector
        p2: Point object representing end of second vector

    Returns:
        float: Dot product value
    """
    vec1 = (p1.x - origin.x, p1.y - origin.y)
    vec2 = (p2.x - origin.x, p2.y - origin.y)
    result = vec1[0] * vec2[0] + vec1[1] * vec2[1]
    return float(result)


def is_right_angle(origin: PointLike, p1: PointLike, p2: PointLike) -> bool:
    """Check if two vectors from an origin form a right angle (90 degrees).

    Uses dot product test with tolerance for floating-point precision.
    Two vectors are perpendicular if their dot product is zero.

    Args:
        origin: Point object representing vertex of the angle
        p1: Point object representing end of first vector
        p2: Point object representing end of second vector

    Returns:
        bool: True if vectors form a right angle, False otherwise
    """
    dot = dot_product(origin, p1, p2)
    # Normalize by the vector lengths so the tolerance is independent of scale
    norms = math.hypot(p1.x - origin.x, p1.y - origin.y) * math.hypot(p2.x - origin.x, p2.y - origin.y)
    if norms == 0:
        return False
    return abs(dot) / norms < 1e-9


def points_orientation(
    p1x: Number,
    p1y: Number,
    p2x: Number,
    p2y: Number,
    p3x: Number,
    p3y: Number,
) -> int:
    """Determine the orientation of three points in 2D space.

    Uses cross product to determine if three points form a clockwise,
    counter-clockwise, or collinear arrangement.

    Args:
        p1x, p1y (float): Coordinates of first point
        p2x, p2y (float): Coordinates of second point
        p3x, p3y (float): Coordinates of third point

    Returns:
        int: 0 for collinear, 1 for clockwise, 2 for counter-clockwise
    """
    # Calculate orientation of triplet (p1, p2, p3)
    val = float((p2y - p1y) * (p3x - p2x) - (p2x - p1x) * (p3y - p2y))
    if val == 0:
        return 0  # Collinear
    elif val > 0:
        return 1  # Clockwise
    else:
        return 2  # Counterclockwise


def rectangular_to_polar(x: float, y: float) -> Tuple[float, float]:
    """Convert rectangular (Cartesian) coordinates to polar coordinates.

    Args:
        x: The x-coordinate in rectangular system
        y: The y-coordinate in rectangular system

    Returns:
        Tuple of (r, theta) where r is the radius and theta is the angle in radians.
        Theta is in the range (-pi, pi].
    """
    r = math.sqrt(x * x + y * y)
    theta = math.atan2(y, x)
    return (r, theta)


def polar_to_rectangular(r: float, theta: float) -> Tuple[float, float]:
    """Convert polar coordinates to rectangular (Cartesian) coordinates.

    Args:
        r: The radius (distance from origin)
        theta: The angle in radians from the positive x-axis

    Returns:
        Tuple of (x, y) coordinates in rectangular system
    """
    x = r * math.cos(theta)
    y = r * math.sin(theta)
    return (x, y)


def perpendicular_foot(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> Tuple[float, float]:
    """Project a point onto a line defined by two points.

    Uses the vector dot-product projection formula to find the closest
    point on the line through (x1, y1)-(x2, y2) to the point (px, py).

    Args:
        px: X-coordinate of the point to project
        py: Y-coordinate of the point to project
        x1: X-coordinate of the first line point
        y1: Y-coordinate of the first line point
        x2: X-coordinate of the second line point
        y2: Y-coordinate of the second line point

    Returns:
        (foot_x, foot_y) coordinates of the perpendicular foot

    Raises:
        ValueError: If the two line points coincide (degenerate segment)
    """
    dx = x2 - x1
    dy = y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < EPSILON * EPSILON:
        raise ValueError("Degenerate segment: endpoints coincide")

    t = ((px - x1) * dx + (py - y1) * dy) / len_sq
    foot_x = x1 + t * dx
    foot_y = y1 + t * dy

    if not (math.isfinite(foot_x) and math.isfinite(foot_y)):
        raise ValueError("Perpendicular foot computation produced non-finite result")

    return foot_x, foot_y
