"""The angle three points form."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

from utils.geometry.points import EPSILON

Number = Union[int, float]


def calculate_angle_degrees(
    vertex_coords: Sequence[Number],
    arm1_coords: Sequence[Number],
    arm2_coords: Sequence[Number],
) -> Optional[float]:
    """
    Calculates the angle in degrees formed by three points: vertex, point on arm1, point on arm2.
    The angle is measured counter-clockwise from the vector (vertex -> arm1) to (vertex -> arm2).
    Returns the angle in the range [0, 360) degrees, or None if calculation is not possible.

    Args:
        vertex_coords (tuple): (x, y) coordinates of the vertex.
        arm1_coords (tuple): (x, y) coordinates of a point on the first arm.
        arm2_coords (tuple): (x, y) coordinates of a point on the second arm.
    """
    if not are_points_valid_for_angle_geometry(vertex_coords, arm1_coords, arm2_coords):
        return None

    vx, vy = vertex_coords
    p1x, p1y = arm1_coords
    p2x, p2y = arm2_coords

    # Vector from vertex to arm1_point
    v1x = p1x - vx
    v1y = p1y - vy
    # Vector from vertex to arm2_point
    v2x = p2x - vx
    v2y = p2y - vy

    # Angle of v1 and v2 with respect to positive x-axis
    angle1_rad = math.atan2(v1y, v1x)
    angle2_rad = math.atan2(v2y, v2x)

    # Angle difference in radians
    angle_rad = angle2_rad - angle1_rad

    # Normalize to be between -pi and pi (though atan2 typically gives this range for each angle)
    # The difference, however, might be outside. Normalizing the *difference* is key.
    if angle_rad > math.pi:
        angle_rad -= 2 * math.pi
    elif angle_rad < -math.pi:
        angle_rad += 2 * math.pi

    # Convert to degrees and normalize to [0, 360)
    angle_degrees = math.degrees(angle_rad)
    if angle_degrees < 0:
        angle_degrees += 360

    return angle_degrees


def are_points_valid_for_angle_geometry(
    vertex_coords: Sequence[Number],
    arm1_coords: Sequence[Number],
    arm2_coords: Sequence[Number],
) -> bool:
    """
    Checks if three points can form a geometrically valid, non-degenerate angle.
    Specifically, arm points must be distinct from the vertex and from each other.

    Args:
        vertex_coords (tuple): (x, y) coordinates of the vertex.
        arm1_coords (tuple): (x, y) coordinates of a point on the first arm.
        arm2_coords (tuple): (x, y) coordinates of a point on the second arm.

    Returns:
        bool: True if the points form a valid angle geometry, False otherwise.
    """
    vx, vy = vertex_coords
    p1x, p1y = arm1_coords
    p2x, p2y = arm2_coords

    # Check if arm1_point is coincident with vertex_point (zero length arm1)
    if abs(p1x - vx) < EPSILON and abs(p1y - vy) < EPSILON:
        return False

    # Check if arm2_point is coincident with vertex_point (zero length arm2)
    if abs(p2x - vx) < EPSILON and abs(p2y - vy) < EPSILON:
        return False

    # Check if arm1_point is coincident with arm2_point (overlapping arms)
    if abs(p1x - p2x) < EPSILON and abs(p1y - p2y) < EPSILON:
        return False

    return True
