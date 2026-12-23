"""Endpoints of segments, points on them and the equations of their lines."""

from __future__ import annotations

import math
from typing import Any, Tuple, Union

from utils.geometry.points import cross_product, point_matches_coordinates

Number = Union[int, float]
SegmentLike = Any


def segment_matches_coordinates(
    segment: SegmentLike,
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
) -> bool:
    """Check if a segment matches given endpoint coordinates in any order.

    Tests both possible orderings of endpoints since segments are undirected.
    Uses tolerance-based coordinate matching.

    Args:
        segment: Segment object with point1 and point2 attributes
        x1, y1 (float): First endpoint coordinates
        x2, y2 (float): Second endpoint coordinates

    Returns:
        bool: True if segment endpoints match coordinates (in either order), False otherwise
    """
    first_direction_match = point_matches_coordinates(segment.point1, x1, y1) and point_matches_coordinates(
        segment.point2, x2, y2
    )
    second_direction_match = point_matches_coordinates(segment.point1, x2, y2) and point_matches_coordinates(
        segment.point2, x1, y1
    )
    return bool(first_direction_match or second_direction_match)


def segment_has_end_point(segment: SegmentLike, x: Number, y: Number) -> bool:
    """Check if a segment has an endpoint at the given coordinates.

    Uses tolerance-based coordinate matching to check if either endpoint
    of the segment matches the provided coordinates.

    Args:
        segment: Segment object with point1 and point2 attributes
        x, y (float): Coordinates to check as potential endpoint

    Returns:
        bool: True if coordinates match either segment endpoint, False otherwise
    """
    return bool(point_matches_coordinates(segment.point1, x, y) or point_matches_coordinates(segment.point2, x, y))


def is_point_on_segment(
    px: Number,
    py: Number,
    sp1x: Number,
    sp1y: Number,
    sp2x: Number,
    sp2y: Number,
) -> bool:
    """Check if a point lies on a line segment between two endpoints.

    Uses bounding box check followed by adaptive collinearity test.
    Handles vertical and horizontal lines specially for better precision.

    Args:
        px, py (float): Coordinates of point to test
        sp1x, sp1y (float): Coordinates of segment first endpoint
        sp2x, sp2y (float): Coordinates of segment second endpoint

    Returns:
        bool: True if point lies on the segment, False otherwise
    """
    # Check if point is within bounding box of the segment
    if not ((min(sp1x, sp2x) <= px <= max(sp1x, sp2x)) and (min(sp1y, sp2y) <= py <= max(sp1y, sp2y))):
        return False

    # For vertical lines, check if x values match
    if abs(sp1x - sp2x) < 1e-10:
        return abs(px - sp1x) < 1e-5

    # For horizontal lines, check if y values match
    if abs(sp1y - sp2y) < 1e-10:
        return abs(py - sp1y) < 1e-5

    # Check if point is on the line defined by the segment
    # Using the cross product approach to check if three points are collinear
    from drawables.position import Position

    origin = Position(sp1x, sp1y)
    p1 = Position(sp2x, sp2y)
    p2 = Position(px, py)
    cross = cross_product(origin, p1, p2)

    # Calculate segment length for a better threshold
    segment_length = math.sqrt((sp2x - sp1x) ** 2 + (sp2y - sp1y) ** 2)

    # |cross| / length is the point's distance from the segment's line. Allow up to 0.01
    # (tolerates rounded coordinates), but scale with the segment length so tiny segments
    # are not over-matched and very long ones are not under-matched.
    distance = abs(cross) / segment_length
    threshold = max(1e-5 * segment_length, min(0.01, 1e-3 * segment_length))

    return bool(distance < threshold)


def segment_endpoints(segment: SegmentLike) -> Tuple[float, float, float, float]:
    """
    Normalize different segment representations into endpoint tuples.
    """
    if hasattr(segment, "point1") and hasattr(segment, "point2"):
        return (
            float(segment.point1.x),
            float(segment.point1.y),
            float(segment.point2.x),
            float(segment.point2.y),
        )
    if isinstance(segment, (list, tuple)) and len(segment) == 2:
        (x1, y1), (x2, y2) = segment
        return float(x1), float(y1), float(x2), float(y2)
    raise ValueError("Unsupported segment representation")


def get_line_formula(x1: Number, y1: Number, x2: Number, y2: Number) -> str:
    # Calculate the slope
    if x2 - x1 != 0:  # Avoid division by zero
        m = (y2 - y1) / (x2 - x1)
    else:
        return "x = " + str(x1)  # The line is vertical
    # Calculate the y-intercept
    b = y1 - m * x1
    # Return the algebraic expression
    if b >= 0:
        return f"y = {m} * x + {b}"
    else:
        return f"y = {m} * x - {-b}"  # Use -b to make sure the minus sign is printed correctly
