"""The rectangle test and the centres of a triangle's circles."""

from __future__ import annotations

import math
from typing import Any, List, Tuple, Union

from utils.geometry.points import EPSILON, get_2D_distance, is_right_angle

Number = Union[int, float]
PointLike = Any


def is_rectangle(
    x1: Number,
    y1: Number,
    x2: Number,
    y2: Number,
    x3: Number,
    y3: Number,
    x4: Number,
    y4: Number,
) -> bool:  # points must be in clockwise or counterclockwise order
    from drawables.position import Position

    points = [Position(x, y) for x, y in [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]]

    # Check for duplicate points with tolerance
    TOLERANCE = 1e-10
    for i, p1 in enumerate(points):
        for j, p2 in enumerate(points):
            if i != j and abs(p1.x - p2.x) < TOLERANCE and abs(p1.y - p2.y) < TOLERANCE:
                return False

    # Calculate all pairwise distances
    distances = [get_2D_distance(p1, p2) for i, p1 in enumerate(points) for j, p2 in enumerate(points) if i < j]

    # Group similar distances using a tolerance relative to their magnitude
    grouped_distances: List[List[float]] = []
    for d in distances:
        found_group = False
        for group in grouped_distances:
            if abs(group[0] - d) < 1e-9 * max(group[0], d):
                group.append(d)
                found_group = True
                break
        if not found_group:
            grouped_distances.append([d])

    # Count occurrences in each group
    distance_counts = [len(group) for group in grouped_distances]
    distance_counts.sort()

    # Check for valid rectangle patterns (2 groups with [2,4] counts for squares, or 3 groups with [2,2,2] counts for rectangles)
    if len(distance_counts) not in [2, 3]:
        return False
    if len(distance_counts) == 2 and distance_counts != [2, 4]:
        return False
    if len(distance_counts) == 3 and distance_counts != [2, 2, 2]:
        return False

    # Check for right angles with tolerance
    for i in range(4):
        vertex = points[i]
        next_point = points[(i + 1) % 4]
        prev_point = points[(i - 1) % 4]
        if not is_right_angle(vertex, next_point, prev_point):
            return False

    return True


def circumcenter(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
) -> Tuple[float, float, float]:
    """Compute the circumcenter and circumradius of a triangle.

    The circumcircle passes through all three vertices. The center is
    found using the determinant-based formula (intersection of
    perpendicular bisectors).

    Args:
        x1, y1: First vertex
        x2, y2: Second vertex
        x3, y3: Third vertex

    Returns:
        (cx, cy, radius) of the circumscribed circle

    Raises:
        ValueError: If the three points are collinear or coincident
    """
    # Translate so the first vertex is the origin to avoid precision loss far from (0, 0)
    bx, by = x2 - x1, y2 - y1
    qx, qy = x3 - x1, y3 - y1

    d = 2.0 * (bx * qy - by * qx)
    # Relative collinearity test: d (four times the area) against the longest squared side
    scale = max(bx * bx + by * by, qx * qx + qy * qy, (qx - bx) ** 2 + (qy - by) ** 2)
    if scale == 0 or abs(d) <= EPSILON * scale:
        raise ValueError("Points are collinear: circumcircle is undefined")

    sq_b = bx * bx + by * by
    sq_q = qx * qx + qy * qy

    ux = (qy * sq_b - by * sq_q) / d
    uy = (bx * sq_q - qx * sq_b) / d

    cx = x1 + ux
    cy = y1 + uy
    radius = math.hypot(ux, uy)

    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(radius)):
        raise ValueError("Circumcenter computation produced non-finite result")

    return cx, cy, radius


def incenter_and_inradius(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
) -> Tuple[float, float, float]:
    """Compute the incenter and inradius of a triangle.

    The incircle is tangent to all three sides. The incenter is the
    weighted average of the vertices, weighted by the length of the
    opposite side. The inradius is ``2 * area / perimeter``.

    Args:
        x1, y1: First vertex
        x2, y2: Second vertex
        x3, y3: Third vertex

    Returns:
        (cx, cy, radius) of the inscribed circle

    Raises:
        ValueError: If the triangle is degenerate (zero area)
    """
    # Side lengths (opposite to each vertex)
    a = math.sqrt((x2 - x3) ** 2 + (y2 - y3) ** 2)  # opposite vertex 1
    b = math.sqrt((x1 - x3) ** 2 + (y1 - y3) ** 2)  # opposite vertex 2
    c = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)  # opposite vertex 3

    perimeter = a + b + c
    if perimeter == 0:
        raise ValueError("Degenerate triangle: zero perimeter")

    # Area via cross product: 2A = |(x2-x1)(y3-y1) - (x3-x1)(y2-y1)|
    area = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2.0
    # Relative collinearity test, the one circumcenter uses: 4A against the longest squared side
    longest = max(a, b, c)
    if 4.0 * area <= EPSILON * longest * longest:
        raise ValueError("Degenerate triangle: zero area")

    # Incenter: weighted average by opposite side lengths
    cx = (a * x1 + b * x2 + c * x3) / perimeter
    cy = (a * y1 + b * y2 + c * y3) / perimeter

    # Inradius = 2 * area / perimeter
    radius = 2.0 * area / perimeter

    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(radius)):
        raise ValueError("Incenter computation produced non-finite result")

    return cx, cy, radius
