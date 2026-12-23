"""Angles along arcs and the points sampled on circular and elliptical arcs."""

from __future__ import annotations

import math
from typing import List, Tuple, Union

Number = Union[int, float]


def normalize_angle(angle: float) -> float:
    tau = 2 * math.pi
    return float(angle % tau)


def arc_angle_sequence(
    start_angle: float,
    end_angle: float,
    num_samples: int,
    *,
    clockwise: bool = False,
) -> List[float]:
    """
    Generate a sequence of angles along an arc including both endpoints.
    """
    if num_samples < 2:
        num_samples = 2

    start = normalize_angle(start_angle)
    end = normalize_angle(end_angle)
    tau = 2 * math.pi

    if clockwise:
        span = (start - end) % tau
        direction = -1.0
    else:
        span = (end - start) % tau
        direction = 1.0

    if span == 0.0:
        span = tau

    step = span / (num_samples - 1)
    angles: List[float] = []
    for idx in range(num_samples):
        angle = start + direction * step * idx
        angles.append(normalize_angle(angle))
    angles[-1] = end
    return angles


def sample_circle_arc(
    cx: Number,
    cy: Number,
    radius: Number,
    start_angle: Number,
    end_angle: Number,
    *,
    num_samples: int = 64,
    clockwise: bool = False,
) -> List[Tuple[float, float]]:
    """
    Sample points along a circular arc.
    """
    r = float(radius)
    if r <= 0:
        return []
    angles = arc_angle_sequence(float(start_angle), float(end_angle), num_samples, clockwise=clockwise)
    points: List[Tuple[float, float]] = []
    for angle in angles:
        points.append(
            (
                float(cx) + r * math.cos(angle),
                float(cy) + r * math.sin(angle),
            )
        )
    return points


def sample_ellipse_arc(
    cx: Number,
    cy: Number,
    radius_x: Number,
    radius_y: Number,
    start_angle: Number,
    end_angle: Number,
    *,
    rotation_degrees: Number = 0.0,
    num_samples: int = 64,
    clockwise: bool = False,
) -> List[Tuple[float, float]]:
    """
    Sample points along an elliptical arc (respecting rotation).
    The start and end angles are parameter angles before ellipse rotation.
    """
    rx = float(radius_x)
    ry = float(radius_y)
    if rx <= 0 or ry <= 0:
        return []

    rot_rad = math.radians(float(rotation_degrees))
    cos_r = math.cos(rot_rad)
    sin_r = math.sin(rot_rad)
    angles = arc_angle_sequence(float(start_angle), float(end_angle), num_samples, clockwise=clockwise)
    points: List[Tuple[float, float]] = []
    for angle in angles:
        local_x = rx * math.cos(angle)
        local_y = ry * math.sin(angle)
        world_x = local_x * cos_r - local_y * sin_r + float(cx)
        world_y = local_x * sin_r + local_y * cos_r + float(cy)
        points.append((world_x, world_y))
    return points
