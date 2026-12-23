"""Equations of ellipses, their tangent slopes and crossings with segments."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.geometry.arcs import normalize_angle
from utils.geometry.points import EPSILON
from utils.geometry.segments import segment_endpoints

Number = Union[int, float]
SegmentLike = Any


def ellipse_segment_intersections(
    cx: Number,
    cy: Number,
    radius_x: Number,
    radius_y: Number,
    rotation_degrees: Number,
    segment: SegmentLike,
    *,
    epsilon: float = 1e-9,
) -> List[Dict[str, float]]:
    """
    Compute intersection points between an ellipse and a segment.
    Returns dicts with x, y, and parameter angle (radians on the ellipse).
    """
    rx = float(radius_x)
    ry = float(radius_y)
    if rx <= 0 or ry <= 0:
        return []
    rot_rad = math.radians(float(rotation_degrees))
    cos_r = math.cos(rot_rad)
    sin_r = math.sin(rot_rad)

    x1, y1, x2, y2 = segment_endpoints(segment)

    def to_local(px: float, py: float) -> Tuple[float, float]:
        tx = px - float(cx)
        ty = py - float(cy)
        local_x = tx * cos_r + ty * sin_r
        local_y = -tx * sin_r + ty * cos_r
        return local_x, local_y

    def to_world(px: float, py: float) -> Tuple[float, float]:
        world_x = px * cos_r - py * sin_r + float(cx)
        world_y = px * sin_r + py * cos_r + float(cy)
        return world_x, world_y

    lx1, ly1 = to_local(x1, y1)
    lx2, ly2 = to_local(x2, y2)

    dx = lx2 - lx1
    dy = ly2 - ly1
    a = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry)
    b = 2 * ((lx1 * dx) / (rx * rx) + (ly1 * dy) / (ry * ry))
    c = (lx1 * lx1) / (rx * rx) + (ly1 * ly1) / (ry * ry) - 1

    if abs(a) < epsilon:
        return []

    discriminant = b * b - 4 * a * c
    if discriminant < -epsilon:
        return []
    discriminant = max(discriminant, 0.0)
    sqrt_disc = math.sqrt(discriminant)

    intersections: List[Dict[str, float]] = []
    signs = [-1.0, 1.0] if sqrt_disc > epsilon else [0.0]
    for sign in signs:
        t = (-b + sign * sqrt_disc) / (2 * a)
        if t < -epsilon or t > 1 + epsilon:
            continue
        t = min(max(t, 0.0), 1.0)
        local_x = lx1 + t * dx
        local_y = ly1 + t * dy
        world_x, world_y = to_world(local_x, local_y)
        theta = math.atan2(local_y / ry, local_x / rx)
        intersections.append({"x": world_x, "y": world_y, "angle": normalize_angle(theta)})
    return intersections


def get_ellipse_formula(
    x: Number,
    y: Number,
    rx: Number,
    ry: Number,
    rotation_angle: Number = 0,
) -> str:
    """
    Get the algebraic formula for an ellipse, optionally rotated.
    Args:
        x, y: center coordinates
        rx, ry: radii in x and y directions
        rotation_angle: rotation in degrees (default 0)
    Returns:
        String representation of the ellipse formula
    """

    def fmt_num(n: Any) -> str:
        try:
            n_float = float(n)
            if n_float.is_integer():
                return str(int(n_float))
            return str(n_float).rstrip("0").rstrip(".")
        except Exception:
            return str(n)

    fx, fy, frx, fry = fmt_num(x), fmt_num(y), fmt_num(rx), fmt_num(ry)

    if rotation_angle == 0:
        # Standard ellipse formula without rotation
        return f"((x - {fx})**2)/{frx}**2 + ((y - {fy})**2)/{fry}**2 = 1"
    else:
        # Convert angle to radians
        angle_rad = math.radians(rotation_angle)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # Calculate coefficients for the rotated ellipse equation
        A = (cos_a**2 / rx**2) + (sin_a**2 / ry**2)
        B = 2 * cos_a * sin_a * (1 / rx**2 - 1 / ry**2)
        C = (sin_a**2 / rx**2) + (cos_a**2 / ry**2)

        # Format coefficients with significant digits in plain decimal notation (no exponent),
        # since fixed decimal places collapse small coefficients (large radii) to 0
        coef_scale = max(abs(A), abs(C))

        def fmt_coef(value: float) -> str:
            if not math.isfinite(value):
                return str(value)
            if abs(value) <= 1e-12 * coef_scale:  # floating-point noise, e.g. cross term at 90 degrees
                return "0"
            decimals = max(0, 9 - int(math.floor(math.log10(abs(value)))))
            text = format(value, "." + str(decimals) + "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return text

        a_str, b_str, c_str = fmt_coef(A), fmt_coef(B), fmt_coef(C)

        # Handle special cases for coefficient signs in the formula
        b_term = f"- {b_str[1:]}" if b_str.startswith("-") else f"+ {b_str}"

        return f"{a_str}*(x - {fx})**2 {b_term}*(x - {fx})*(y - {fy}) + {c_str}*(y - {fy})**2 = 1"


def ellipse_tangent_slope_at_angle(
    center_x: float,
    center_y: float,
    radius_x: float,
    radius_y: float,
    angle: float,
    rotation_degrees: float = 0.0,
) -> Tuple[Tuple[float, float], Optional[float]]:
    """
    Calculate the tangent slope at a point on an ellipse specified by parameter angle.

    Args:
        center_x: X-coordinate of ellipse center
        center_y: Y-coordinate of ellipse center
        radius_x: Horizontal radius (semi-major axis)
        radius_y: Vertical radius (semi-minor axis)
        angle: Parameter angle in radians (not geometric angle)
        rotation_degrees: Rotation of ellipse in degrees

    Returns:
        Tuple of (tangent_point, slope) where tangent_point is (x, y)
        and slope is None for vertical tangent
    """
    rot_rad = math.radians(rotation_degrees)
    cos_r = math.cos(rot_rad)
    sin_r = math.sin(rot_rad)

    # Point in local (unrotated) coordinates
    local_x = radius_x * math.cos(angle)
    local_y = radius_y * math.sin(angle)

    # Derivative in local coordinates: dx/dt = -a*sin(t), dy/dt = b*cos(t)
    local_dx = -radius_x * math.sin(angle)
    local_dy = radius_y * math.cos(angle)

    # Transform point to world coordinates
    world_x = local_x * cos_r - local_y * sin_r + center_x
    world_y = local_x * sin_r + local_y * cos_r + center_y

    # Transform tangent vector to world coordinates
    world_dx = local_dx * cos_r - local_dy * sin_r
    world_dy = local_dx * sin_r + local_dy * cos_r

    # Calculate slope
    if abs(world_dx) < EPSILON:
        slope: Optional[float] = None
    else:
        slope = world_dy / world_dx

    return (world_x, world_y), slope
