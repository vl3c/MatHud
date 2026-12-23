"""Where the tangent to a curve touches it, and which way it runs.

``tangent_at(curve, parameter)`` answers for the drawables that have tangents: a function y = f(x)
(the parameter is x), a parametric curve (t), a polar curve r(θ) (θ, using the parametric tangent
of (r cos θ, r sin θ)), a circle (the angle from the positive x-axis) and an ellipse (its
parametric angle in its own rotated frame). It only reads their math: no browser imports.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from utils.calculus.derivatives import numerical_derivative_at
from utils.calculus.local_shape import (
    CORNER,
    JUMP,
    LocalShape,
    Vec,
    graph_shape,
    local_shape,
    turns_where_velocity_vanishes,
    unit_vector,
)
from utils.geometry.circles import circle_tangent_slope_at_angle
from utils.geometry.ellipses import ellipse_tangent_slope_at_angle

if TYPE_CHECKING:
    from drawables.circle import Circle
    from drawables.ellipse import Ellipse
    from drawables.function import Function
    from drawables.parametric_function import ParametricFunction

# The point where a tangent touches the curve, and the unit direction it runs in
Contact = Tuple[Vec, Vec]

# The drawables that have tangents, and what their parameter is called
TANGENT_CURVES = {
    "Function": "x",
    "ParametricFunction": "t",
    "PolarFunction": "θ",
    "Circle": "angle",
    "Ellipse": "angle",
}

# Largest |f(x)| a function tangent accepts, and the largest |f'(x)| it accepts near a
# vertical asymptote; beyond them the tangent is too large or too steep to draw
MAX_TANGENT_MAGNITUDE = 1e12

# Step of numerical_derivative_at (relative to max(1, |x|)); a listed vertical
# asymptote within two steps of x means there is no tangent at x
_DERIVATIVE_STEP = 1e-7

# Distance (relative to max(1, |x|)) from a listed vertical asymptote within which the
# slope limit applies: there the numerical derivative loses accuracy as the slope grows
_NEAR_ASYMPTOTE = 1e-3

# Parameter step (relative to max(1, |t|)) of the secants that give a parametric curve's
# direction where its velocity vanishes (a cusp, or t^3 at t = 0)
_SECANT_STEP = 1e-4

# Below this ratio of |velocity| * step to the secant length, the velocity has vanished
# and the secants decide the tangent direction
_VANISHING_VELOCITY_RATIO = 1e-2


def tangent_at(curve: Any, parameter: float) -> Contact:
    """The point of the curve at the parameter, and the unit direction of its tangent there.

    The direction is the one in which the parameter grows, so that it turns steadily while the
    parameter runs along the curve.

    Raises:
        ValueError: If there is no tangent there (a corner, a jump, an asymptote, ...)
    """
    class_name = curve.get_class_name()
    if class_name == "Function":
        return _function_tangent(curve, parameter)
    if class_name in ("ParametricFunction", "PolarFunction"):
        return _parametric_tangent(curve, parameter)
    if class_name == "Circle":
        return _circle_tangent(curve, parameter)
    if class_name == "Ellipse":
        return _ellipse_tangent(curve, parameter)
    raise ValueError(f"Unsupported curve type: {class_name}")


def parameter_of_contact(curve: Any, contact: Vec) -> Optional[float]:
    """The parameter where a tangent touching the curve at this point has it; None for a curve in t or θ."""
    class_name = curve.get_class_name()
    if class_name == "Function":
        return float(contact[0])
    if class_name not in ("Circle", "Ellipse"):
        return None
    dx, dy = contact[0] - curve.center.x, contact[1] - curve.center.y
    if class_name == "Circle":
        return math.atan2(dy, dx)
    rotation = math.radians(curve.rotation_angle)
    u = (math.cos(rotation) * dx + math.sin(rotation) * dy) / curve.radius_x
    v = (-math.sin(rotation) * dx + math.cos(rotation) * dy) / curve.radius_y
    return math.atan2(v, u)


def _is_polar(curve: Any) -> bool:
    return bool(getattr(curve, "get_class_name", lambda: "")() == "PolarFunction")


def _curve_kind(curve: Any) -> str:
    """How messages name a parametric-style curve."""
    return "polar function" if _is_polar(curve) else "parametric function"


def _parameter_text(curve: Any, value: float) -> str:
    """The parameter at a point of the curve as messages give it: θ=... for a polar curve, else t=..."""
    return f"θ={value:.10g}" if _is_polar(curve) else f"t={value:.10g}"


def _direction_from_slope(slope: Optional[float]) -> Vec:
    """Unit direction of a line with this slope (None for vertical)."""
    if slope is None:
        return 0.0, 1.0
    direction = unit_vector((1.0, slope))
    return direction if direction is not None else (0.0, 1.0)


def _slope_of(direction: Vec) -> Optional[float]:
    """Slope of a line along this direction, or None when it is vertical."""
    return None if direction[0] == 0.0 else direction[1] / direction[0]


def _side_slopes(shape: LocalShape) -> str:
    """The slopes to both sides of a graph's corner as messages give them."""
    slopes = [None if direction is None else _slope_of(direction) for direction in (shape.before, shape.after)]
    if slopes[0] is None or slopes[1] is None:
        return ""
    return f" (slope {round(slopes[0], 4) + 0.0:g} before it, {round(slopes[1], 4) + 0.0:g} after it)"


def _refuse_corner_or_jump(what: str, where: str, shape: LocalShape, details: str = "") -> None:
    """Raise when the curve has no tangent because it turns or breaks at the point.

    Raises:
        ValueError: At a corner or a jump
    """
    if shape.kind == JUMP:
        raise ValueError(f"{what} breaks at {where} (a jump or a pole); there is no tangent or normal there")
    if shape.kind == CORNER:
        raise ValueError(f"{what} has a corner at {where}{details}; there is no tangent or normal there")


def _function_tangent(func: "Function", x: float) -> Contact:
    """The tangent to y = f(x) at x."""
    # Evaluate function at x
    try:
        y = func.function(x)
    except Exception as e:
        raise ValueError(f"Cannot evaluate function at x={x:.10g}: {e}")

    if not isinstance(y, (int, float)):
        raise ValueError(f"Function returns non-numeric value at x={x:.10g}")
    y = float(y)
    if math.isnan(y):
        raise ValueError(f"Function is undefined at x={x:.10g}")
    asymptote = _vertical_asymptote_within(func, x, 2 * _DERIVATIVE_STEP)
    if asymptote is not None:
        raise ValueError(
            f"Function '{func.name}' has a vertical asymptote at x={asymptote:.10g}; there is no tangent at x={x:.10g}"
        )
    if not math.isfinite(y):
        raise ValueError(f"Function '{func.name}' is infinite at x={x:.10g}; there is no tangent there")
    if abs(y) > MAX_TANGENT_MAGNITUDE:
        raise ValueError(
            f"The tangent to '{func.name}' at x={x:.10g} is too large to draw here: f(x) = {y:.10g} exceeds "
            f"{MAX_TANGENT_MAGNITUDE:g} in magnitude"
        )

    # Compute derivative numerically
    slope = numerical_derivative_at(func.function, x)
    if slope is None or not math.isfinite(slope):
        raise ValueError(f"The derivative of '{func.name}' at x={x:.10g} is not finite; there is no tangent there")
    nearby_asymptote = _vertical_asymptote_within(func, x, _NEAR_ASYMPTOTE)
    if nearby_asymptote is not None and abs(slope) > MAX_TANGENT_MAGNITUDE:
        raise ValueError(
            f"The tangent to '{func.name}' at x={x:.10g} is too steep to draw here: its slope is about {slope:.3g}, "
            f"above {MAX_TANGENT_MAGNITUDE:g}, next to the vertical asymptote at x={nearby_asymptote:.10g}"
        )

    shape = graph_shape(func.function, x)
    _refuse_corner_or_jump(f"Function '{func.name}'", f"x={x:.10g}", shape, _side_slopes(shape))
    return (x, y), shape.cusp_direction or _direction_from_slope(slope)


def _vertical_asymptote_within(func: "Function", x: float, relative_distance: float) -> Optional[float]:
    """Return a listed vertical asymptote within relative_distance * max(1, |x|) of x, if any."""
    window = relative_distance * max(1.0, abs(x))
    for asymptote in getattr(func, "vertical_asymptotes", None) or []:
        if abs(asymptote - x) <= window:
            return float(asymptote)
    return None


def _parametric_tangent(pfunc: "ParametricFunction", t: float) -> Contact:
    """The tangent to a parametric (or polar) curve at parameter t (θ for a polar curve)."""
    try:
        point = pfunc.evaluate(t)
    except Exception as e:
        raise ValueError(f"Cannot evaluate {_curve_kind(pfunc)} at {_parameter_text(pfunc, t)}: {e}")

    x, y = float(point[0]), float(point[1])

    # Compute derivatives dx/dt and dy/dt numerically
    dx_dt = numerical_derivative_at(pfunc.evaluate_x, t)
    dy_dt = numerical_derivative_at(pfunc.evaluate_y, t)

    if dx_dt is None or dy_dt is None:
        raise ValueError(f"Cannot compute derivatives at {_parameter_text(pfunc, t)}")

    return (x, y), _parametric_direction(pfunc, t, (x, y), (dx_dt, dy_dt))


def _parametric_direction(pfunc: "ParametricFunction", t: float, point: Vec, velocity: Vec) -> Vec:
    """Unit tangent direction of a parametric curve at t.

    The velocity gives it, at any scale, unless it vanishes compared with how far the
    curve moves over a short step (a cusp such as (t^2, t^3) at t = 0, or (t^3, 2t^3));
    then the secants to both sides give the limit direction.

    Raises:
        ValueError: If the curve has a corner or a jump at t, or does not move near t
            (a stationary point)
    """
    shape = local_shape(pfunc.evaluate, t)
    _refuse_corner_or_jump(f"'{pfunc.name}'", _parameter_text(pfunc, t), shape)
    if shape.cusp_direction is not None:
        return shape.cusp_direction
    step = _SECANT_STEP * max(1.0, abs(t))
    secants: List[Vec] = []
    for neighbour in (t + step, t - step):
        try:
            nx, ny = pfunc.evaluate(neighbour)
        except Exception:
            continue
        if math.isfinite(nx) and math.isfinite(ny):
            secants.append((nx - point[0], ny - point[1]))
    reach = 0.0
    for sx, sy in secants:
        reach = max(reach, math.hypot(sx, sy))
    speed = math.hypot(velocity[0], velocity[1])
    unit_velocity = unit_vector(velocity)
    if unit_velocity is not None and speed * step >= _VANISHING_VELOCITY_RATIO * reach:
        return unit_velocity
    if turns_where_velocity_vanishes(pfunc.evaluate, t):
        raise ValueError(
            f"'{pfunc.name}' has a corner at {_parameter_text(pfunc, t)}; there is no tangent or normal there"
        )
    units = [unit for unit in (unit_vector(secant) for secant in secants) if unit is not None]
    if len(units) == 2:
        forward, backward = units
        # Opposite secants: the curve passes through; the same way: it turns back (a cusp).
        if forward[0] * backward[0] + forward[1] * backward[1] < 0:
            combined = unit_vector((forward[0] - backward[0], forward[1] - backward[1]))
        else:
            combined = unit_vector((forward[0] + backward[0], forward[1] + backward[1]))
        if combined is not None:
            return combined
    if units:
        return units[0]
    raise ValueError(
        f"'{pfunc.name}' does not move near {_parameter_text(pfunc, t)} (a stationary point), "
        "so it has no tangent direction there"
    )


def _circle_tangent(circle: "Circle", angle: float) -> Contact:
    point, slope = circle_tangent_slope_at_angle(circle.center.x, circle.center.y, circle.radius, angle)
    return point, _along(_direction_from_slope(slope), (-math.sin(angle), math.cos(angle)))


def _ellipse_tangent(ellipse: "Ellipse", angle: float) -> Contact:
    radius_x, radius_y, rotation = ellipse.radius_x, ellipse.radius_y, ellipse.rotation_angle
    point, slope = ellipse_tangent_slope_at_angle(
        ellipse.center.x, ellipse.center.y, radius_x, radius_y, angle, rotation
    )
    u, v = -radius_x * math.sin(angle), radius_y * math.cos(angle)
    cos, sin = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    return point, _along(_direction_from_slope(slope), (cos * u - sin * v, sin * u + cos * v))


def _along(direction: Vec, motion: Vec) -> Vec:
    """The direction or its opposite, whichever goes with the motion."""
    forward = direction[0] * motion[0] + direction[1] * motion[1] >= 0
    return direction if forward else (-direction[0], -direction[1])
