"""
Tangent and Normal Line Manager for MatHud

Manages the creation of tangent and normal lines to curves (functions, parametric
functions, polar functions, circles, ellipses). Lines are created as standard Segment drawables.

The manager handles different curve types:
- Function y=f(x): parameter is the x-coordinate
- ParametricFunction x(t), y(t): parameter is the t value
- PolarFunction r(θ): parameter is θ (it uses the parametric tangent of (r cos θ, r sin θ))
- Circle: parameter is the angle in radians from positive x-axis
- Ellipse: parameter is the angle in radians (parameter angle, not geometric)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from constants import default_color
from drawables.undefined import refuse_undefined
from managers.implicit_refusals import implicit_refusal
from utils.geometry.circles import circle_tangent_slope_at_angle
from utils.geometry.ellipses import ellipse_tangent_slope_at_angle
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

if TYPE_CHECKING:
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.segment_manager import SegmentManager
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from name_generator.drawable import DrawableNameGenerator
    from drawables.segment import Segment
    from drawables.function import Function
    from drawables.parametric_function import ParametricFunction
    from drawables.polar_function import PolarFunction
    from drawables.circle import Circle
    from drawables.ellipse import Ellipse

# Type alias for supported curve types
CurveType = Union["Function", "ParametricFunction", "PolarFunction", "Circle", "Ellipse"]


def _is_polar(curve: Any) -> bool:
    return bool(getattr(curve, "get_class_name", lambda: "")() == "PolarFunction")


def _curve_kind(curve: Any) -> str:
    """How messages name a parametric-style curve."""
    return "polar function" if _is_polar(curve) else "parametric function"


def _parameter_text(curve: Any, value: float) -> str:
    """The parameter at a point of the curve as messages give it: θ=... for a polar curve, else t=..."""
    return f"θ={value}" if _is_polar(curve) else f"t={value}"


# Default line segment length in math units
DEFAULT_TANGENT_LENGTH = 4.0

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


def _line_data(point: Vec, direction: Vec, length: float) -> Dict[str, Any]:
    """The point, direction, slope and endpoints of a segment centred on point."""
    half = length / 2
    (px, py), (ux, uy) = point, direction
    return {
        "point": point,
        "direction": direction,
        "slope": _slope_of(direction),
        "endpoints": ((px - ux * half, py - uy * half), (px + ux * half, py + uy * half)),
    }


class TangentManager:
    """
    Manages tangent and normal line creation for various curve types.

    Creates segment drawables representing tangent or normal lines at specified
    points on functions, parametric and polar curves, circles, and ellipses.

    Attributes:
        canvas: Reference to the parent Canvas instance
        drawables: Container for all drawable objects
        segment_manager: Manager for creating segment drawables
        name_generator: Generates unique names for segments
        dependency_manager: Tracks object dependencies
        drawable_manager: The main DrawableManager, to reach other managers
    """

    def __init__(
        self,
        canvas: "Canvas",
        drawables: "DrawablesContainer",
        segment_manager: "SegmentManager",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        """
        Initialize the TangentManager.

        Args:
            canvas: Parent Canvas instance
            drawables: Container for storing drawables
            segment_manager: Manager for creating segments
            name_generator: Generator for unique drawable names
            dependency_manager: Manager for tracking dependencies
            drawable_manager: The main DrawableManager, to reach other managers
        """
        self.canvas: "Canvas" = canvas
        self.drawables: "DrawablesContainer" = drawables
        self.segment_manager: "SegmentManager" = segment_manager
        self.name_generator: "DrawableNameGenerator" = name_generator
        self.dependency_manager: "DrawableDependencyManager" = dependency_manager
        self.drawable_manager: "DrawableManager" = drawable_manager

    def _archive_for_undo(self) -> None:
        """Archive current state before making changes for undo support."""
        undo_redo = getattr(self.canvas, "undo_redo_manager", None)
        if undo_redo:
            undo_redo.archive()

    def _get_curve(self, curve_name: str) -> Optional[CurveType]:
        """
        Retrieve a curve by name from the drawables container.

        Searches for functions, parametric and polar functions, circles, and ellipses.

        Args:
            curve_name: Name of the curve to find

        Returns:
            The curve drawable if found, None otherwise
        """
        if not curve_name:
            return None

        # Check each drawable type
        for func in self.drawables.Functions:
            if getattr(func, "name", None) == curve_name:
                return func  # type: ignore[return-value]

        for pfunc in self.drawables.ParametricFunctions:
            if getattr(pfunc, "name", None) == curve_name:
                return pfunc  # type: ignore[return-value]

        for polar in self.drawables.PolarFunctions:
            if getattr(polar, "name", None) == curve_name:
                return polar  # type: ignore[return-value]

        for circle in self.drawables.Circles:
            if getattr(circle, "name", None) == curve_name:
                return circle  # type: ignore[return-value]

        for ellipse in self.drawables.Ellipses:
            if getattr(ellipse, "name", None) == curve_name:
                return ellipse  # type: ignore[return-value]

        return None

    def _compute_tangent_data(
        self,
        curve: CurveType,
        parameter: float,
        length: float,
    ) -> Dict[str, Any]:
        """
        Compute tangent line data for a curve at a given parameter.

        Args:
            curve: The curve drawable
            parameter: x-coord (Function), t-value (Parametric), θ (Polar), or angle (Circle/Ellipse)
            length: Desired length of the tangent line segment

        Returns:
            Dict with keys: 'point' (x, y), 'direction' (unit vector), 'slope' (None
            when vertical), 'endpoints' ((x1, y1), (x2, y2))

        Raises:
            ValueError: If tangent cannot be computed
        """
        class_name = curve.get_class_name()

        if class_name == "Function":
            return self._compute_function_tangent(curve, parameter, length)  # type: ignore[arg-type]
        elif class_name in ("ParametricFunction", "PolarFunction"):
            return self._compute_parametric_tangent(curve, parameter, length)  # type: ignore[arg-type]
        elif class_name == "Circle":
            return self._compute_circle_tangent(curve, parameter, length)  # type: ignore[arg-type]
        elif class_name == "Ellipse":
            return self._compute_ellipse_tangent(curve, parameter, length)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unsupported curve type: {class_name}")

    def _compute_function_tangent(
        self,
        func: "Function",
        x: float,
        length: float,
    ) -> Dict[str, Any]:
        """Compute tangent data for y=f(x) at x-coordinate."""
        # Evaluate function at x
        try:
            y = func.function(x)
        except Exception as e:
            raise ValueError(f"Cannot evaluate function at x={x}: {e}")

        if not isinstance(y, (int, float)):
            raise ValueError(f"Function returns non-numeric value at x={x}")
        y = float(y)
        if math.isnan(y):
            raise ValueError(f"Function is undefined at x={x}")
        asymptote = self._vertical_asymptote_within(func, x, 2 * _DERIVATIVE_STEP)
        if asymptote is not None:
            raise ValueError(
                f"Function '{func.name}' has a vertical asymptote at x={asymptote}; there is no tangent at x={x}"
            )
        if not math.isfinite(y):
            raise ValueError(f"Function '{func.name}' is infinite at x={x}; there is no tangent there")
        if abs(y) > MAX_TANGENT_MAGNITUDE:
            raise ValueError(
                f"The tangent to '{func.name}' at x={x} is too large to draw here: f(x) = {y} exceeds "
                f"{MAX_TANGENT_MAGNITUDE:g} in magnitude"
            )

        # Compute derivative numerically
        slope = numerical_derivative_at(func.function, x)
        if slope is None or not math.isfinite(slope):
            raise ValueError(f"The derivative of '{func.name}' at x={x} is not finite; there is no tangent there")
        nearby_asymptote = self._vertical_asymptote_within(func, x, _NEAR_ASYMPTOTE)
        if nearby_asymptote is not None and abs(slope) > MAX_TANGENT_MAGNITUDE:
            raise ValueError(
                f"The tangent to '{func.name}' at x={x} is too steep to draw here: its slope is about {slope:.3g}, "
                f"above {MAX_TANGENT_MAGNITUDE:g}, next to the vertical asymptote at x={nearby_asymptote}"
            )

        shape = graph_shape(func.function, x)
        _refuse_corner_or_jump(f"Function '{func.name}'", f"x={x}", shape, _side_slopes(shape))
        return _line_data((x, y), shape.cusp_direction or _direction_from_slope(slope), length)

    @staticmethod
    def _vertical_asymptote_within(func: "Function", x: float, relative_distance: float) -> Optional[float]:
        """Return a listed vertical asymptote within relative_distance * max(1, |x|) of x, if any."""
        window = relative_distance * max(1.0, abs(x))
        for asymptote in getattr(func, "vertical_asymptotes", None) or []:
            if abs(asymptote - x) <= window:
                return float(asymptote)
        return None

    def _compute_parametric_tangent(
        self,
        pfunc: "ParametricFunction",
        t: float,
        length: float,
    ) -> Dict[str, Any]:
        """Compute tangent data for a parametric (or polar) curve at parameter t (θ for a polar curve)."""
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

        direction = self._parametric_direction(pfunc, t, (x, y), (dx_dt, dy_dt))
        return _line_data((x, y), direction, length)

    @staticmethod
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

    def _compute_circle_tangent(
        self,
        circle: "Circle",
        angle: float,
        length: float,
    ) -> Dict[str, Any]:
        """Compute tangent data for circle at given angle."""
        point, slope = circle_tangent_slope_at_angle(
            circle.center.x,
            circle.center.y,
            circle.radius,
            angle,
        )
        return _line_data(point, _direction_from_slope(slope), length)

    def _compute_ellipse_tangent(
        self,
        ellipse: "Ellipse",
        angle: float,
        length: float,
    ) -> Dict[str, Any]:
        """Compute tangent data for ellipse at given parameter angle."""
        point, slope = ellipse_tangent_slope_at_angle(
            ellipse.center.x,
            ellipse.center.y,
            ellipse.radius_x,
            ellipse.radius_y,
            angle,
            ellipse.rotation_angle,
        )
        return _line_data(point, _direction_from_slope(slope), length)

    def _compute_normal_data(
        self,
        curve: CurveType,
        parameter: float,
        length: float,
    ) -> Dict[str, Any]:
        """
        Compute normal line data for a curve at a given parameter.

        The normal line is perpendicular to the tangent line.

        Args:
            curve: The curve drawable
            parameter: x-coord (Function), t-value (Parametric), θ (Polar), or angle (Circle/Ellipse)
            length: Desired length of the normal line segment

        Returns:
            Dict with keys: 'point' (x, y), 'direction' (unit vector), 'slope' (None
            when vertical), 'endpoints' ((x1, y1), (x2, y2))
        """
        tangent_data = self._compute_tangent_data(curve, parameter, length)
        ux, uy = tangent_data["direction"]
        return _line_data(tangent_data["point"], (-uy, ux), length)

    @staticmethod
    def _resolve_length(length: Optional[float]) -> float:
        """The requested segment length, or the default; it must be a positive number."""
        if length is None:
            return DEFAULT_TANGENT_LENGTH
        value = float(length)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"length must be a positive number, got {length}")
        return value

    def create_tangent_line(
        self,
        curve_name: str,
        parameter: float,
        name: Optional[str] = None,
        length: Optional[float] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """
        Create a tangent line segment to a curve at a specified point.

        Args:
            curve_name: Name of the target curve (function, parametric, polar, circle, or ellipse)
            parameter: Location on curve (x for functions, t for parametric, θ for polar, angle for circle/ellipse)
            name: Optional name for the created segment
            length: Total length of tangent segment (default: 4.0 math units)
            color: Display color (default: same as curve or default_color)

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If curve not found or tangent cannot be computed
        """
        # Get the curve
        curve = self._get_curve(curve_name)
        if curve is None:
            raise ValueError(
                implicit_refusal(self.drawables, curve_name, "the tangent and normal tools")
                or f"Curve '{curve_name}' not found"
            )
        refuse_undefined(curve)

        # Set defaults
        length = self._resolve_length(length)
        if color is None:
            color = getattr(curve, "color", default_color)

        # Compute tangent data
        tangent_data = self._compute_tangent_data(curve, parameter, length)

        # Extract endpoints
        (x1, y1), (x2, y2) = tangent_data["endpoints"]

        # Archive for undo before creating segment
        self._archive_for_undo()

        # Create the segment using segment manager
        segment = self.segment_manager.create_segment(
            x1,
            y1,
            x2,
            y2,
            name=name or "",
            color=color,
            extra_graphics=True,
        )

        return segment

    def create_normal_line(
        self,
        curve_name: str,
        parameter: float,
        name: Optional[str] = None,
        length: Optional[float] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """
        Create a normal line segment to a curve at a specified point.

        The normal line is perpendicular to the tangent line at the same point.

        Args:
            curve_name: Name of the target curve (function, parametric, polar, circle, or ellipse)
            parameter: Location on curve (x for functions, t for parametric, θ for polar, angle for circle/ellipse)
            name: Optional name for the created segment
            length: Total length of normal segment (default: 4.0 math units)
            color: Display color (default: same as curve or default_color)

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If curve not found or normal cannot be computed
        """
        # Get the curve
        curve = self._get_curve(curve_name)
        if curve is None:
            raise ValueError(
                implicit_refusal(self.drawables, curve_name, "the tangent and normal tools")
                or f"Curve '{curve_name}' not found"
            )
        refuse_undefined(curve)

        # Set defaults
        length = self._resolve_length(length)
        if color is None:
            color = getattr(curve, "color", default_color)

        # Compute normal data
        normal_data = self._compute_normal_data(curve, parameter, length)

        # Extract endpoints
        (x1, y1), (x2, y2) = normal_data["endpoints"]

        # Archive for undo before creating segment
        self._archive_for_undo()

        # Create the segment using segment manager
        segment = self.segment_manager.create_segment(
            x1,
            y1,
            x2,
            y2,
            name=name or "",
            color=color,
            extra_graphics=True,
        )

        return segment
