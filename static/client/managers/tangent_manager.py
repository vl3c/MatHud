"""
Tangent and Normal Line Manager for MatHud

Manages the creation of tangent and normal lines to curves (functions, parametric
functions, polar functions, circles, ellipses). Lines are created as standard Segment drawables,
whose ends a construction places (utils/geometry/tangents.py, managers/construction_follower.py):
the line follows the curve, and the parameter when a slider gives it.

The manager handles different curve types:
- Function y=f(x): parameter is the x-coordinate
- ParametricFunction x(t), y(t): parameter is the t value
- PolarFunction r(θ): parameter is θ (it uses the parametric tangent of (r cos θ, r sin θ))
- Circle: parameter is the angle in radians from positive x-axis
- Ellipse: parameter is the angle in radians (parameter angle, not geometric)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from constants import default_color
from drawables.undefined import refuse_undefined
from expressions.parameter_expressions import read_definition
from managers.implicit_refusals import implicit_refusal
from utils.geometry.tangents import tangent_at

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


# Default line segment length in math units
DEFAULT_TANGENT_LENGTH = 4.0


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
                return func

        for pfunc in self.drawables.ParametricFunctions:
            if getattr(pfunc, "name", None) == curve_name:
                return pfunc

        for polar in self.drawables.PolarFunctions:
            if getattr(polar, "name", None) == curve_name:
                return polar

        for circle in self.drawables.Circles:
            if getattr(circle, "name", None) == curve_name:
                return circle

        for ellipse in self.drawables.Ellipses:
            if getattr(ellipse, "name", None) == curve_name:
                return ellipse

        return None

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
        parameter: Union[float, str],
        name: Optional[str] = None,
        length: Optional[float] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """
        Create a tangent line segment to a curve at a specified point.

        Args:
            curve_name: Name of the target curve (function, parametric, polar, circle, or ellipse)
            parameter: Location on curve (x for functions, t for parametric, θ for polar, angle for
                circle/ellipse): a number, or an expression in parameters such as "a"
            name: Optional name for the created segment
            length: Total length of tangent segment (default: 4.0 math units)
            color: Display color (default: same as curve or default_color)

        Returns:
            The created Segment drawable

        Raises:
            ValueError: If curve not found or tangent cannot be computed
        """
        return self._create_line("tangent_line", curve_name, parameter, name, length, color)

    def create_normal_line(
        self,
        curve_name: str,
        parameter: Union[float, str],
        name: Optional[str] = None,
        length: Optional[float] = None,
        color: Optional[str] = None,
    ) -> "Segment":
        """
        Create a normal line segment to a curve at a specified point.

        The normal line is perpendicular to the tangent line at the same point. The arguments and
        errors are those of create_tangent_line.
        """
        return self._create_line("normal_line", curve_name, parameter, name, length, color)

    def _create_line(
        self,
        op: str,
        curve_name: str,
        parameter: Union[float, str],
        name: Optional[str],
        length: Optional[float],
        color: Optional[str],
    ) -> "Segment":
        """A segment about the point of contact, which follows the curve from now on."""
        curve = self._get_curve(curve_name)
        if curve is None:
            raise ValueError(
                implicit_refusal(self.drawables, curve_name, "the tangent and normal tools")
                or f"Curve '{curve_name}' not found"
            )
        refuse_undefined(curve)
        definition = read_definition(parameter, "parameter")
        params: Dict[str, Any] = {
            "parameter": definition.expression or definition.value,
            "length": self._resolve_length(length),
        }
        direction = tangent_at(curve, definition.value)[1]
        if direction < (0.0, 0.0) and curve.get_class_name() in ("Circle", "Ellipse"):
            params["mirrored"] = True  # name the ends from left to right (upwards when vertical)
        return self.drawable_manager.construction_manager.construct_line(
            op, [curve], params, name, color or getattr(curve, "color", default_color)
        )
