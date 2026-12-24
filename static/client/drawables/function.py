"""Function drawable for representing mathematical functions y = f(x).

This module provides the Function class for creating and rendering
mathematical function curves defined by expression strings.

Key Features:
    - Expression string parsing and evaluation
    - Automatic asymptote and discontinuity detection
    - Periodicity detection for trigonometric functions
    - Configurable domain bounds (left_bound, right_bound)
    - Explicit undefined points for removable discontinuities
    - Translation support with expression rewriting
    - Deep copy support for undo/redo
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from expressions import compiled_expression
from expressions.compiled_expression import substitute_variable
from constants import default_color, default_point_size
from drawables.drawable import Drawable
from expressions.expression_validator import ExpressionValidator
from utils.calculus.asymptotes import calculate_asymptotes_and_discontinuities, calculate_corner_points
from utils.calculus.periodicity import detect_function_periodicity
from utils.data.column_values import DataSource


class Function(Drawable):
    """A mathematical function y = f(x) defined by an expression string.

    Parses the expression at construction and provides evaluation,
    asymptote detection, and periodicity analysis.

    Attributes:
        function_string: The mathematical expression string (e.g., "sin(x)").
        step: Sampling step size for rendering.
        left_bound: Optional left x boundary for rendering domain.
        right_bound: Optional right x boundary for rendering domain.
        vertical_asymptotes: List of x values with vertical asymptotes.
        horizontal_asymptotes: List of y values with horizontal asymptotes.
        point_discontinuities: List of x values with point discontinuities.
        corner_points: x values of corners (abs() arguments at zero), derived, not saved.
        is_periodic: Whether the function is detected as periodic.
        estimated_period: Estimated period if is_periodic is True.
        undefined_at: Explicit list of x values where function is undefined.
    """

    def __init__(
        self,
        function_string: str,
        name: Optional[str] = None,
        step: float = default_point_size,
        color: str = default_color,
        left_bound: Optional[float] = None,
        right_bound: Optional[float] = None,
        vertical_asymptotes: Optional[List[float]] = None,
        horizontal_asymptotes: Optional[List[float]] = None,
        point_discontinuities: Optional[List[float]] = None,
        is_periodic: Optional[bool] = None,
        estimated_period: Optional[float] = None,
        undefined_at: Optional[List[float]] = None,
        corner_points: Optional[List[float]] = None,
    ) -> None:
        self.step: float = step
        self.left_bound: Optional[float] = left_bound
        self.right_bound: Optional[float] = right_bound
        # How far translate() moved the graph, all in all, to tell a figure that moved as a whole
        self.translated_by: Tuple[float, float] = (0.0, 0.0)
        # The definition before it moved, which tells a graph that moved from another one
        self.drawn_as: str = function_string
        self.source: Optional[DataSource] = None  # the columns of a dataset it was fitted to
        self.is_periodic: bool = False
        self.estimated_period: Optional[float] = None
        self.undefined_at: List[float] = undefined_at or []
        try:
            self.function_string = ExpressionValidator.fix_math_expression(function_string)
            self._base_function: Callable[[float], float] = ExpressionValidator.parse_function_string(function_string)
            if vertical_asymptotes is not None:
                self.vertical_asymptotes = vertical_asymptotes
            if horizontal_asymptotes is not None:
                self.horizontal_asymptotes = horizontal_asymptotes
            if point_discontinuities is not None:
                self.point_discontinuities = list(point_discontinuities)
            else:
                self.point_discontinuities = []
            # Calculate asymptotes BEFORE adding undefined_at (it overwrites point_discontinuities)
            if vertical_asymptotes is None and horizontal_asymptotes is None and point_discontinuities is None:
                self._calculate_asymptotes_and_discontinuities()
            # Add undefined_at points to point_discontinuities AFTER calculation
            for hole in self.undefined_at:
                if hole not in self.point_discontinuities:
                    self.point_discontinuities.append(hole)
            self.point_discontinuities.sort()
            # Corners (abs() arguments at zero) are derived from the expression and not saved
            self.corner_points: List[float] = (
                list(corner_points) if corner_points is not None else self._calculate_corner_points()
            )
            if is_periodic is not None:
                self.is_periodic = is_periodic
                self.estimated_period = estimated_period
            else:
                self._detect_periodicity()
        except Exception as e:
            raise ValueError(f"Failed to parse function string '{function_string}': {str(e)}")
        super().__init__(name=name or "f", color=color)

    def function(self, x: float) -> float:
        """Evaluate the function at x. Returns NaN for explicit undefined points."""
        for hole in self.undefined_at:
            if abs(x - hole) < 1e-12:
                return float("nan")
        return self._base_function(x)

    def _detect_periodicity(self) -> None:
        """Detect if function is periodic and estimate its period."""
        range_hint = None
        if self.left_bound is not None and self.right_bound is not None:
            range_hint = abs(self.right_bound - self.left_bound)
        self.is_periodic, self.estimated_period = detect_function_periodicity(self.function, range_hint=range_hint)

    def get_class_name(self) -> str:
        return "Function"

    def get_state(self) -> Dict[str, Any]:
        function_string: str = self.function_string
        state: Dict[str, Any] = {
            "name": self.name,
            "args": {
                "function_string": function_string,
                "left_bound": self.left_bound,
                "right_bound": self.right_bound,
            },
        }

        # Only include asymptotes and discontinuities lists that have values
        if hasattr(self, "vertical_asymptotes") and self.vertical_asymptotes:
            state["args"]["vertical_asymptotes"] = self.vertical_asymptotes
        if hasattr(self, "horizontal_asymptotes") and self.horizontal_asymptotes:
            state["args"]["horizontal_asymptotes"] = self.horizontal_asymptotes
        if hasattr(self, "point_discontinuities") and self.point_discontinuities:
            state["args"]["point_discontinuities"] = self.point_discontinuities
        if self.undefined_at:
            state["args"]["undefined_at"] = self.undefined_at

        if self.source is not None:
            state["args"]["source"] = self.source.to_state()

        self._add_color_to_state(state)
        return state

    def __deepcopy__(self, memo: Dict[int, Any]) -> Any:
        if id(self) in memo:
            return cast(Function, memo[id(self)])
        new_function: Function = Function(
            function_string=self.function_string,
            name=self.name,
            step=self.step,
            color=self.color,
            left_bound=self.left_bound,
            right_bound=self.right_bound,
            vertical_asymptotes=self.vertical_asymptotes.copy()
            if hasattr(self, "vertical_asymptotes") and self.vertical_asymptotes is not None
            else None,
            horizontal_asymptotes=self.horizontal_asymptotes.copy()
            if hasattr(self, "horizontal_asymptotes") and self.horizontal_asymptotes is not None
            else None,
            point_discontinuities=self.point_discontinuities.copy()
            if hasattr(self, "point_discontinuities") and self.point_discontinuities is not None
            else None,
            is_periodic=self.is_periodic,
            estimated_period=self.estimated_period,
            undefined_at=self.undefined_at.copy() if self.undefined_at else None,
            corner_points=list(self.corner_points),
        )
        new_function.translated_by = self.translated_by
        new_function.drawn_as = self.drawn_as
        new_function.source = self.source
        memo[id(self)] = new_function
        return new_function

    def translate(self, x_offset: float, y_offset: float) -> None:
        if x_offset == 0 and y_offset == 0:
            return

        # Translate bounds if they exist
        if self.left_bound is not None:
            self.left_bound += x_offset
        if self.right_bound is not None:
            self.right_bound += x_offset

        # Translate undefined points
        if self.undefined_at and x_offset != 0:
            self.undefined_at = [h + x_offset for h in self.undefined_at]

        try:
            # First handle horizontal translation by replacing x with (x - x_offset)
            if x_offset != 0:
                new_function_string: str = substitute_variable(self.function_string, "x", f"(x - {x_offset})")
            else:
                new_function_string = self.function_string

            # Then handle vertical translation by adding y_offset
            if y_offset != 0:
                new_function_string = f"({new_function_string}) + {y_offset}"

            # Update function string and parse new function
            new_base_function = ExpressionValidator.parse_function_string(new_function_string)
            self.function_string = ExpressionValidator.fix_math_expression(new_function_string)
            self._base_function = new_base_function
            self._translate_analysis(x_offset, y_offset)
            self.translated_by = (self.translated_by[0] + x_offset, self.translated_by[1] + y_offset)
            self.source = None  # a moved curve is no longer the one fitted to the data

        except Exception as e:
            # Revert the bounds and holes, then report the failure: swallowing it made
            # translate_object answer "Call successful!" for a function that did not move.
            if self.left_bound is not None:
                self.left_bound -= x_offset
            if self.right_bound is not None:
                self.right_bound -= x_offset
            if self.undefined_at and x_offset != 0:
                self.undefined_at = [h - x_offset for h in self.undefined_at]
            raise ValueError(f"Could not translate function '{self.name}': {e}") from e

    def _translate_analysis(self, x_offset: float, y_offset: float) -> None:
        """Shift the analysis derived from the expression along with the curve.

        Vertical asymptotes, point discontinuities and corners move by x_offset, horizontal
        asymptotes by y_offset; the period is unchanged. New lists replace the old ones,
        so caches keyed on the list objects (the sorted asymptotes) are rebuilt.
        """
        if getattr(self, "vertical_asymptotes", None):
            self.vertical_asymptotes = [x + x_offset for x in self.vertical_asymptotes]
        if getattr(self, "horizontal_asymptotes", None):
            self.horizontal_asymptotes = [y + y_offset for y in self.horizontal_asymptotes]
        if getattr(self, "point_discontinuities", None):
            self.point_discontinuities = [x + x_offset for x in self.point_discontinuities]
        if getattr(self, "corner_points", None):
            self.corner_points = [x + x_offset for x in self.corner_points]

    def rotate(self, angle: float) -> None:
        pass

    def update_color(self, color: str) -> None:
        """Update the function color metadata."""
        self.color = str(color)

    def update_left_bound(self, left_bound: Optional[float]) -> None:
        """Update the left bound (None clears the bound)."""
        self.left_bound = None if left_bound is None else float(left_bound)

    def update_right_bound(self, right_bound: Optional[float]) -> None:
        """Update the right bound (None clears the bound)."""
        self.right_bound = None if right_bound is None else float(right_bound)

    def redefine(
        self,
        function_string: str,
        left_bound: Optional[float],
        right_bound: Optional[float],
        undefined_at: Optional[List[float]],
    ) -> None:
        """Replace the definition (expression, bounds, holes) and recompute its analysis.

        The expression is parsed before anything changes, so a parse error leaves the
        function as it was.
        """
        try:
            fixed_string = ExpressionValidator.fix_math_expression(function_string)
            base_function = ExpressionValidator.parse_function_string(function_string)
        except Exception as e:
            raise ValueError(f"Failed to parse function string '{function_string}': {str(e)}")
        self.function_string = fixed_string
        self._base_function = base_function
        self.drawn_as, self.translated_by = function_string, (0.0, 0.0)
        self.source = None  # another curve is no longer the one fitted to the data
        self.left_bound = left_bound
        self.right_bound = right_bound
        self.undefined_at = list(undefined_at) if undefined_at else []
        self.reanalyze()

    def reanalyze(self, view_bounds: Optional[Tuple[float, float]] = None) -> None:
        """Recompute asymptotes, discontinuities, corners and periodicity from the expression and bounds.

        Parameters are read at their current values. view_bounds (a live slider or animation
        frame) limits the asymptote search of an unbounded function to that x range and
        skips the periodicity check; the full analysis runs when the change settles.
        """
        self._calculate_asymptotes_and_discontinuities(view_bounds)
        for hole in self.undefined_at:
            if hole not in self.point_discontinuities:
                self.point_discontinuities.append(hole)
        self.point_discontinuities.sort()
        self.corner_points = self._calculate_corner_points(view_bounds)
        if view_bounds is None:
            self._detect_periodicity()

    def parameter_names(self) -> Tuple[str, ...]:
        """The current parameters the expression reads, sorted."""
        try:
            names: Tuple[str, ...] = compiled_expression.compile_expression(self.function_string).parameter_names
        except Exception:
            return ()
        return names

    def analysis_text(self) -> str:
        """The expression with each parameter replaced by its current value (for text analysis)."""
        text: str = compiled_expression.with_parameter_values(self.function_string, self.parameter_names())
        return text

    def _calculate_asymptotes_and_discontinuities(self, view_bounds: Optional[Tuple[float, float]] = None) -> None:
        """Calculate vertical and horizontal asymptotes and point discontinuities of the function"""
        left, right = self.left_bound, self.right_bound
        if view_bounds is not None:
            left = view_bounds[0] if left is None else max(left, view_bounds[0])
            right = view_bounds[1] if right is None else min(right, view_bounds[1])
            if left >= right:  # off screen: nothing to split while the change runs
                self.vertical_asymptotes, self.horizontal_asymptotes, self.point_discontinuities = [], [], []
                return
        self.vertical_asymptotes, self.horizontal_asymptotes, self.point_discontinuities = (
            calculate_asymptotes_and_discontinuities(self.analysis_text(), left, right)
        )

    def _calculate_corner_points(self, view_bounds: Optional[Tuple[float, float]] = None) -> List[float]:
        """Corners of the graph within the bounds (and the view during a live change): where an
        abs() argument is zero."""
        left, right = self.left_bound, self.right_bound
        if view_bounds is not None:
            left = view_bounds[0] if left is None else max(left, view_bounds[0])
            right = view_bounds[1] if right is None else min(right, view_bounds[1])
            if left >= right:
                return []
        corners: List[float] = calculate_corner_points(self.analysis_text(), left, right)
        return corners

    def get_vertical_asymptote_between_x(self, x1: float, x2: float) -> Optional[float]:
        """Get the smallest vertical asymptote x with x1 <= x < x2, if any exists.

        Called for every rendered sample, so it bisects a sorted copy of the
        asymptote list (tan(x) can have hundreds) instead of scanning it.
        """
        asymptotes = getattr(self, "vertical_asymptotes", None)
        if not asymptotes:
            return None
        # Keyed on the list object itself (held by the cache) and its length.
        cache = getattr(self, "_sorted_asymptotes_cache", None)
        if cache is None or cache[0] is not asymptotes or cache[1] != len(asymptotes):
            cache = (asymptotes, len(asymptotes), sorted(asymptotes))
            self._sorted_asymptotes_cache = cache
        ordered = cache[2]
        index = bisect_left(ordered, x1)
        if index < len(ordered) and ordered[index] < x2:
            return cast(float, ordered[index])
        return None
