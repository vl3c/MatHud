"""Statistics manager for probability distributions and regression plots.

This module provides the StatisticsManager class which handles creation
and management of statistical plots including distributions and regressions.

Key Features:
    - Continuous distribution plots with PDF curves and shaded areas
    - Discrete distribution plots using bar elements
    - Custom bar chart creation with values and labels
    - Regression fitting (linear, polynomial, exponential, etc.)
    - Plot deletion with proper cleanup of constituent drawables
    - Workspace restore via plot materialization methods
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, cast

from constants import default_area_fill_color, default_area_opacity
from drawables.bars_plot import BarsPlot
from drawables.continuous_plot import ContinuousPlot
from drawables.bar import Bar
from drawables.discrete_plot import DiscretePlot
from drawables.plot import Plot
from drawables.scatter_plot import ScatterPlot
from managers.plot_kinds import PLOT_CLASS_NAMES, derived_bar_name, plot_kind
from managers.redraw import redraw_if_enabled
from utils.data.column_values import DataSource
from utils.statistics.distribution_plot import (
    clip_to_support,
    drawn_range,
    integer_bars,
    shaded_probability,
    values_text,
)
from utils.statistics.distributions import DEFAULT_DISTRIBUTION_TYPE, DistributionSpec, get_distribution
from managers.custom_regression import (
    CUSTOM_MODEL_TYPE,
    CustomFitPlan,
    CustomRegression,
    refuse_custom_arguments,
)
from utils.statistics.regression import (
    RegressionResult,
    SUPPORTED_MODEL_TYPES,
    fit_regression as _fit_regression,
    residual_report,
)

if TYPE_CHECKING:
    from view.canvas import Canvas
    from managers.colored_area_manager import ColoredAreaManager
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawables_container import DrawablesContainer
    from managers.function_manager import FunctionManager
    from managers.point_manager import PointManager
    from name_generator.drawable import DrawableNameGenerator


DEFAULT_DISCRETE_BAR_COUNT = 24
MAX_DISCRETE_BAR_COUNT = 500
# Bars outside a discrete plot's shaded range are drawn in this colour, at the plot's opacity.
UNSHADED_BAR_FILL_COLOR = "lightgray"


def _inside(shade: Optional[Tuple[float, float]], x: float) -> bool:
    """Whether a bar midpoint is shaded: always without a shade range, else inside it (1e-9 slack)."""
    if shade is None:
        return True
    return shade[0] - 1e-9 <= x <= shade[1] + 1e-9


def _shade_state(shade: Tuple[float, float]) -> Dict[str, Optional[float]]:
    """A shade range as saved and reported: {left, right}, an open side as None."""
    return {
        "left": None if math.isinf(shade[0]) else shade[0],
        "right": None if math.isinf(shade[1]) else shade[1],
    }


def _saved_shade(saved: Any) -> Optional[Tuple[float, float]]:
    """A saved ``shade_bounds`` {left, right} as a range, or None when absent or invalid."""
    if not isinstance(saved, dict):
        return None
    try:
        left = -math.inf if saved.get("left") is None else float(saved["left"])
        right = math.inf if saved.get("right") is None else float(saved["right"])
    except (TypeError, ValueError):
        return None
    if math.isnan(left) or math.isnan(right) or left > right:
        return None
    return left, right


def _regression_bounds(x_data: List[float], plot_bounds: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    """The fitted curve's x range: the data's, padded by a tenth, unless plot_bounds gives an end."""
    x_min = min(x_data)
    x_max = max(x_data)
    x_range = x_max - x_min
    padding = x_range * 0.1 if x_range > 0 else 1.0
    left_bound = x_min - padding
    right_bound = x_max + padding
    if plot_bounds is not None and isinstance(plot_bounds, dict):
        if plot_bounds.get("left_bound") is not None:
            left_bound = float(plot_bounds["left_bound"])
        if plot_bounds.get("right_bound") is not None:
            right_bound = float(plot_bounds["right_bound"])
    if not math.isfinite(left_bound) or not math.isfinite(right_bound):
        raise ValueError("plot_bounds must contain finite values")
    if left_bound >= right_bound:
        raise ValueError("left_bound must be less than right_bound")
    return left_bound, right_bound


def _reused_bounds(
    function: Any, left_bound: float, right_bound: float, plot_bounds: Optional[Dict[str, Any]]
) -> Tuple[Optional[float], Optional[float]]:
    """An existing curve's new x range: plot_bounds' ends as given, else its range grown to cover the data.

    An end the curve leaves open (None, drawn across the view) stays open unless plot_bounds sets it.
    """
    given = plot_bounds if isinstance(plot_bounds, dict) else {}
    ends: List[Optional[float]] = []
    for key, data_end, pick in (("left_bound", left_bound, min), ("right_bound", right_bound, max)):
        current = getattr(function, key, None)
        if given.get(key) is not None:
            ends.append(data_end)
        elif current is None:
            ends.append(None)
        else:
            ends.append(pick(data_end, float(current)))
    return ends[0], ends[1]


def _fixed_model_fields(model: str, result: RegressionResult, y_data: List[float]) -> Dict[str, Any]:
    """What a fit of a fixed model reports about itself."""
    fields: Dict[str, Any] = {
        "expression": result["expression"],
        "coefficients": result["coefficients"],
        "r_squared": result["r_squared"],
        "model_type": model,
    }
    if model == "linear":
        # Pearson's r keeps the slope's sign, which the square root of R-squared loses
        fields["r"] = result.get("r")
    fields.update(residual_report([float(y) for y in y_data], result["predictions"]))
    return fields


def _point_fields(point_names: List[str], reused_point_names: List[str]) -> Dict[str, Any]:
    """What a fit reports about its data points.

    Existing points at data coordinates are reused, not created: say so, so they are not
    mistaken for (and deleted as) this fit's own points.
    """
    fields: Dict[str, Any] = {}
    if point_names:
        fields["point_names"] = point_names
    if reused_point_names:
        fields["created_point_names"] = [n for n in dict.fromkeys(point_names) if n not in reused_point_names]
        fields["reused_point_names"] = reused_point_names
        fields["note"] = (
            f"Points {', '.join(reused_point_names)} already existed and were reused as data points "
            "(point_color not applied); they are not part of this fit, so do not delete them when removing it."
        )
    return fields


class StatisticsManager:
    def __init__(
        self,
        canvas: "Canvas",
        drawables: "DrawablesContainer",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        function_manager: "FunctionManager",
        colored_area_manager: "ColoredAreaManager",
    ) -> None:
        self.canvas = canvas
        self.drawables = drawables
        self.name_generator = name_generator
        self.dependency_manager = dependency_manager
        self.function_manager = function_manager
        self.colored_area_manager = colored_area_manager

    def _get_debug_logger(self) -> Optional[Any]:
        """Return canvas logger when it supports debug logging."""
        logger = getattr(self.canvas, "logger", None)
        if logger is None:
            return None
        if not callable(getattr(logger, "debug", None)):
            return None
        return logger

    def _log_operation_debug(
        self,
        operation: str,
        stage: str,
        elapsed_ms: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Best-effort observability log for orchestration boundaries."""
        logger = self._get_debug_logger()
        if logger is None:
            return
        payload: Dict[str, Any] = {
            "component": "statistics_manager",
            "operation": operation,
            "stage": stage,
        }
        if elapsed_ms is not None:
            payload["elapsed_ms"] = round(float(elapsed_ms), 3)
        if details:
            payload.update(details)
        try:
            logger.debug(f"[statistics_manager] {payload}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def plot_distribution(
        self,
        *,
        name: Optional[str] = None,
        representation: str = "continuous",
        distribution_type: str = "normal",
        distribution_params: Optional[Dict[str, Any]] = None,
        plot_bounds: Optional[Dict[str, Any]] = None,
        shade_bounds: Optional[Dict[str, Any]] = None,
        curve_color: Optional[str] = None,
        fill_color: Optional[str] = None,
        fill_opacity: Optional[float] = None,
        bar_count: Optional[float] = None,
    ) -> Dict[str, Any]:
        started_at = time.perf_counter()
        self._log_operation_debug(
            "plot_distribution",
            "start",
            details={
                "representation": str(representation or ""),
                "distribution_type": str(distribution_type or ""),
            },
        )
        result_payload: Optional[Dict[str, Any]] = None
        try:
            # No default: the tool requires a type, and an empty one is an error.
            spec = get_distribution(distribution_type)
            rep = str(representation or "").strip().lower()
            if rep not in ("continuous", "discrete"):
                raise ValueError("representation must be 'continuous' or 'discrete'")
            params = spec.parse_params(distribution_params)
            plot_name = self._generate_unique_name(self.name_generator.filter_string(name or "") or f"{spec.name}_plot")
            plot_bounds_dict = plot_bounds if isinstance(plot_bounds, dict) else {}
            bounds_given = (
                plot_bounds_dict.get("left_bound") is not None,
                plot_bounds_dict.get("right_bound") is not None,
            )
            bounds = self._resolve_bounds(
                spec, params, plot_bounds_dict.get("left_bound"), plot_bounds_dict.get("right_bound")
            )
            shade = self._resolve_shade_bounds(shade_bounds)
            notes: List[str] = []
            drawn = drawn_range(spec, params, bounds, bounds_given=bounds_given, shade=shade, notes=notes)

            if spec.discrete:
                result_payload = self._plot_integer_distribution(
                    spec,
                    params,
                    plot_name,
                    rep,
                    drawn,
                    any(bounds_given),
                    shade,
                    notes,
                    curve_color=curve_color,
                    fill_color=fill_color,
                    fill_opacity=fill_opacity,
                    bar_count=bar_count,
                )
            elif rep == "discrete":
                bar_shade = None if shade is None else (max(shade[0], drawn[0]), min(shade[1], drawn[1]))
                if bar_shade is not None and bar_shade[0] >= bar_shade[1]:
                    raise ValueError("shade_bounds must define a non-empty interval within plot_bounds")
                result_payload = self._plot_distribution_discrete(
                    plot_name=plot_name,
                    distribution_type=spec.name,
                    distribution_params=params,
                    height=lambda x: spec.pdf(x, params),
                    left_bound=drawn[0],
                    right_bound=drawn[1],
                    curve_color=curve_color,
                    fill_color=fill_color,
                    fill_opacity=fill_opacity,
                    bar_count=bar_count,
                    shade=bar_shade,
                )
                if shade is not None:
                    result_payload.update(shaded_probability(spec, params, shade))
            else:
                result_payload = self._plot_continuous_distribution(
                    spec,
                    params,
                    plot_name,
                    drawn,
                    shade,
                    curve_color=curve_color,
                    fill_color=fill_color,
                    fill_opacity=fill_opacity,
                )
            self._add_notes(result_payload, spec, distribution_params, notes)
            return result_payload
        except Exception as exc:
            self._log_operation_debug(
                "plot_distribution",
                "failure",
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                details={"error": str(exc)},
            )
            raise
        finally:
            if result_payload is not None:
                self._log_operation_debug(
                    "plot_distribution",
                    "end",
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    details={"plot_name": result_payload.get("plot_name", "")},
                )

    def plot_bars(
        self,
        *,
        name: Optional[str] = None,
        values: Optional[List[float]] = None,
        labels_below: Optional[List[str]] = None,
        labels_above: Optional[List[str]] = None,
        bar_spacing: Optional[float] = None,
        bar_width: Optional[float] = None,
        stroke_color: Optional[str] = None,
        fill_color: Optional[str] = None,
        fill_opacity: Optional[float] = None,
        x_start: Optional[float] = None,
        y_base: Optional[float] = None,
        source: Optional[DataSource] = None,
    ) -> Dict[str, Any]:
        values = values or []
        labels_below = labels_below or []
        started_at = time.perf_counter()
        self._log_operation_debug(
            "plot_bars",
            "start",
            details={"requested_bar_count": len(values) if isinstance(values, list) else None},
        )
        result_payload: Optional[Dict[str, Any]] = None
        try:
            if not isinstance(values, list) or not values:
                raise ValueError("values must be a non-empty list")
            if not isinstance(labels_below, list) or len(labels_below) != len(values):
                raise ValueError("labels_below length must match values length")
            if labels_above is not None:
                if not isinstance(labels_above, list) or len(labels_above) != len(values):
                    raise ValueError("labels_above length must match values length")

            spacing, width, x0, y0 = self._resolve_bars_layout(bar_spacing, bar_width, x_start, y_base)
            heights = self._validate_bar_values(values)

            plot_name = self._generate_unique_name(self.name_generator.filter_string(name or "") or "bars_plot")

            plot = BarsPlot(
                plot_name,
                plot_type="bars",
                values=heights,
                labels_below=[str(v) for v in labels_below],
                labels_above=None if labels_above is None else [str(v) for v in labels_above],
                bar_spacing=spacing,
                bar_width=width,
                x_start=x0,
                y_base=y0,
                stroke_color=None if stroke_color is None else str(stroke_color),
                fill_color=self._normalize_fill_color(fill_color),
                fill_opacity=self._normalize_fill_opacity(fill_opacity),
            )
            plot.source = source
            self.drawables.add(plot)
            try:
                self.materialize_bars_plot(plot)
            except Exception:
                # Never leave a half-built chart behind
                self._delete_bars_plot(plot)
                self.drawables.remove(plot)
                raise

            self._redraw()

            result_payload = {
                "plot_name": plot_name,
                "plot_type": "bars",
                "bar_count": len(values),
            }
            return result_payload
        except Exception as exc:
            self._log_operation_debug(
                "plot_bars",
                "failure",
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                details={"error": str(exc)},
            )
            raise
        finally:
            if result_payload is not None:
                self._log_operation_debug(
                    "plot_bars",
                    "end",
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    details={
                        "plot_name": result_payload.get("plot_name", ""),
                        "bar_count": result_payload.get("bar_count", 0),
                    },
                )

    def fit_regression(
        self,
        *,
        name: Optional[str] = None,
        x_data: Optional[List[float]] = None,
        y_data: Optional[List[float]] = None,
        model_type: str = "linear",
        degree: Optional[int] = None,
        plot_bounds: Optional[Dict[str, Any]] = None,
        curve_color: Optional[str] = None,
        show_points: Optional[bool] = None,
        point_color: Optional[str] = None,
        model: Optional[str] = None,
        initial_values: Optional[List[Dict[str, Any]]] = None,
        update_parameters: Optional[bool] = None,
        source: Optional[DataSource] = None,
    ) -> Dict[str, Any]:
        """Fit a regression model and plot it as one undo step (see ``_fit_and_plot_regression``).

        fit_regression is not in the undoable tool list, because its statistics must reach the
        model, so it groups the curve and the data points into one undo step itself.
        """
        undo_manager = self.canvas.undo_redo_manager
        undo_manager.begin_batch()
        try:
            return self._fit_and_plot_regression(
                name=name,
                x_data=[] if x_data is None else x_data,
                y_data=[] if y_data is None else y_data,
                model_type=model_type,
                degree=degree,
                plot_bounds=plot_bounds,
                curve_color=curve_color,
                show_points=show_points,
                point_color=point_color,
                custom_model=model,
                initial_values=initial_values,
                update_parameters=update_parameters,
                source=source,
            )
        finally:
            undo_manager.end_batch()

    def _fit_and_plot_regression(
        self,
        *,
        name: Optional[str],
        x_data: List[float],
        y_data: List[float],
        model_type: str,
        degree: Optional[int],
        plot_bounds: Optional[Dict[str, Any]],
        curve_color: Optional[str],
        show_points: Optional[bool],
        point_color: Optional[str],
        custom_model: Optional[str] = None,
        initial_values: Optional[List[Dict[str, Any]]] = None,
        update_parameters: Optional[bool] = None,
        source: Optional[DataSource] = None,
    ) -> Dict[str, Any]:
        """
        Fit a regression model to data points and plot the resulting curve.

        Creates a standalone Function for the fitted curve and optionally
        Point markers for the data. No tracking entity is created - delete
        the function with the delete_object tool and the data points individually.
        A data point on an existing point reuses it; the result then lists such
        points in reused_point_names, and only created_point_names may be deleted.

        Args:
            name: Optional base name for the function and points
            x_data: List of x values
            y_data: List of y values
            model_type: One of "linear", "polynomial", "exponential",
                       "logarithmic", "power", "logistic", "sinusoidal", "custom"
            degree: Polynomial degree (required for polynomial model)
            plot_bounds: Optional bounds {left_bound, right_bound} for plotting
            curve_color: Optional color for the curve
            show_points: Whether to plot the data points (default True)
            point_color: Optional color for data points
            custom_model, initial_values, update_parameters: For "custom" only
                (managers/custom_regression.py): the model with named constants,
                starting guesses, and whether existing parameters other objects
                read may be updated.
            source: The columns of a dataset the data came from. The data are then shown as
                one scatter plot, not as a named point for each row.

        Returns:
            Dict with function_name, expression, coefficients, r_squared, rmse,
            residuals (or max_abs_residual), model_type, bounds, point_names (data
            order) when points are shown, and created_point_names,
            reused_point_names and a note when existing points were reused. A
            custom fit adds model, parameters, created_parameters, notes and
            moved_objects (see CustomRegression.result_fields). When an existing
            function already draws the model it is reused: its bounds grow to cover
            the data (or become plot_bounds) and curve_color applies.
        """
        started_at = time.perf_counter()
        model = str(model_type or "").strip().lower()
        self._log_operation_debug(
            "fit_regression",
            "start",
            details={
                "model_type": model,
                "data_points": len(x_data) if isinstance(x_data, list) else None,
            },
        )
        result_dict: Optional[Dict[str, Any]] = None
        try:
            if model not in SUPPORTED_MODEL_TYPES and model != CUSTOM_MODEL_TYPE:
                supported = ", ".join(SUPPORTED_MODEL_TYPES + (CUSTOM_MODEL_TYPE,))
                raise ValueError(f"Unsupported model_type '{model_type}'. Supported: {supported}")
            plan: Optional[CustomFitPlan] = None
            custom = self._custom_regression()
            if model == CUSTOM_MODEL_TYPE:
                plan = custom.prepare(custom_model, x_data, y_data, initial_values, update_parameters, name)
                expression = plan.model.text
            else:
                refuse_custom_arguments(custom_model, initial_values, update_parameters)
                result = self._fixed_regression(model, x_data, y_data, degree)
                expression = result["expression"]
            left_bound, right_bound = _regression_bounds(x_data, plot_bounds)
            bounds: Dict[str, Optional[float]] = {"left": left_bound, "right": right_bound}

            # Everything is checked: change the canvas (parameters first, as the curve reads them)
            parameter_notes = custom.apply(plan) if plan is not None else []
            if plan is not None and plan.own_function is not None:
                function_name = str(plan.own_function.name)
                bounds = self._extend_own_function(plan.own_function, bounds, plot_bounds, curve_color)
            else:
                function_name = self._draw_fitted_curve(name, model, expression, bounds, curve_color)
            function = plan.own_function if plan is not None else None
            if function is None and source is not None:
                function = self.function_manager.get_function(function_name)
            if function is not None:
                function.source = source
            point_fields: Dict[str, Any] = {}
            if source is not None and show_points is not False:
                point_fields = {"scatter_plot_name": self._show_fitted_data(x_data, y_data, point_color, source)}
            elif show_points is None or show_points:
                point_fields = _point_fields(*self._plot_regression_points(x_data, y_data, point_color))
            self._redraw()

            if plan is not None:
                fit_fields = CustomRegression.result_fields(plan, parameter_notes)
            else:
                fit_fields = _fixed_model_fields(model, result, y_data)
            result_dict = {"function_name": function_name, **fit_fields, "bounds": bounds, **point_fields}
            return result_dict
        except Exception as exc:
            self._log_operation_debug(
                "fit_regression",
                "failure",
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                details={"model_type": model, "error": str(exc)},
            )
            raise
        finally:
            if result_dict is not None:
                self._log_operation_debug(
                    "fit_regression",
                    "end",
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    details={
                        "model_type": model,
                        "function_name": result_dict.get("function_name", ""),
                        "point_count": len(cast(List[str], result_dict.get("point_names", []))),
                    },
                )

    def _extend_own_function(
        self,
        function: Any,
        fit_bounds: Dict[str, Optional[float]],
        plot_bounds: Optional[Dict[str, Any]],
        color: Optional[str],
    ) -> Dict[str, Optional[float]]:
        """Reuse the function that already draws a custom model: extend it, color it, return its bounds."""
        left, right = _reused_bounds(function, fit_bounds["left"], fit_bounds["right"], plot_bounds)
        if color is not None or left is not None or right is not None:
            self.function_manager.update_function(
                str(function.name), new_color=color, new_left_bound=left, new_right_bound=right
            )
        return {"left": left, "right": right}

    def _draw_fitted_curve(
        self,
        name: Optional[str],
        model: str,
        expression: str,
        bounds: Dict[str, Optional[float]],
        color: Optional[str],
    ) -> str:
        """Plot the fitted expression as a function and return the function's name."""
        base_name = self.name_generator.filter_string(name or "") or f"{model}_fit"
        function_name = self.name_generator.generate_function_name(base_name)
        function = self.function_manager.draw_function(
            expression,
            name=function_name,
            left_bound=bounds["left"],
            right_bound=bounds["right"],
            color=color,
        )
        return str(getattr(function, "name", function_name))

    def _redraw(self) -> None:
        """Show the new plot; a drawing error does not undo a plot that is already made."""
        try:
            redraw_if_enabled(self.canvas)
        except Exception:
            pass

    def _custom_regression(self) -> CustomRegression:
        drawable_manager = getattr(self.canvas, "drawable_manager", None)
        return CustomRegression(self.drawables, getattr(drawable_manager, "parameter_manager", None))

    @staticmethod
    def _fixed_regression(
        model: str, x_data: List[float], y_data: List[float], degree: Optional[int]
    ) -> RegressionResult:
        if model == "polynomial":
            if degree is None:
                raise ValueError("degree is required for polynomial regression")
            if not isinstance(degree, int) or degree < 1:
                raise ValueError("degree must be a positive integer")
        return _fit_regression(x_data, y_data, model, degree)

    def _plot_regression_points(
        self, x_data: List[float], y_data: List[float], point_color: Optional[str]
    ) -> Tuple[List[str], List[str]]:
        """Plot the data points; return (every point name in data order, names of reused points).

        Data points take the next free canvas point names (A, B, C, ..., A', ...). Point names
        must be letters plus apostrophes, so a preferred name derived from the fit's name would
        be filtered down to its letters and yield a confusing mix. A data point on an existing
        point reuses that point, which is left as it is (point_color is not applied to it).
        """
        point_names: List[str] = []
        reused_point_names: List[str] = []
        point_manager = self._get_point_manager()
        if point_manager is None:
            return point_names, reused_point_names
        for i, (x, y) in enumerate(zip(x_data, y_data)):
            try:
                existing_point = point_manager.get_point(x, y)
                created_point = point_manager.create_point(
                    x=x,
                    y=y,
                    name="",
                    color=point_color,
                    extra_graphics=False,
                )
                if created_point is None:
                    continue
                point_names.append(created_point.name)
                is_reused = existing_point is not None and existing_point.name not in point_names[:-1]
                if is_reused and created_point.name not in reused_point_names:
                    reused_point_names.append(created_point.name)
            except Exception as e:
                # Log point creation failure for debugging
                try:
                    logger = getattr(self.canvas, "logger", None)
                    if logger is not None:
                        logger.debug(f"Failed to create regression point {i} at ({x}, {y}): {e}")
                except Exception:
                    pass
        return point_names, reused_point_names

    def _show_fitted_data(
        self, x_data: List[float], y_data: List[float], color: Optional[str], source: DataSource
    ) -> str:
        """The scatter plot of the data: the one drawn from the same columns before, or a new one."""
        pairs = (tuple(float(x) for x in x_data), tuple(float(y) for y in y_data))
        for plot in self.drawables.get_by_class_name("ScatterPlot"):
            if (plot.x_data, plot.y_data) == pairs:
                return str(plot.name)
        name = self.drawables.unique_name(f"{source.dataset}_data")
        plot = ScatterPlot(name, x_data=x_data, y_data=y_data, color=color)
        plot.source = source
        self.drawables.add(plot)
        return str(name)

    def _get_point_manager(self) -> Optional["PointManager"]:
        """Get the point manager from the canvas."""
        try:
            dm = getattr(self.canvas, "drawable_manager", None)
            if dm is not None:
                return getattr(dm, "point_manager", None)
        except Exception:
            pass
        return None

    def delete_plot(self, name: str) -> bool:
        started_at = time.perf_counter()
        self._log_operation_debug("delete_plot", "start", details={"name": name})
        deleted = False
        try:
            plot = self._get_plot_by_name(name)
            if plot is None:
                return False

            plot_class = plot.get_class_name() if hasattr(plot, "get_class_name") else ""
            kind = plot_kind(plot_class)
            # A base Plot names no parts: only its record is removed.
            if kind is not None and kind.delete_parts:
                getattr(self, kind.delete_parts)(plot)

            try:
                self.drawables.remove(plot)
            except Exception:
                pass

            try:
                self.dependency_manager.remove_drawable(plot)
            except Exception:
                pass

            self._redraw()

            deleted = True
            return True
        except Exception as exc:
            self._log_operation_debug(
                "delete_plot",
                "failure",
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                details={"name": name, "error": str(exc)},
            )
            raise
        finally:
            self._log_operation_debug(
                "delete_plot",
                "end",
                elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                details={"name": name, "deleted": deleted},
            )

    def materialize_discrete_plot(self, plot: Any) -> None:
        """
        Create Bar drawables for a DiscretePlot from its stored parameters.

        This is intended for workspace restore and does not archive undo history.
        A plot saved without a distribution_type is a normal one. Invalid saved parameters
        make no bars; so does an unknown distribution_type, with a warning.
        """
        if plot is None:
            return
        plot_name = str(getattr(plot, "name", "") or "")
        if not plot_name:
            return
        bounds = getattr(plot, "bounds", None)
        if not isinstance(bounds, dict):
            return
        left = bounds.get("left")
        right = bounds.get("right")
        try:
            left_f = float(left)
            right_f = float(right)
        except Exception:
            return
        if not math.isfinite(left_f) or not math.isfinite(right_f) or left_f >= right_f:
            return

        bar_count = getattr(plot, "bar_count", None)
        try:
            n = int(bar_count) if bar_count is not None else 0
        except Exception:
            n = 0
        if n <= 0:
            return

        try:
            spec = get_distribution(getattr(plot, "distribution_type", None), default=DEFAULT_DISTRIBUTION_TYPE)
        except ValueError as exc:
            print(f"Warning: Could not rebuild the bars of plot '{plot_name}': {exc}")
            return
        try:
            # Strict: a saved parameter that is present but null is invalid, not defaulted.
            params = spec.parse_params(getattr(plot, "distribution_params", None), strict=True)
        except Exception:
            return

        labels = getattr(plot, "bar_labels", None)
        labels_list: Optional[List[str]] = None
        if isinstance(labels, list):
            labels_list = [str(value) for value in labels]

        self._create_discrete_bars(
            plot_name=plot_name,
            left_bound=left_f,
            right_bound=right_f,
            bar_count=n,
            height=lambda x: spec.pdf(x, params),
            curve_color=getattr(plot, "curve_color", None),
            fill_color=getattr(plot, "fill_color", None),
            fill_opacity=getattr(plot, "fill_opacity", None),
            labels=labels_list,
            shade=_saved_shade(getattr(plot, "shade_bounds", None)),
        )

    def materialize_bars_plot(self, plot: Any) -> None:
        """
        Create Bar drawables for a BarsPlot from its stored parameters.

        This is intended for workspace restore and does not archive undo history.
        """
        if plot is None:
            return
        plot_name = str(getattr(plot, "name", "") or "")
        if not plot_name:
            return

        values = getattr(plot, "values", None)
        labels_below = getattr(plot, "labels_below", None)
        labels_above = getattr(plot, "labels_above", None)
        if not isinstance(values, list) or not values:
            return
        if not isinstance(labels_below, list) or len(labels_below) != len(values):
            return
        if labels_above is not None:
            if not isinstance(labels_above, list) or len(labels_above) != len(values):
                return

        try:
            spacing, width, x0, y0 = self._resolve_bars_layout(
                getattr(plot, "bar_spacing", None),
                getattr(plot, "bar_width", None),
                getattr(plot, "x_start", None),
                getattr(plot, "y_base", None),
            )
        except Exception:
            return

        stroke_color = getattr(plot, "stroke_color", None)
        fill_color = getattr(plot, "fill_color", None)
        fill_opacity = getattr(plot, "fill_opacity", None)

        bar_manager = self._get_bar_manager()
        existing_bar_names = self._existing_names("Bar")
        for i in range(len(values)):
            bar_name = derived_bar_name(plot_name, i)
            if bar_name in existing_bar_names:
                continue
            try:
                height = float(values[i])
            except Exception:
                continue
            if not math.isfinite(height):
                continue
            x_left = x0 + float(i) * (width + spacing)
            above_text = None if labels_above is None else str(labels_above[i])
            self._add_bar(
                bar_manager,
                name=bar_name,
                x_left=x_left,
                x_right=x_left + width,
                y_bottom=y0,
                y_top=y0 + height,
                stroke_color=stroke_color,
                fill_color=fill_color,
                fill_opacity=fill_opacity,
                label_above_text=above_text,
                label_below_text=str(labels_below[i]),
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _get_plot_by_name(self, name: str) -> Optional[Plot]:
        for class_name in PLOT_CLASS_NAMES:
            for d in self.drawables.get_by_class_name(class_name):
                try:
                    if getattr(d, "name", None) == name:
                        return d  # type: ignore[return-value]
                except Exception:
                    continue
        return None

    def _plot_continuous_distribution(
        self,
        spec: DistributionSpec,
        params: Dict[str, float],
        plot_name: str,
        drawn: Tuple[float, float],
        shade: Optional[Tuple[float, float]],
        *,
        curve_color: Optional[str],
        fill_color: Optional[str],
        fill_opacity: Optional[float],
    ) -> Dict[str, Any]:
        """The density curve over ``drawn`` and the area under it over the shade range (all of it by default)."""
        assert spec.pdf_expression is not None
        resolved_left, resolved_right = drawn
        asked = drawn if shade is None else shade
        # The area is drawn inside the plotted range; the probability covers the whole range asked for.
        # Checked before anything is drawn, so a refused shade leaves no curve behind.
        shade_left = max(resolved_left, asked[0])
        shade_right = min(resolved_right, asked[1])
        if shade_left >= shade_right:
            raise ValueError("shade_bounds must define a non-empty interval within plot_bounds")

        function_name = self.name_generator.generate_function_name(f"{plot_name}_pdf")
        function_obj = self.function_manager.draw_function(
            spec.pdf_expression(params),
            name=function_name,
            left_bound=resolved_left,
            right_bound=resolved_right,
            color=curve_color,
        )
        function_name = getattr(function_obj, "name", function_name)

        area = self.colored_area_manager.create_colored_area(
            drawable1_name=function_name,
            drawable2_name=None,
            left_bound=shade_left,
            right_bound=shade_right,
            color=self._normalize_fill_color(fill_color),
            opacity=self._normalize_fill_opacity(fill_opacity),
        )
        fill_area_name = self._generate_unique_name(f"{plot_name}_fill")
        try:
            area.name = fill_area_name
        except Exception:
            fill_area_name = getattr(area, "name", fill_area_name)

        plot = ContinuousPlot(
            plot_name,
            plot_type="distribution",
            distribution_type=spec.name,
            function_name=function_name,
            fill_area_name=fill_area_name,
            distribution_params=dict(params),
            bounds={"left": resolved_left, "right": resolved_right},
        )
        self.drawables.add(plot)
        # Non-renderable composite; dependency analyzer currently ignores it but keep call for symmetry.
        try:
            self.dependency_manager.analyze_drawable_for_dependencies(plot)
        except Exception:
            pass

        result: Dict[str, Any] = {
            "plot_name": plot_name,
            "representation": "continuous",
            "distribution_type": spec.name,
            "distribution_params": dict(params),
            "bounds": {"left": resolved_left, "right": resolved_right},
            "shade_bounds": {"left": shade_left, "right": shade_right},
            "function_name": function_name,
            "fill_area_name": fill_area_name,
        }
        result.update(shaded_probability(spec, params, asked))
        return result

    def _plot_integer_distribution(
        self,
        spec: DistributionSpec,
        params: Dict[str, float],
        plot_name: str,
        representation: str,
        drawn: Tuple[float, float],
        bounds_given: bool,
        shade: Optional[Tuple[float, float]],
        notes: List[str],
        *,
        curve_color: Optional[str],
        fill_color: Optional[str],
        fill_opacity: Optional[float],
        bar_count: Optional[float],
    ) -> Dict[str, Any]:
        """One bar per value k of a discrete distribution, [k - 1/2, k + 1/2] and P(X = k) tall."""
        if representation == "continuous":
            notes.append(f"{spec.name} is discrete: drawn as bars, one per value")
        if bar_count is not None:
            notes.append("bar_count is ignored for a discrete distribution: one bar per value")
        shaded = None if shade is None else clip_to_support(spec, params, shade)
        first, last = integer_bars(spec, params, drawn, bounds_given=bounds_given, shade=shaded, notes=notes)
        result = self._plot_distribution_discrete(
            plot_name=plot_name,
            distribution_type=spec.name,
            distribution_params=params,
            height=lambda x: spec.pdf(x, params),
            left_bound=first - 0.5,
            right_bound=last + 0.5,
            curve_color=curve_color,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            bar_count=float(last - first + 1),
            shade=shaded,
        )
        result["values"] = values_text(first, last)
        if shaded is not None:
            result.update(shaded_probability(spec, params, shaded))
        return result

    def _plot_distribution_discrete(
        self,
        *,
        plot_name: str,
        distribution_type: str,
        distribution_params: Dict[str, float],
        height: Callable[[float], float],
        left_bound: float,
        right_bound: float,
        curve_color: Optional[str],
        fill_color: Optional[str],
        fill_opacity: Optional[float],
        bar_count: Optional[float],
        shade: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        n = self._resolve_bar_count(bar_count)
        if not (right_bound - left_bound) / float(n) > 0.0:
            raise ValueError("Invalid bounds for discrete plot")

        plot = DiscretePlot(
            plot_name,
            plot_type="distribution",
            distribution_type=distribution_type,
            bar_count=n,
            bar_labels=None,
            curve_color=None if curve_color is None else str(curve_color),
            fill_color=self._normalize_fill_color(fill_color),
            fill_opacity=self._normalize_fill_opacity(fill_opacity),
            distribution_params=dict(distribution_params),
            bounds={"left": left_bound, "right": right_bound},
            metadata={"bar_count": n},
            shade_bounds=None if shade is None else _shade_state(shade),
        )
        try:
            self._create_discrete_bars(
                plot_name=plot_name,
                left_bound=left_bound,
                right_bound=right_bound,
                bar_count=n,
                height=height,
                curve_color=curve_color,
                fill_color=fill_color,
                fill_opacity=fill_opacity,
                labels=None,
                shade=shade,
            )
        except Exception:
            # Never leave a half-built plot behind
            self._delete_discrete_plot(plot)
            raise
        self.drawables.add(plot)
        self._redraw()

        result: Dict[str, Any] = {
            "plot_name": plot_name,
            "representation": "discrete",
            "distribution_type": distribution_type,
            "distribution_params": dict(distribution_params),
            "bounds": {"left": left_bound, "right": right_bound},
            "bar_count": n,
        }
        if shade is not None:
            result["shade_bounds"] = _shade_state(shade)
        return result

    def _create_discrete_bars(
        self,
        *,
        plot_name: str,
        left_bound: float,
        right_bound: float,
        bar_count: int,
        height: Callable[[float], float],
        curve_color: Optional[str],
        fill_color: Optional[str],
        fill_opacity: Optional[float],
        labels: Optional[List[str]],
        shade: Optional[Tuple[float, float]] = None,
    ) -> None:
        """Create the bars of a discrete distribution plot, each as tall as ``height`` at its midpoint.

        With ``shade``, the bars whose midpoint lies outside it are drawn in light gray.
        """
        width = (right_bound - left_bound) / float(bar_count)
        bar_manager = self._get_bar_manager()
        existing_bar_names = self._existing_names("Bar")
        opacity = self._normalize_fill_opacity(fill_opacity)
        fill = self._normalize_fill_color(fill_color)
        for i in range(bar_count):
            bar_name = derived_bar_name(plot_name, i)
            if bar_name in existing_bar_names:
                continue
            x_left = left_bound + i * width
            x_right = left_bound + (i + 1) * width
            midpoint = (x_left + x_right) / 2.0
            label_text = labels[i] if labels is not None and i < len(labels) else None
            self._add_bar(
                bar_manager,
                name=bar_name,
                x_left=x_left,
                x_right=x_right,
                y_bottom=0.0,
                y_top=height(midpoint),
                stroke_color=curve_color,
                fill_color=fill if _inside(shade, midpoint) else UNSHADED_BAR_FILL_COLOR,
                fill_opacity=opacity,
                label_above_text=label_text,
                label_below_text=None,
            )

    def _add_bar(
        self,
        bar_manager: Any,
        *,
        name: str,
        x_left: float,
        x_right: float,
        y_bottom: float,
        y_top: float,
        stroke_color: Optional[str],
        fill_color: Optional[str],
        fill_opacity: Optional[float],
        label_above_text: Optional[str],
        label_below_text: Optional[str],
    ) -> None:
        """Add one plot bar through the bar manager (no undo entry, no redraw), or directly without one."""
        if bar_manager is not None and hasattr(bar_manager, "create_bar"):
            bar_manager.create_bar(
                name=name,
                x_left=x_left,
                x_right=x_right,
                y_bottom=y_bottom,
                y_top=y_top,
                stroke_color=stroke_color,
                fill_color=fill_color,
                fill_opacity=fill_opacity,
                label_above_text=label_above_text,
                label_below_text=label_below_text,
                archive=False,
                redraw=False,
            )
            return
        self.drawables.add(
            Bar(
                name=name,
                x_left=x_left,
                x_right=x_right,
                y_bottom=y_bottom,
                y_top=y_top,
                stroke_color=stroke_color,
                fill_color=fill_color,
                fill_opacity=fill_opacity,
                label_above_text=label_above_text,
                label_below_text=label_below_text,
            )
        )

    def _get_bar_manager(self) -> Any:
        return getattr(getattr(self.canvas, "drawable_manager", None), "bar_manager", None)

    def _existing_names(self, class_name: str) -> set[str]:
        try:
            return {str(getattr(d, "name", "")) for d in self.drawables.get_by_class_name(class_name)}
        except Exception:
            return set()

    @staticmethod
    def _resolve_bars_layout(
        bar_spacing: Optional[float],
        bar_width: Optional[float],
        x_start: Optional[float],
        y_base: Optional[float],
    ) -> Tuple[float, float, float, float]:
        """Return (spacing, width, x_start, y_base) with defaults for None; raise ValueError when invalid."""
        spacing = 0.2 if bar_spacing is None else float(bar_spacing)
        if not math.isfinite(spacing) or spacing < 0.0:
            raise ValueError("bar_spacing must be a finite number >= 0")
        width = 1.0 if bar_width is None else float(bar_width)
        if not math.isfinite(width) or width <= 0.0:
            raise ValueError("bar_width must be a finite number > 0")
        x0 = 0.0 if x_start is None else float(x_start)
        if not math.isfinite(x0):
            raise ValueError("x_start must be finite")
        y0 = 0.0 if y_base is None else float(y_base)
        if not math.isfinite(y0):
            raise ValueError("y_base must be finite")
        return spacing, width, x0, y0

    @staticmethod
    def _validate_bar_values(values: List[Any]) -> List[float]:
        """Return the bar heights as floats; raise ValueError for a non-numeric or non-finite value."""
        heights: List[float] = []
        for i, value in enumerate(values):
            try:
                height = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"values[{i}] must be a number, got {value!r}")
            if not math.isfinite(height):
                raise ValueError(f"values[{i}] must be finite, got {value!r}")
            heights.append(height)
        return heights

    def _resolve_bar_count(self, bar_count: Optional[float]) -> int:
        if bar_count is None:
            return DEFAULT_DISCRETE_BAR_COUNT
        value = float(bar_count)
        if not math.isfinite(value):
            raise ValueError("bar_count must be finite")
        if abs(value - round(value)) > 1e-9:
            raise ValueError("bar_count must be an integer")
        n = int(round(value))
        if n <= 0:
            raise ValueError("bar_count must be > 0")
        if n > MAX_DISCRETE_BAR_COUNT:
            raise ValueError(f"bar_count must be at most {MAX_DISCRETE_BAR_COUNT}, got {n}")
        return n

    def _delete_continuous_plot(self, plot: Any) -> None:
        fill_area_name = getattr(plot, "fill_area_name", None)
        if fill_area_name:
            try:
                self.colored_area_manager.delete_colored_area(fill_area_name)
            except Exception:
                pass
        function_name = getattr(plot, "function_name", None)
        if function_name:
            try:
                self.function_manager.delete_function(function_name)
            except Exception:
                pass

    def _delete_discrete_plot(self, plot: Any) -> None:
        # New-style discrete plots: delete Bars by deterministic names.
        plot_name = str(getattr(plot, "name", "") or "")
        bar_count = getattr(plot, "bar_count", None)
        try:
            n = int(bar_count) if bar_count is not None else 0
        except Exception:
            n = 0
        if plot_name and n > 0:
            bar_manager = getattr(getattr(self.canvas, "drawable_manager", None), "bar_manager", None)
            for i in range(n):
                bar_name = derived_bar_name(plot_name, i)
                if bar_manager is not None and hasattr(bar_manager, "delete_bar"):
                    try:
                        bar_manager.delete_bar(bar_name, archive=False, redraw=False)
                    except Exception:
                        self._delete_drawable_by_name(bar_name, "Bar")
                else:
                    self._delete_drawable_by_name(bar_name, "Bar")
            return

    def _delete_bars_plot(self, plot: Any) -> None:
        plot_name = str(getattr(plot, "name", "") or "")
        if not plot_name:
            return
        values = getattr(plot, "values", None)
        if not isinstance(values, list) or not values:
            return
        bar_manager = getattr(getattr(self.canvas, "drawable_manager", None), "bar_manager", None)
        for i in range(len(values)):
            bar_name = derived_bar_name(plot_name, i)
            if bar_manager is not None and hasattr(bar_manager, "delete_bar"):
                try:
                    bar_manager.delete_bar(bar_name, archive=False, redraw=False)
                    continue
                except Exception:
                    pass
            self._delete_drawable_by_name(bar_name, "Bar")

    def _delete_drawable_by_name(self, name: str, class_name: str) -> None:
        if not name:
            return
        try:
            for d in list(self.drawables.get_by_class_name(class_name)):
                if getattr(d, "name", None) == name:
                    self.drawables.remove(d)
                    try:
                        self.dependency_manager.remove_drawable(d)
                    except Exception:
                        pass
                    return
        except Exception:
            return

    def _generate_unique_name(self, base: str) -> str:
        base = str(base or "").strip()
        if not base:
            base = "plot"

        existing_names = self.drawables.names_in_use()

        if base not in existing_names:
            return base

        idx = 1
        while True:
            candidate = f"{base}_{idx}"
            if candidate not in existing_names:
                return candidate
            idx += 1

    @staticmethod
    def _resolve_shade_bounds(shade_bounds: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
        """The shade range given, with a null side open (-inf or inf), or None when none is given."""
        if not isinstance(shade_bounds, dict):
            return None
        left_raw = shade_bounds.get("left_bound")
        right_raw = shade_bounds.get("right_bound")
        if left_raw is None and right_raw is None:
            return None
        left = -math.inf if left_raw is None else float(left_raw)
        right = math.inf if right_raw is None else float(right_raw)
        if (
            math.isnan(left)
            or math.isnan(right)
            or (left_raw is not None and math.isinf(left))
            or (right_raw is not None and math.isinf(right))
        ):
            raise ValueError("shade_bounds left_bound and right_bound must be finite")
        if left > right:
            raise ValueError("shade_bounds left_bound must be <= right_bound")
        return left, right

    @staticmethod
    def _add_notes(result: Dict[str, Any], spec: DistributionSpec, raw_params: Any, notes: List[str]) -> None:
        ignored = spec.ignored_params(raw_params)
        if ignored:
            result["ignored_params"] = ignored
        if notes:
            result["note"] = "; ".join(notes)

    def _resolve_bounds(
        self,
        spec: DistributionSpec,
        params: Dict[str, float],
        left_bound: Optional[float],
        right_bound: Optional[float],
    ) -> tuple[float, float]:
        default_left, default_right = spec.default_bounds(params)
        width = default_right - default_left
        left = default_left if left_bound is None else float(left_bound)
        right = default_right if right_bound is None else float(right_bound)
        # One side given past the other default side: keep the default width from the given side.
        if right_bound is None and left_bound is not None and right <= left:
            right = left + width
        if left_bound is None and right_bound is not None and left >= right:
            left = right - width

        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError("left_bound and right_bound must be finite")
        if left >= right:
            raise ValueError("left_bound must be less than right_bound")

        return left, right

    def _normalize_fill_color(self, fill_color: Optional[str]) -> str:
        if fill_color is None:
            return default_area_fill_color
        value = str(fill_color).strip()
        return value if value else default_area_fill_color

    def _normalize_fill_opacity(self, fill_opacity: Optional[float]) -> float:
        if fill_opacity is None:
            return float(default_area_opacity)
        value = float(fill_opacity)
        if not math.isfinite(value):
            return float(default_area_opacity)
        return max(0.0, min(value, 1.0))
