"""
Locus Manager for MatHud

Traces the path of a point (trace_locus) while a slider runs over its range, or while a point runs
over the curve it is on, and keeps the path up to date: after every change of the drawing
``refresh`` samples the paths again whose figure is another one now.

The path is sampled on a copy of the figure (managers/trial_figure.py), from where the figure is now
to both ends of the range, so that a point which is told apart by the way it came (one of two
intersections) draws the path that moving the slider by hand would show.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from constants import default_color
from drawables.construction import Construction
from drawables.locus_curve import LocusCurve
from drawables.undefined import is_undefined, note_hidden_by_construction, refuse_undefined
from expressions import compiled_expression
from managers.redraw import redraw_if_enabled
from managers.trial_figure import TrialFigure, as_namespace, figure_of
from utils.geometry.constructions import input_values, parameter_of
from utils.geometry.path_sampling import ROUGH_MOVES, SampledPath, sample_path
from utils.geometry.points_on_curves import is_graph, parameter_range
from utils.style_utils import StyleUtils

if TYPE_CHECKING:
    from view.canvas import Canvas
    from managers.drawable_manager import DrawableManager
    from managers.drawables_container import DrawablesContainer

_POINT_ON_CURVE = "point_on_curve"
# During a slider drag or an animation the paths are looked at this often, and less often when
# sampling them takes long: at most this part of the time goes into it
_LIVE_PAUSE_SECONDS = 0.1
_LIVE_SHARE = 0.2
# A path that would take longer than this even with a few places waits for the end of the drag
_LIVE_MOST_SECONDS = 0.25
_ROUGH = "rough: "
# What a construction remembers of the way it came, which the path does not depend on
_PASSING_PARAMS = ("which", "sign", "after")


class LocusManager:
    """Creates paths of points and keeps them up to date."""

    def __init__(
        self,
        canvas: "Canvas",
        drawables: "DrawablesContainer",
        drawable_manager: "DrawableManager",
        now: Callable[[], float] = time.time,
    ) -> None:
        self.canvas: "Canvas" = canvas
        self.drawables: "DrawablesContainer" = drawables
        self.drawable_manager: "DrawableManager" = drawable_manager
        self._now = now
        self._next_live_look: float = 0.0
        self._seconds_per_move: Dict[str, float] = {}  # by the path's name, as last measured

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def trace_locus(
        self, point_name: str, moving: str, name: Optional[str] = None, color: Optional[str] = None
    ) -> Dict[str, Any]:
        """Draw the path of a point while something it depends on moves (one undo entry).

        Args:
            point_name: The point that draws the path
            moving: What moves: a slider, over its range, or a point on a curve, over the whole curve
            name: Optional name of the path
            color: Optional color; the point's own by default

        Returns:
            {"name", "point", "moving", "path": its shape, extent and pieces}

        Raises:
            ValueError: If one of them is not there, or the point does not move; nothing is then changed
        """
        point = self._point_to_trace(point_name)
        mover = self._mover(str(moving or "").strip(), point)
        if color and not StyleUtils.is_valid_css_color(color):
            raise ValueError(f"Invalid CSS color: {color}")
        present = self._find(point, mover)
        if present is not None:
            return self._traced_again(present, color)
        locus = LocusCurve(self._free_name(name), point, mover, self._visible_range(mover), color or point.color)
        locus.show_path(self._sampled(locus), self._figure_text(locus))
        if locus.path is None:
            raise ValueError(f"'{point.name}' has no path: {self._why_still(locus)}.")
        self.canvas.undo_redo_manager.archive()
        self.drawables.add(locus)
        redraw_if_enabled(self.canvas)
        return self._report(locus)

    def get_locus(self, name: str) -> Optional[LocusCurve]:
        return next((locus for locus in self._loci() if locus.name == name), None)

    def delete_locus(self, name: str) -> bool:
        """Delete the path of this name; False when there is none."""
        locus = self.get_locus(name)
        if locus is None:
            return False
        self.canvas.undo_redo_manager.archive()
        self.drawables.remove(locus)
        redraw_if_enabled(self.canvas)
        return True

    def restore_locus(self, name: str, point: Any, mover: Any, x_range: Optional[Any], color: Optional[str]) -> None:
        """Put back a saved path; the next ``refresh`` samples it."""
        ends = (float(x_range[0]), float(x_range[1])) if x_range else None
        self.canvas.undo_redo_manager.archive()
        self.drawables.add(LocusCurve(self._free_name(name), point, mover, ends, color or default_color))

    # ------------------------------------------------------------------
    # Keeping up to date
    # ------------------------------------------------------------------

    def refresh(self, live: bool = False) -> bool:
        """Sample the paths again whose figure has changed; delete those whose point is gone.

        Args:
            live: A slider drag or an animation frame: look only now and then, at a few places, and
                leave no notes. The change that ends it asks again without ``live``

        Returns:
            Whether any path changed
        """
        loci = self._loci()
        if not loci or (live and self._now() < self._next_live_look and all(locus.figure_text for locus in loci)):
            return False
        started = self._now()
        has_changed = False
        for locus in loci:
            try:
                has_changed = self._refresh_one(locus, live) or has_changed
            except Exception as exc:
                print(f"Warning: the path {locus.name} could not follow: {exc}")
        taken = self._now() - started
        self._next_live_look = started + taken + max(_LIVE_PAUSE_SECONDS, taken * (1 / _LIVE_SHARE - 1))
        return has_changed

    def _refresh_one(self, locus: LocusCurve, live: bool) -> bool:
        gone = [part.name for part in (locus.point, locus.mover) if not self._is_on_canvas(part)]
        if gone:
            self.drawables.remove(locus)
            self._note(f"The path {locus.name} of {locus.point.name} was deleted with {gone[0]}.", live)
            return True
        text = self._figure_text(locus)
        is_rough = live and bool(locus.figure_text)
        is_slow = self._seconds_per_move.get(locus.name, 0.0) * ROUGH_MOVES > _LIVE_MOST_SECONDS
        if locus.figure_text in ((text, _ROUGH + text) if is_rough else (text,)) or (is_rough and is_slow):
            return False
        was_hidden = locus.undefined
        path, failure = None, ""
        try:
            path = self._sampled(locus, is_rough)
        except Exception as exc:
            failure = f"it could not be calculated ({exc})"
        locus.show_path(path, _ROUGH + text if is_rough else text)
        if locus.undefined:
            note_hidden_by_construction()
            if not was_hidden:
                reason = failure or self._why_still(locus)
                self._note(f"The path {locus.name} of {locus.point.name} is hidden now, because {reason}.", live)
        elif was_hidden:
            self._note(f"The path {locus.name} of {locus.point.name} is shown again.", live)
        return True

    def _note(self, text: str, live: bool) -> None:
        if not live:
            self.drawable_manager.construction_follower.note(text)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sampled(self, locus: LocusCurve, is_rough: bool = False) -> Optional[SampledPath]:
        """The path for the figure as it is now."""
        reach = self._reach(locus)
        if reach is None or reach[0] >= reach[1]:
            return None
        trial = TrialFigure(self.drawable_manager, [locus.point, locus.mover])
        moving, started = _MovingPoint(trial, locus), self._now()
        with as_namespace(trial):
            path = sample_path(moving, self._start(locus, reach), reach[0], reach[1], self._view_size(), is_rough)
        self._seconds_per_move[locus.name] = (self._now() - started) / max(1, moving.moves)
        return path

    def _reach(self, locus: LocusCurve) -> Optional[Tuple[float, float]]:
        """From where to where the mover moves; None if it cannot."""
        if locus.moves_a_slider:
            return float(locus.mover.min), float(locus.mover.max)
        record = self._record_on_curve(locus.mover)
        if record is None or any(is_undefined(part) for part in record.inputs):
            return None
        try:
            start = parameter_of(record.params)
        except ValueError:
            start = 0.0
        low, high = parameter_range(input_values(record.inputs), start)
        if locus.x_range is not None:
            low = locus.x_range[0] if low is None else low
            high = locus.x_range[1] if high is None else high
        return None if low is None or high is None else (low, high)

    def _start(self, locus: LocusCurve, reach: Tuple[float, float]) -> float:
        """Where the mover is now."""
        if locus.moves_a_slider:
            return float(locus.mover.value)
        record = self._record_on_curve(locus.mover)
        try:
            return parameter_of(record.params) if record is not None else reach[0]
        except ValueError:
            return reach[0]

    def _visible_range(self, mover: Any) -> Optional[Tuple[float, float]]:
        """The x values in view, for a point on a function that has no bounds of its own."""
        record = None if mover.get_class_name() == "Parameter" else self._record_on_curve(mover)
        if record is None or not is_graph(record.inputs):
            return None
        [graph] = record.inputs
        if graph.left_bound is not None and graph.right_bound is not None:
            return None
        mapper = self.canvas.coordinate_mapper
        left, right = float(mapper.get_visible_left_bound()), float(mapper.get_visible_right_bound())
        return min(left, float(mover.x)), max(right, float(mover.x))

    def _view_size(self) -> float:
        """The larger side of what the screen shows."""
        bounds = self.canvas.coordinate_mapper.get_visible_bounds()
        return float(max(bounds["right"] - bounds["left"], bounds["top"] - bounds["bottom"]))

    def _figure_text(self, locus: LocusCurve) -> str:
        """Everything the path depends on, besides where the mover is now."""
        records = self.drawable_manager.construction_follower.records
        placed = {id(output) for record in records for output in record.live_outputs()}
        figure = figure_of(self.drawable_manager, [locus.point, locus.mover])
        parts: List[Any] = [locus.x_range, self._mover_text(locus)]
        # The mover's own record may read a slider for its present place, which is no matter here
        on_curve = self._record_on_curve(locus.mover)
        readers = [part for part in figure if part is not on_curve and hasattr(part, "parameter_names")]
        names = {str(name) for part in readers for name in part.parameter_names()}
        for part in figure:
            if part is locus.mover:
                continue
            if part.get_class_name() == "Construction":
                parts.append(_record_text(part, locus.mover))
            elif part.get_class_name() == "Parameter":
                if part.name in names:
                    parts.append((part.name, part.value))
            elif id(part) not in placed:
                parts.append(_free_text(part))
        return repr(parts)

    def _mover_text(self, locus: LocusCurve) -> Any:
        if locus.moves_a_slider:
            return locus.mover.name, locus.mover.min, locus.mover.max
        return locus.mover.name, self._record_on_curve(locus.mover) is not None

    def _record_on_curve(self, point: Any) -> Optional[Construction]:
        record = self.drawable_manager.construction_follower.record_placing(point)
        return record if record is not None and record.op == _POINT_ON_CURVE else None

    def _why_still(self, locus: LocusCurve) -> str:
        mover = locus.mover.name
        if not locus.moves_a_slider:
            record = self._record_on_curve(locus.mover)
            if record is None:
                return f"{mover} is not on a curve any more"
            if any(is_undefined(part) for part in record.inputs):
                return f"the curve of {mover} is hidden"
            return f"it does not move, or is nowhere defined, while {mover} runs along its curve"
        reach = f"from {locus.mover.min:g} to {locus.mover.max:g}"
        return f"it does not move, or is nowhere defined, while {mover} runs {reach}"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _loci(self) -> List[LocusCurve]:
        return list(self.drawables.get_by_class_name("LocusCurve"))

    def _is_on_canvas(self, drawable: Any) -> bool:
        return any(other is drawable for other in self.drawables.get_by_class_name(drawable.get_class_name()))

    def _find(self, point: Any, mover: Any) -> Optional[LocusCurve]:
        return next((locus for locus in self._loci() if locus.point is point and locus.mover is mover), None)

    def _traced_again(self, locus: LocusCurve, color: Optional[str]) -> Dict[str, Any]:
        """The path that is there already, in the color asked for and over the x values in view now."""
        x_range = self._visible_range(locus.mover)
        if x_range != locus.x_range or (color and color != locus.color):
            self.canvas.undo_redo_manager.archive()
            locus.x_range = x_range
            locus.update_color(color or locus.color)
            redraw_if_enabled(self.canvas)
        return {**self._report(locus), "note": f"{locus.name} was there already; it follows every change by itself."}

    def _free_name(self, requested: Optional[str]) -> str:
        if requested and str(requested).strip():
            return str(self.drawables.unique_name(str(requested).strip()))
        taken = self.drawables.names_in_use()
        number = 1
        while f"L{number}" in taken:
            number += 1
        return f"L{number}"

    def _point_to_trace(self, name: str) -> Any:
        point = self.drawable_manager.point_manager.get_point_by_name(str(name or "").strip())
        if point is None:
            raise ValueError(f"Point '{name}' not found; a path is drawn by a point.")
        return point

    def _mover(self, name: str, point: Any) -> Any:
        slider = self.drawable_manager.parameter_manager.get_parameter(name)
        if slider is not None:
            return slider
        mover = self.drawable_manager.point_manager.get_point_by_name(name)
        if mover is None:
            raise ValueError(f"'{name}' is neither a slider nor a point; give what moves '{point.name}'.")
        refuse_undefined(mover)
        if self._record_on_curve(mover) is None:
            read = mover.parameter_names() if mover.has_definition else ()
            if read:
                raise ValueError(f"'{name}' is moved by the slider {read[0]}; give moving = {read[0]}.")
            raise ValueError(
                f"'{name}' is on no curve, so there is nothing for it to run along; put it on one first "
                f"(create_point_on_curve with name {name}), or give a slider."
            )
        if mover is point:
            raise ValueError(f"'{name}' runs along its own curve; give another point, one that depends on it.")
        return mover

    def _report(self, locus: LocusCurve) -> Dict[str, Any]:
        result = {"name": locus.name, "point": locus.point.name, "moving": locus.mover.name, "path": locus.describe()}
        reach = self._reach(locus)
        if reach is not None and (locus.moves_a_slider or locus.x_range is not None):
            result["range"] = [float(f"{end:.6g}") for end in reach]
        return result


class _MovingPoint:
    """The traced point on a trial figure, as ``sample_path`` moves it.

    Attributes:
        remembers: Whether its place depends on the way it came
        moves: How often it was moved
    """

    def __init__(self, trial: TrialFigure, locus: LocusCurve) -> None:
        self.remembers: bool = trial.remembers
        self.moves: int = 0
        self._trial = trial
        self._point = trial.copy_of(locus.point)
        self._mover = trial.copy_of(locus.mover)
        self._moves_a_slider = locus.moves_a_slider
        self._record = None if self._moves_a_slider else trial.follower.record_placing(self._mover)
        self._is_free = trial.is_free(self._point)

    def move_to(self, value: float) -> Optional[Tuple[float, float]]:
        self.moves += 1
        if self._is_free:
            compiled_expression.set_parameter_values({**self._trial.slider_values(), self._mover.name: value})
            self._point.refresh_definition()
        elif self._record is None:
            self._trial.move_slider(self._mover, value)
        else:
            self._record.params = {**self._record.params, "parameter": value}
            self._trial.settle()
        return None if is_undefined(self._point) else (float(self._point.x), float(self._point.y))

    def state(self) -> Any:
        return self._trial.state() if self.remembers else None

    def return_to(self, state: Any) -> None:
        if self.remembers:
            self._trial.return_to(state)


def _record_text(record: Construction, mover: Any) -> Any:
    left_out = _PASSING_PARAMS + (("parameter",) if record.places(mover) else ())
    params = sorted((key, repr(value)) for key, value in record.params.items() if key not in left_out)
    parts = [None if part is None else part.name for part in record.inputs + record.outputs]
    return record.op, parts, params


def _free_text(part: Any) -> Any:
    """What an object that no construction places looks like, without the objects it is built on."""
    class_name = part.get_class_name()
    if class_name == "Point":
        return part.name, part.x_expression or part.x, part.y_expression or part.y
    if class_name == "Circle":
        return part.name, part.radius_expression or part.radius
    if class_name == "Ellipse":
        return part.name, part.radius_x, part.radius_y, part.rotation_angle
    if class_name == "CircleArc":
        return part.name, part.use_major_arc
    if hasattr(part, "get_vertices"):
        return [corner.name for corner in part.get_vertices()]
    if class_name == "Segment":
        return part.point1.name, part.point2.name
    return part.get_state()
