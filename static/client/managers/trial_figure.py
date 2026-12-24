"""A copy of a part of the drawing, in which sliders and points may be moved to try something out.

The path of a point needs the figure at hundreds of values of a slider (managers/locus_manager.py).
Moving the drawing itself there and back would disturb it: points told apart by the way they came,
notes, undo. So the point is copied with everything it depends on, its constructions included, and
the copy follows its constructions as the drawing does, by the same code.

While a trial runs, the expressions read its slider values (``as_namespace``); the drawing's come
back at the end.

No browser imports.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Set, Tuple

from expressions import compiled_expression
from managers.construction_follower import ConstructionFollower
from managers.drawables_container import DrawablesContainer
from managers.intersection_tracker import with_own_memory
from managers.parameter_manager import ParameterManager
from managers.standing_points import is_same_pair

if TYPE_CHECKING:
    from drawables.construction import Construction
    from explanation.scene_copy import SceneCopy
    from managers.drawable_manager import DrawableManager

# What a construction, a slider or an arc's circle may change on an object, besides a point's place
_CHANGING: Dict[str, Tuple[str, ...]] = {
    "Circle": ("radius", "undefined"),
    "CircleArc": ("center_x", "center_y", "radius", "settled_ends"),
    "Construction": ("params", "placed", "undefined", "hidden_from", "tracked", "beside", "beside_from"),
}
_BREAKS = ("vertical_asymptotes", "point_discontinuities", "corner_points")
# Between two steps, more than the pause that live changes make between two analyses of a function
_STEP_MS = 1000.0


class _TrialCanvas:
    """What the managers of a trial ask of a canvas."""

    def __init__(self, coordinate_mapper: Any) -> None:
        self.coordinate_mapper = coordinate_mapper
        self.drawable_manager = self
        self.construction_follower: Any = None


class TrialFigure:
    """The copy of some objects with everything that places them.

    Attributes:
        drawables: The copies
        follower: Keeps them where their constructions put them
        remembers: Whether a place may depend on the way the figure came, not on the present values alone
    """

    def __init__(self, managers: "DrawableManager", targets: Sequence[Any]) -> None:
        originals = _with_bystanders(managers, figure_of(managers, targets))
        copies = deepcopy(originals, {})
        self._copies: Dict[int, Any] = {id(original): copy for original, copy in zip(originals, copies)}
        self.drawables = DrawablesContainer()
        for copy in copies:
            self.drawables.add(copy)
        canvas = _TrialCanvas(getattr(managers.canvas, "coordinate_mapper", None))
        self._now = 0.0
        self.parameters = ParameterManager(canvas, self.drawables, now_ms=lambda: self._now)
        self.follower = ConstructionFollower(canvas, self.drawables, self.parameters)
        canvas.construction_follower = self.follower
        self._records: List["Construction"] = self.follower.records
        self.remembers: bool = bool(self.drawables.CircleArcs) or any(
            record.op == "intersection" for record in self._records
        )
        self._separate_from_the_drawing()
        self._has_breaks = any(getattr(copy, name, None) for copy in copies for name in _BREAKS)

    def _separate_from_the_drawing(self) -> None:
        """Copies share what they remember of slider values with their originals; not these."""
        own: Dict[int, Any] = {}
        for record in self._records:
            pair = record.tracked
            if pair is not None:
                if id(pair) not in own:
                    own[id(pair)] = with_own_memory(pair)
                record.tracked = own[id(pair)]

    def copy_of(self, original: Any) -> Any:
        return self._copies[id(original)]

    # ------------------- Slider values -------------------

    def slider_values(self) -> Dict[str, float]:
        return {parameter.name: parameter.value for parameter in self.parameters.parameters}

    def move_slider(self, slider: Any, value: float) -> None:
        """Give a copied slider a value, and let everything follow."""
        self.move_sliders({slider.name: value})

    def move_sliders(self, values: Dict[str, float]) -> None:
        """Give the sliders of these names their values, and let everything follow."""
        for slider in self.parameters.parameters:
            slider.value = values.get(slider.name, slider.value)
        compiled_expression.set_parameter_values(self.slider_values())
        if self._has_breaks:
            self._now += _STEP_MS  # look for the breaks of the functions again
        self.parameters.after_change(list(values), live=True, nearby=True)

    def is_free(self, copy: Any) -> bool:
        """Whether nothing but its own definition places a copied point."""
        return not self._records and not self.drawables.CircleArcs and copy.get_class_name() == "Point"

    def settle(self) -> None:
        """Let everything follow after something else was changed."""
        self.follower.settle(live=True, nearby=True)

    # ------------------- States -------------------

    def state(self) -> List[Tuple[Any, Tuple[Any, ...]]]:
        """Where everything is, to come back to."""
        result: List[Tuple[Any, Tuple[Any, ...]]] = []
        for point in self.drawables.Points:
            result.append((point, (point.x, point.y, point.undefined)))
        for class_name, names in _CHANGING.items():
            for drawable in self.drawables.get_by_class_name(class_name):
                result.append((drawable, tuple(_copied(getattr(drawable, name)) for name in names)))
        return result

    def return_to(self, state: List[Tuple[Any, Tuple[Any, ...]]]) -> None:
        """Put everything back where it was; the sliders' values are given with the next change."""
        for drawable, values in state:
            class_name = drawable.get_class_name()
            if class_name == "Point":
                drawable.update_position(values[0], values[1])
                drawable.undefined = values[2]
                continue
            for name, value in zip(_CHANGING[class_name], values):
                setattr(drawable, name, _copied(value))


class as_namespace:
    """While it runs, expressions read the sliders of a trial or of an explanation's copy; then those from before."""

    def __init__(self, trial: "TrialFigure | SceneCopy") -> None:
        self._trial = trial
        self._before: Dict[str, float] = {}

    def __enter__(self) -> "TrialFigure | SceneCopy":
        self._before = dict(compiled_expression.parameter_values())
        compiled_expression.set_parameter_values(self._trial.slider_values())
        return self._trial

    def __exit__(self, *exc_info: Any) -> None:
        compiled_expression.set_parameter_values(self._before)


def _copied(value: Any) -> Any:
    """Lists and dicts are changed in place later."""
    if isinstance(value, dict):
        return dict(value)
    return list(value) if isinstance(value, list) else value


def figure_of(managers: "DrawableManager", targets: Sequence[Any]) -> List[Any]:
    """Everything that decides where the targets are, in the order of the drawing: what they are
    built on, the constructions that place that, and all sliders.
    """
    drawables, follower = managers.drawables, managers.construction_follower
    found: Set[int] = set()
    for target in targets:
        found |= follower.sources_of(target)
    records = follower.records
    grows = True
    while grows:
        size = len(found)
        for arc in drawables.CircleArcs:  # an end without a construction is carried along with its circle
            if id(arc.point1) in found or id(arc.point2) in found:
                found |= follower.sources_of(arc)
        for record in [record for record in records if any(id(output) in found for output in record.live_outputs())]:
            for other in records:  # the points of one pair of objects are told apart together
                if other is not record and is_same_pair(other, record):
                    found.update(id(output) for output in other.live_outputs())
        grows = len(found) > size
    for record in records:
        outputs = {id(output) for output in record.live_outputs()}
        if outputs & found:  # with the rest of what it places, or the copy would take that for deleted
            found |= outputs | {id(record)}
    found.update(id(parameter) for parameter in drawables.Parameters)
    return [drawable for drawable in drawables.get_all() if id(drawable) in found]


def _with_bystanders(managers: "DrawableManager", figure: List[Any]) -> List[Any]:
    """The figure with what only touches it: segments between its points, and points that may stand
    on an intersection."""
    drawables = managers.drawables
    found = {id(drawable) for drawable in figure}
    if any(drawable.get_class_name() == "Construction" and drawable.op == "intersection" for drawable in figure):
        found |= _free_points(managers)
    sides: List[Any] = list(drawables.Segments)
    found.update(id(side) for side in sides if id(side.point1) in found and id(side.point2) in found)
    return [drawable for drawable in drawables.get_all() if id(drawable) in found]


def _free_points(managers: "DrawableManager") -> Set[int]:
    """The points that no construction places: one may mark an intersection without following it."""
    placed = {id(output) for record in managers.construction_follower.records for output in record.live_outputs()}
    return {id(point) for point in managers.drawables.Points if id(point) not in placed}
