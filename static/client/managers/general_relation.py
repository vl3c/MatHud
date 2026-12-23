"""Whether a relation holds in general, or only where the objects happen to be now.

What the objects are built on is moved to random places, on a copy of the figure
(managers/trial_figure.py) that follows its constructions, and the relation is checked there: free
points go anywhere around, a point on a curve anywhere along it, a slider anywhere in its range.
That is no proof, but a relation that holds in a dozen random figures is hardly a coincidence, and
one place where it fails settles that it does not hold in general.

Radii and other numbers that were given stay as they are.

No browser imports.
"""

from __future__ import annotations

import random
import time
from itertools import combinations
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from drawables.parameter import snap_to_step
from drawables.undefined import is_undefined
from managers.trial_figure import TrialFigure, as_namespace, figure_of
from utils.geometry.constructions import input_values, parameter_of
from utils.geometry.intersections.drawn_shapes import POLYGON_CLASSES
from utils.geometry.path_shapes import distance, extent
from utils.geometry.points_on_curves import parameter_range

if TYPE_CHECKING:
    from drawables.construction import Construction
    from managers.drawable_manager import DrawableManager

# Which of the relations asked for hold for these objects; None where that cannot be said
Check = Callable[[List[Any]], Optional[Dict[str, bool]]]

# A relation that fails only once is tried at as many places again: that may be rounding
_TRIALS = 12
# Fewer than this tell nothing
_LEAST_TRIALS = 4
# How often places are drawn again when something is undefined there, each time half as far away
_DRAWS = 8
# A figure that remembers its way (on which of two intersections a point is) goes there in steps
_STEPS = 8
_SEED = 20
# Three points whose triangle is less high than this part of its longest side are nearly on a line
_FLAT = 0.05
# Points closer than this part of the figure's size are nearly at one place
_CLOSE = 0.01
# After this long, enough trials are enough: intersections of graphs take long to follow
_MOST_SECONDS = 4.0
_POINT_ON_CURVE = "point_on_curve"
# The result of a relation that holds for every slider and point on a curve, but not for other typed points
_WHILE_FIXED = "only while fixed"
_GRAPHS = ("Function", "PiecewiseFunction", "ParametricFunction", "PolarFunction", "ImplicitCurve")
_LINES_AT_A_PLACE = ("tangent_line", "normal_line")
# What a polygon only is while its corners are where they are
_SPECIAL_TYPES = ("equilateral", "isosceles", "right", "square", "rectangle", "rhombus", "regular")
# With this many of its corners a polygon's type matters
_CORNERS_OF_A_TYPE = 3
_PLACES_LISTED = 8
_TYPES_LISTED = 2


class _Places:
    """Values for all that is free: the points' coordinates, places on curves and sliders' values."""

    def __init__(
        self, points: Sequence[Tuple[float, float]], parameters: Sequence[float], sliders: Sequence[float]
    ) -> None:
        self.points = list(points)
        self.parameters = list(parameters)
        self.sliders = list(sliders)

    def towards(self, other: "_Places", share: float) -> "_Places":
        """That share of the way to other places."""

        def between(here: float, there: float) -> float:
            return here + (there - here) * share

        return _Places(
            [(between(x, u), between(y, v)) for (x, y), (u, v) in zip(self.points, other.points)],
            [between(here, there) for here, there in zip(self.parameters, other.parameters)],
            [between(here, there) for here, there in zip(self.sliders, other.sliders)],
        )


class _Trials:
    """At how many random places relations were tried, and where each one failed."""

    def __init__(self) -> None:
        self.tried = 0
        self._failures: Dict[str, List[str]] = {}

    def add(self, places: str, failing: Sequence[str]) -> None:
        self.tried += 1
        for relation in failing:
            self._failures.setdefault(relation, []).append(places)

    @property
    def has_a_single_failure(self) -> bool:
        return any(len(places) == 1 for places in self._failures.values())

    def verdict(self, relation: str) -> Optional[bool]:
        """Whether the relation held; None after too few trials or a single failure, which may be rounding."""
        failed = len(self._failures.get(relation, []))
        if self.tried < _LEAST_TRIALS or failed == 1:
            return None
        return failed == 0

    def is_nearly_general(self, relation: str) -> bool:
        """Whether it failed only once among enough trials."""
        return self.tried >= _LEAST_TRIALS and len(self._failures.get(relation, [])) == 1

    def example(self, relation: str) -> str:
        """Where it failed; empty if it did not."""
        places = self._failures.get(relation)
        return places[0] if places else ""

    def text(self, relation: str, moved: Sequence[str]) -> str:
        verdict = self.verdict(relation)
        if self.tried < _LEAST_TRIALS:
            return f"{relation}: not tried, because hardly any other places were found where the whole figure exists."
        if verdict:
            return (
                f"{relation}: holds in general, at all {self.tried} random places of {', '.join(moved)} "
                "(strong evidence, not a proof)."
            )
        places = self._failures[relation]
        if verdict is None:
            return (
                f"{relation}: probably holds in general; it fails at only one of {self.tried} random places, which "
                f"may be rounding, with {places[0]}."
            )
        return (
            f"{relation}: does not hold in general; it fails at {len(places)} of {self.tried} random places, for "
            f"example with {places[0]}."
        )


def _conditional_text(
    relation: str, fixed: Sequence[str], movers: Sequence[str], along: _Trials, everywhere: _Trials
) -> str:
    """What to say of a relation that holds as long as the points typed as numbers stay."""
    example = everywhere.example(relation)
    otherwise = f"elsewhere it can fail, for example with {example}" if example else ""
    return (
        f"{relation}: holds at all {along.tried} random places of {', '.join(movers)} (strong evidence, not a proof) "
        f"as long as {', '.join(fixed)} stay{'s' if len(fixed) == 1 else ''} fixed; "
        f"{otherwise or 'other places of those could not be tried'}."
    )


def _combined(results: Dict[str, Any]) -> Dict[str, Any]:
    """One result; with several relations also each one's, and none for all if they differ."""
    first = next(iter(results.values()))
    result = first if all(result == first for result in results.values()) else None
    return {"result": result, "results": results} if len(results) > 1 else {"result": result}


def _close_pairs(points: Sequence[Any]) -> Set[Tuple[int, int]]:
    """Which points are nearly at one place, by their numbers in the list."""
    places = [(float(point.x), float(point.y)) for point in points]
    (left, right), (bottom, top) = extent(places)
    close = _CLOSE * max(right - left, top - bottom)
    return {
        (first, second)
        for first, second in combinations(range(len(places)), 2)
        if distance(places[first], places[second]) <= close
    }


def _has_flat_corner(points: Sequence[Tuple[float, float]]) -> bool:
    """Whether three of the points are nearly on a line: rounding decides much of such a figure."""
    for a, b, c in combinations(points, 3):
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < _FLAT * max(distance(a, b), distance(b, c), distance(c, a)) ** 2:
            return True
    return False


class GeneralRelation:
    """Tries relations between some objects at random places of what those are built on."""

    def __init__(self, managers: "DrawableManager", objects: Sequence[Any]) -> None:
        self._managers = managers
        # What a vector is built on is told by its segment
        targets = list(objects) + [drawable.segment for drawable in objects if hasattr(drawable, "segment")]
        self._figure = figure_of(managers, targets)
        self._trial = TrialFigure(managers, targets)
        self._objects = [self._trial.copy_of(drawable) for drawable in objects]
        self._points = self._free_points()
        self._records = [record for record in self._records_in_figure() if self._is_free_on_its_curve(record)]
        self._sliders = self._sliders_read()
        copies = [self._trial.copy_of(part) for part in self._figure]
        self._all_points = [copy for copy in copies if copy.get_class_name() == "Point"]
        self._defined = [copy for copy in copies if not is_undefined(copy)]
        self._close_now = _close_pairs(self._all_points)
        self._random = random.Random(_SEED)

    def check(self, relations: Sequence[str], holds_in: Check) -> Dict[str, Any]:
        """Whether the relations, which hold now, hold at random places too.

        Where one fails when everything is moved, only the points on curves and the sliders are: what is
        typed beside them, such as the (0, 0) of a square with a corner (a, a), may be meant to stay.

        Args:
            relations: Their names
            holds_in: Checks them for the copies of the objects
        """
        movers = [part.name for part in self._points_on_curves() + self._sliders]
        fixed = [point.name for point in self._points]
        if not movers and not fixed:
            return {
                "result": None,
                "explanation": "Nothing these objects are built on can be moved, so there is no general case to try.",
            }
        everywhere = self._try_out(relations, holds_in, moves_points=True)
        results: Dict[str, Any] = {relation: everywhere.verdict(relation) for relation in relations}
        texts = {relation: everywhere.text(relation, fixed + movers) for relation in relations}
        unsettled = [relation for relation in relations if not results[relation]]
        if unsettled and movers and fixed:
            along = self._try_out(unsettled, holds_in, moves_points=False)
            for relation in unsettled:
                if along.verdict(relation) and not everywhere.is_nearly_general(relation):
                    results[relation] = _WHILE_FIXED
                    texts[relation] = _conditional_text(relation, fixed, movers, along, everywhere)
        notes = self._kept_sizes()
        if not all(result is True for result in results.values()):
            notes = self._special_types() + self._tangents_at_numbers() + notes
        answer = {**_combined(results), "moved": fixed + movers}
        if _WHILE_FIXED in results.values():
            answer["fixed"] = fixed
        return {**answer, "trials": everywhere.tried, "explanation": " ".join([*texts.values(), *notes])}

    # ------------------- What is free -------------------

    def _records_in_figure(self) -> List["Construction"]:
        return [part for part in self._figure if part.get_class_name() == "Construction"]

    def _free_points(self) -> List[Any]:
        """The points that nothing places: no construction, no slider, no arc that they are an end of."""
        placed = {id(output) for record in self._records_in_figure() for output in record.live_outputs()}
        for part in self._figure:
            if part.get_class_name() == "CircleArc":
                placed.update((id(part.point1), id(part.point2)))
        points = [part for part in self._figure if part.get_class_name() == "Point"]
        return [point for point in points if id(point) not in placed and not point.has_definition]

    @staticmethod
    def _is_free_on_its_curve(record: "Construction") -> bool:
        return record.op == _POINT_ON_CURVE and not record.parameter_names()

    def _points_on_curves(self) -> List[Any]:
        return [output for record in self._records for output in record.live_outputs()]

    def _sliders_read(self) -> List[Any]:
        """The sliders that something in the figure reads."""
        sliders = [part for part in self._figure if part.get_class_name() == "Parameter"]
        others = [part for part in self._figure if part.get_class_name() != "Parameter"]
        names = {str(name) for part in others if hasattr(part, "parameter_names") for name in part.parameter_names()}
        return [slider for slider in sliders if slider.name in names and slider.min < slider.max]

    # ------------------- Trials -------------------

    def _try_out(self, relations: Sequence[str], holds_in: Check, moves_points: bool) -> "_Trials":
        """The relations at a dozen random places, and at as many again if one fails only once."""
        trials = _Trials()
        present, start, started = self._present_places(), self._trial.state(), time.time()
        with as_namespace(self._trial):
            for number in range(2 * _TRIALS):
                is_late = time.time() - started > _MOST_SECONDS and trials.tried >= _LEAST_TRIALS
                if is_late or (number >= _TRIALS and not trials.has_a_single_failure):
                    break
                found = self._one_trial(present, start, holds_in, moves_points)
                if found is not None:
                    places, holds = found
                    trials.add(self._places_text(places), [relation for relation in relations if not holds[relation]])
        return trials

    def _one_trial(
        self, present: _Places, start: Any, holds_in: Check, moves_points: bool
    ) -> Optional[Tuple[_Places, Dict[str, bool]]]:
        """Random places where everything is defined, and which relations hold there."""
        for draw in range(_DRAWS):
            places = self._random_places(present, 0.5**draw, moves_points)
            holds = self._holds_at(places, present, start, holds_in)
            if holds is not None:
                return places, holds
        return None

    def _present_places(self) -> _Places:
        return _Places(
            [(float(point.x), float(point.y)) for point in self._points],
            [parameter_of(record.params) for record in self._records],
            [float(slider.value) for slider in self._sliders],
        )

    def _random_places(self, present: _Places, reach: float, moves_points: bool) -> _Places:
        size = self._size()

        def around(value: float) -> float:
            return value + self._random.uniform(-size, size)

        parameters: List[float] = []
        for record, value in zip(self._records, present.parameters):
            low, high = parameter_range(input_values(record.inputs), value)
            parameters.append(
                self._random.uniform(value - size if low is None else low, value + size if high is None else high)
            )
        points = present.points
        for _ in range(_DRAWS if moves_points else 0):
            points = [(around(x), around(y)) for x, y in present.points]
            if not _has_flat_corner(points):
                break
        anywhere = _Places(
            points,
            parameters,
            [self._random.uniform(float(slider.min), float(slider.max)) for slider in self._sliders],
        )
        places = present.towards(anywhere, reach)
        places.sliders = [self._on_whole_steps(*pair) for pair in zip(self._sliders, places.sliders)]
        return places

    @staticmethod
    def _on_whole_steps(slider: Any, value: float) -> float:
        """The value, for a slider of whole numbers (a number of sides, say) a whole number too."""
        numbers = [float(number) for number in (slider.value, slider.min, slider.step)]
        is_whole = all(number == round(number) for number in numbers)
        return float(snap_to_step(value, slider.min, slider.max, slider.step)) if is_whole else value

    def _size(self) -> float:
        """How large the figure is."""
        places = [(float(part.x), float(part.y)) for part in self._figure if part.get_class_name() == "Point"]
        (left, right), (bottom, top) = extent(places)
        radii = [float(part.radius) for part in self._figure if part.get_class_name() == "Circle"]
        return max([right - left, top - bottom] + radii) or 1.0

    def _holds_at(self, places: _Places, present: _Places, start: Any, holds_in: Check) -> Optional[Dict[str, bool]]:
        """Which relations hold there; None if the figure does not get there whole, or two points nearly meet.

        An intersection that vanished on the way may come back as another one, and between two points
        that nearly meet rounding decides.
        """
        self._trial.return_to(start)
        steps = _STEPS if self._trial.remembers else 1
        for step in range(1, steps + 1):
            self._go_to(present.towards(places, step / steps) if step < steps else places)
            if any(is_undefined(drawable) for drawable in self._defined):
                return None
        return None if _close_pairs(self._all_points) - self._close_now else holds_in(self._objects)

    def _go_to(self, places: _Places) -> None:
        for point, (x, y) in zip(self._points, places.points):
            self._trial.copy_of(point).update_position(x, y)
        for record, parameter in zip(self._records, places.parameters):
            copy = self._trial.copy_of(record)
            copy.params = {**copy.params, "parameter": parameter}
        if self._points or self._records:
            self._trial.settle()
        if self._sliders:
            self._trial.move_sliders({slider.name: value for slider, value in zip(self._sliders, places.sliders)})

    # ------------------- Words -------------------

    def _places_text(self, places: _Places) -> str:
        texts = [f"{point.name} = ({x:.4g}, {y:.4g})" for point, (x, y) in zip(self._points, places.points)]
        texts += [
            f"{point.name} at {value:.4g} on its curve"
            for point, value in zip(self._points_on_curves(), places.parameters)
        ]
        texts += [f"{slider.name} = {value:.4g}" for slider, value in zip(self._sliders, places.sliders)]
        more = len(texts) - _PLACES_LISTED
        return ", ".join(texts[:_PLACES_LISTED]) + (f" and {more} more" if more > 0 else "")

    def _special_types(self) -> List[str]:
        """The polygons that are something special now and were not at the random places, the largest ones."""
        moved = {id(point) for point in self._points}
        found: List[Tuple[int, str]] = []
        for polygon in self._managers.drawables.get_all():
            if polygon.get_class_name() not in POLYGON_CLASSES:
                continue
            types = [name for name in polygon.get_type_names() if name in _SPECIAL_TYPES]
            corners = [point for point in polygon.get_vertices() if id(point) in moved]
            if types and len(corners) >= _CORNERS_OF_A_TYPE:
                text = (
                    f"{polygon.name} is of the type {' and '.join(types)} now but was not at the random places, so "
                    "this does not tell whether the relation holds for every such figure."
                )
                found.append((len(corners), text))
        most = max((corners for corners, _ in found), default=0)
        return [text for corners, text in found if corners == most][:_TYPES_LISTED]

    def _tangents_at_numbers(self) -> List[str]:
        """The tangents and normals that keep their place on the curve while a point beside them moves."""
        kept = [
            record.shown_name
            for record in self._records_in_figure()
            if record.op in _LINES_AT_A_PLACE and not record.parameter_names()
        ]
        if not kept:
            return []
        return [
            f"The place of {', '.join(kept)} on its curve is a number and was kept; to move it together with a "
            "point there, give both the same slider."
        ]

    def _kept_sizes(self) -> List[str]:
        placed = {id(output) for record in self._records_in_figure() for output in record.live_outputs()}
        circles = [part for part in self._figure if part.get_class_name() == "Circle" and not part.radius_expression]
        ellipses = [part for part in self._figure if part.get_class_name() == "Ellipse"]
        kept = [part.name for part in circles + ellipses if id(part) not in placed]
        texts = [f"The size of {', '.join(kept)} was kept."] if kept else []
        sliders = {slider.name for slider in self._sliders}
        graphs = [
            part.name
            for part in self._figure
            if part.get_class_name() in _GRAPHS and not sliders & set(part.parameter_names())
        ]
        return texts + ([f"The formula of {', '.join(graphs)} was kept."] if graphs else [])
