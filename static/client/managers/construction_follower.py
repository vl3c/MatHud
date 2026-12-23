"""Keeps constructed objects in step with the points they are constructed from.

After every change the canvas asks for one settle: each construction record
(drawables/construction.py) computes its formula again from where its inputs are now, and its
points and circles move there. Records settle in the order they were made, so a midpoint of a
midpoint is up to date in one pass.

A constructed object stays an ordinary object. Moved by itself, or given numbers with
update_point, it is free from then on: its record is dropped, as it is when an input is deleted.
Moved together with its inputs (a triangle and its midpoints, turned as one) it goes on
following, since it is where its construction puts it.

Where a construction does not exist (the circumcircle of three points on one line) its objects
are hidden at their last places, and return when it exists again.

What happened is kept in short notes, which the result of the tool call that caused it carries
(tools/result_processor.py), so that the model knows what moved, froze or disappeared.

No browser imports.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

from drawables.construction import Construction
from drawables.undefined import is_or_stands_on, is_undefined, note_hidden_by_construction
from managers.intersection_tracker import IntersectionTracker
from managers.point_lookup import is_rounded_to
from managers.standing_points import StandingPoints
from utils.geometry.constructions import (
    CONSTRUCTIONS,
    Values,
    compute_construction,
    figure_size,
    input_values,
    same_places,
)
from utils.geometry.followed_intersections import FOLLOWED_FIGURES, figure_signature, paired
from utils.geometry.intersections.drawn_shapes import POLYGON_CLASSES
from utils.geometry.points_on_curves import POINT_CURVES, parameter_name
from utils.geometry.tangents import TANGENT_CURVES

if TYPE_CHECKING:
    from drawables.point import Point
    from managers.drawables_container import DrawablesContainer
    from managers.parameter_manager import ParameterManager
    from view.canvas import Canvas

# How far a moved output may be from its construction's place, for the size of the figure, and
# still count as put there with it (rotating a figure leaves rounding errors).
_SAME_PLACE = 1e-6
# The same for the size of the coordinates themselves, for small figures far from the origin.
_COORDINATE_ROUNDING = 1e-12
# The classes of what constructions are computed from and of what they place
_PARTS = tuple(dict.fromkeys(("Point", "Circle", *FOLLOWED_FIGURES, *POINT_CURVES)))
# How many moved objects a note lists before it only counts them.
_OBJECTS_LISTED = 6

# How a construction on points reads in a note: "the midpoint of A and B".
_DESCRIPTIONS: Dict[str, str] = {
    "midpoint": "the midpoint of {0} and {1}",
    "perpendicular_bisector": "the perpendicular bisector of {0} and {1}",
    "perpendicular_foot": "the foot of the perpendicular from {0} to the line {1}{2}",
    "angle_bisector": "the bisector of the angle {1}{0}{2}",
    "parallel_line": "the parallel to {1}{2} through {0}",
    "circumcircle": "the circumcircle of {0}, {1} and {2}",
    "incircle": "the incircle of {0}, {1} and {2}",
}


def inputs_signature(inputs: Sequence[Any]) -> str:
    """A text that changes when any of the objects moves or changes its shape."""
    return repr([figure_signature(value) for value in input_values(inputs)])


def describe_construction(record: Construction) -> str:
    """'the midpoint of A and B', 'the circumcircle of A, B and C'."""
    if record.op == "intersection":
        extended = record.params.get("extended") or ()
        first, second = (
            ("the line " if position in extended else "") + _figure_name(figure)
            for position, figure in enumerate(paired(record.inputs))
        )
        return f"the intersection of {first} and {second}"
    if record.op in ("tangent_line", "normal_line"):
        [curve] = record.inputs
        kind = "tangent to" if record.op == "tangent_line" else "normal of"
        return f"the {kind} {curve.name} at {TANGENT_CURVES[curve.get_class_name()]} = {_shown_parameter(record)}"
    if record.op == "point_on_curve":
        curve = "".join(str(part.name) for part in record.inputs)
        return f"the point on {curve} at {parameter_name(record.inputs)} = {_shown_parameter(record)}"
    text = _DESCRIPTIONS[record.op].format(*(drawable.name for drawable in record.inputs))
    if "Circle" in CONSTRUCTIONS[record.op].outputs and record.outputs[1] is None:
        return f"the centre of {text}"  # its circle was deleted
    return text


def _shown_parameter(record: Construction) -> str:
    given = record.params.get("parameter") or 0
    return given if isinstance(given, str) else f"{given:.6g}"


def _figure_name(figure: Any) -> str:
    """AB for the line through A and B, the name of any other object."""
    return "".join(str(point.name) for point in figure) if isinstance(figure, tuple) else str(figure.name)


class ConstructionFollower:
    """Settles the constructions of one canvas after each change."""

    def __init__(
        self, canvas: "Canvas", drawables: "DrawablesContainer", parameter_manager: "ParameterManager"
    ) -> None:
        self.canvas = canvas
        self.drawables = drawables
        self.parameter_manager = parameter_manager
        # While a run of moves is under way: settling waits for the last of them
        self.held: bool = False
        self._notes: List[str] = []
        self._moved: Dict[int, Any] = {}
        # Coordinates a tool call gave a constructed point, by the point's identity, until settled
        self._given: Dict[int, Tuple[float, float]] = {}
        # The points a call moved by themselves, not with a figure, until settled
        self._moved_alone: Set[int] = set()
        # The objects that a change moved and their construction put back where they were
        self._put_back: Set[int] = set()
        self._standing_points = StandingPoints(drawables)
        self._tracker = IntersectionTracker(parameter_manager, self._standing_points)
        self._nearby: bool = False
        self._by_parameter: bool = False

    @property
    def records(self) -> List[Construction]:
        return list(self.drawables.get_by_class_name("Construction"))

    # ------------------------------------------------------------------
    # Records
    # ------------------------------------------------------------------

    def add(
        self, op: str, inputs: Sequence[Any], outputs: Sequence[Any], params: Dict[str, Any], name: str = ""
    ) -> Construction:
        """Make objects follow the points they were constructed from; a restored record keeps its name."""
        name = self.drawables.unique_name(name or f"construction{len(self.records) + 1}")
        record = Construction(name, op, inputs, outputs, params)
        self.drawables.add(record)
        return record

    def attach(self, op: str, inputs: Sequence[Any], point: Any, params: Dict[str, Any]) -> Construction:
        """Let a construction place a free point that is there already.

        What was constructed from the point settles after it from now on. The inputs must not
        depend on the point.
        """
        built_on_it = [
            record for record in self.records if any(id(point) in self._sources_of(part) for part in record.inputs)
        ]
        record = self.add(op, inputs, [point], params)
        self.drawables.move_last("Construction", built_on_it)
        return record

    def remove(self, record: Construction) -> None:
        """Forget a record that another one replaces; its objects stay."""
        self.drawables.remove(record)

    def find(
        self, op: str, inputs: Sequence[Any], params: Dict[str, Any], circle_may_be_gone: bool = False
    ) -> Optional[Construction]:
        """The record of this very construction, with all it placed still there, or None.

        Args:
            circle_may_be_gone: Also accept a record of a circle that was deleted since, whose
                centre is still there
        """
        wanted = self._input_key(op, inputs)
        for record in self.records:
            if (
                record.op == op
                and self._input_key(op, record.inputs) == wanted
                and self._same_params(record.params, params)
                and None not in (record.outputs[:1] if circle_may_be_gone else record.outputs)
                and not record.undefined
                and self._would_be_at(record, inputs)
            ):
                return record
        return None

    @staticmethod
    def _input_key(op: str, inputs: Sequence[Any]) -> List[int]:
        """The inputs' identities, with those whose order does not matter sorted."""
        key = [id(drawable) for drawable in inputs]
        for group in CONSTRUCTIONS[op].interchangeable:
            for position, identity in zip(group, sorted(key[index] for index in group)):
                key[position] = identity
        return key

    @staticmethod
    def _same_params(first: Dict[str, Any], second: Dict[str, Any]) -> bool:
        """Whether both ask for the same construction (which end comes first does not count)."""
        keys = (set(first) | set(second)) - {"mirrored"}
        return all((first.get(key) or None) == (second.get(key) or None) for key in keys)

    def _would_be_at(self, record: Construction, inputs: Sequence[Any]) -> bool:
        """Whether the inputs in this order give the record's outputs (a straight angle has two bisectors)."""
        if record.op != "angle_bisector":
            return True
        try:
            values = compute_construction(record.op, input_values(inputs), record.params)
        except ValueError:
            return False
        return bool(same_places(values, record.output_values(), self._tolerance(record)))

    def record_placing(self, drawable: Any) -> Optional[Construction]:
        for record in self.records:
            if record.places(drawable):
                return record
        return None

    def depends_on(self, drawable: Any, source: Any) -> bool:
        """Whether a construction places the drawable from the source, directly or through other objects."""
        return drawable is not source and id(source) in self._sources_of(drawable)

    def places_any_part_of(self, name: str) -> bool:
        """Whether an object of that name is constructed, or stands on something that is."""
        constructed = {id(output) for record in self.records for output in record.live_outputs()}
        return any(
            drawable.name == name and is_or_stands_on(drawable, lambda part: id(part) in constructed)
            for drawable in self.drawables.get_all()
        )

    def note_given(self, point: Any, x: float, y: float) -> None:
        """A call gave a constructed point these coordinates, as rounded as the model writes them.

        If the construction puts it there anyway (the model worked out where the midpoint has to
        go), it goes on following; otherwise it is free there.
        """
        if self.record_placing(point) is not None:
            self._given[id(point)] = (float(x), float(y))

    def note_moved_alone(self, point: Any) -> None:
        """A call moves this very point: on a curve it slides, while a figure takes its corners along."""
        self._moved_alone.add(id(point))

    def _free(self, record: Construction, reason: str) -> None:
        """Drop the record; its objects stay where they are, on the canvas and visible."""
        self.drawables.remove(record)
        outputs = record.live_outputs()
        if record.undefined:
            reason += "; shown again at the last place" if len(outputs) == 1 else "; shown again at their last places"
        for output in outputs:
            if not getattr(output, "has_definition", False):
                output.undefined = False
        if outputs:
            verb = "no longer follows" if len(outputs) == 1 else "no longer follow"
            self._notes.append(f"{self._names(outputs)} {verb} as {describe_construction(record)}: {reason}.")

    # ------------------------------------------------------------------
    # Settling
    # ------------------------------------------------------------------

    def settle(self, live: bool = False, nearby: bool = False, by_parameter: bool = False) -> bool:
        """Put every constructed object where its construction says; never raises.

        Args:
            live: A slider drag or an animation frame, whose changes nobody has to be told
            nearby: The change is a small one of a live run, so that intersections of curves may be
                looked for near their last places, which is quick
            by_parameter: Nothing but the value of parameters changed since the last time

        Returns:
            Whether anything moved, was hidden, shown or freed
        """
        if self.held:
            return False
        records = self.records
        if not records and not self.drawables.CircleArcs:
            self._moved_alone.clear()
            return False
        self._nearby, self._by_parameter = nearby, by_parameter
        notes_before = len(self._notes)
        moved: Dict[int, Any] = {}
        # One pass is enough unless an arc's end, carried with its circle, is an input of an
        # earlier record; no chain is longer than the records are many.
        passes = len(records) + 1 if self.drawables.CircleArcs else 1
        for _ in range(passes):
            moved_now = self._settle_once()
            moved.update(moved_now)
            if not moved_now:
                break
        points = {key for key, drawable in moved.items() if drawable.get_class_name() == "Point"}
        if points:
            self.parameter_manager.refresh_segments_on(points)
        self._note_kept_places()
        self._moved_alone.clear()
        changed = bool(moved) or len(self._notes) > notes_before
        if live:
            del self._notes[notes_before:]
        else:
            self._moved.update({key: drawable for key, drawable in moved.items() if key not in self._put_back})
        self._put_back.clear()
        return changed

    def _note_kept_places(self) -> None:
        """Say which points given coordinates go on following, and forget the coordinates."""
        if self._given:
            for record in self.records:
                kept = [output for output in record.live_outputs() if id(output) in self._given]
                if kept:
                    verb = "goes" if len(kept) == 1 else "go"
                    self._notes.append(f"{self._names(kept)} {verb} on following as {describe_construction(record)}.")
        self._given = {}

    def _settle_once(self) -> Dict[int, Any]:
        """One pass over the records and the arcs; the objects it moved, by identity."""
        moved: Dict[int, Any] = {}
        self._tracker.begin(self.records, self._nearby, self._by_parameter)
        on_canvas = {id(drawable) for name in _PARTS for drawable in self.drawables.get_by_class_name(name)}
        for record in self.records:
            try:
                self._settle_record(record, on_canvas, moved)
            except Exception as exc:
                print(f"Warning: {record.name} ({record.op}) could not follow: {exc}")
        for arc in self.drawables.CircleArcs:
            self._carry_arc(arc, moved)
        return moved

    def _settle_record(self, record: Construction, on_canvas: Set[int], moved: Dict[int, Any]) -> None:
        for drawable in record.inputs:
            if drawable.get_class_name() == "CircleArc":
                self._carry_arc(drawable, moved)  # before the record looks where it is
        self._forget_deleted_outputs(record, on_canvas)
        if record.beside:
            self._standing_points.take_the_other(record)
        outputs = record.live_outputs()
        gone = [drawable for drawable in record.inputs if id(drawable) not in on_canvas]
        if gone or not outputs:
            self._free(record, f"{self._names(gone)} was deleted")
        elif any(getattr(output, "has_definition", False) for output in outputs):
            self._free(record, "defined by parameters now")
        elif record.output_values() != record.placed and not self._accept_moved(record):
            self._free(record, "moved on its own" if len(outputs) == 1 else "moved on their own")
        else:
            self._place(record, moved)
            if record.op == "intersection" and not (record.undefined or self._nearby):
                self._standing_points.note_beside(record, self.records)

    @staticmethod
    def _forget_deleted_outputs(record: Construction, on_canvas: Set[int]) -> None:
        for index, output in enumerate(record.outputs):
            if output is not None and id(output) not in on_canvas:
                record.outputs[index] = None
                record.placed[index] = None

    def _accept_moved(self, record: Construction) -> bool:
        """Whether outputs that something else moved are still where the construction puts them.

        They are after the whole figure was moved, or when the construction has them there with
        other parameters (a bisector made longer about its middle), which the record then keeps.
        """
        if record.undefined and record.hidden_from != inputs_signature(record.inputs):
            if self._tracker.tracks(record):
                self._tracker.carry_hidden(record)
            return True  # moved with its figure while it was hidden
        if any(is_undefined(drawable) for drawable in record.inputs):
            return False
        inputs, now = input_values(record.inputs), record.output_values()
        if self._is_given_its_place(record):
            return True
        if self._tracker.tracks(record):
            return self._is_on_tracked(record)
        candidates = [record.params]
        refit = CONSTRUCTIONS[record.op].refit
        tolerance = self._tolerance(record)
        try:
            if refit is not None and None not in now:
                candidates.extend(refit(inputs, now, record.params))
        except ValueError:
            pass
        for params in candidates:
            try:
                values = self._compute(record, params)
            except ValueError:
                continue
            if same_places(values, now, tolerance):
                record.params = dict(params)
                return True
        return self._slid(record, inputs)

    def _slid(self, record: Construction, inputs: Sequence[Any]) -> bool:
        """Whether a moved output slides along its curve instead of leaving it, to the nearest place."""
        slide = CONSTRUCTIONS[record.op].slide
        if slide is None or not all(id(output) in self._moved_alone for output in record.live_outputs()):
            return False
        params = slide(inputs, record.output_values(), record.params)
        if params is None:
            return False
        [output] = record.live_outputs()
        try:
            values = self._compute(record, params)
        except ValueError as exc:
            self._given.pop(id(output), None)
            self._notes.append(f"{output.name} stays where it was on its curve: {exc}.")
            return True
        record.params = params
        self._given.pop(id(output), None)
        if values == record.placed:
            self._notes.append(f"{output.name} stays where it was on its curve.")
        else:
            self._notes.append(f"{output.name} slid along its curve and is now {describe_construction(record)}.")
        return True

    def _is_on_tracked(self, record: Construction) -> bool:
        try:
            return bool(self._tracker.accept_moved(record, self._tolerance(record)))
        except ValueError:
            return False

    def _is_given_its_place(self, record: Construction) -> bool:
        """Whether every output that was moved was given, rounded, the place it has here anyway."""
        try:
            values = self._compute(record, record.params)
        except ValueError:
            return False
        moved = False
        for output, value, placed in zip(record.outputs, values, record.placed):
            if output is None or Construction.values_of(output) == placed:
                continue
            given = self._given.get(id(output))
            if given is None or not all(is_rounded_to(number, asked) for number, asked in zip(value, given)):
                return False
            moved = True
        return moved

    def _place(self, record: Construction, moved: Dict[int, Any]) -> None:
        """Write the construction's numbers into its outputs, or hide them where it does not exist."""
        try:
            for drawable in record.inputs:
                if is_undefined(drawable):
                    raise ValueError(f"{drawable.name} is not defined")
            values = self._compute(record, record.params)
        except ValueError as exc:
            self._hide(record, str(exc))
            return
        returned = record.undefined
        record.undefined = False
        self._tracker.forget_hidden(record)
        for index, output in enumerate(record.outputs):
            if output is None:
                continue
            output.undefined = False
            if Construction.values_of(output) != values[index]:
                self._write(output, values[index])
                moved[id(output)] = output
                if values[index] == record.placed[index]:
                    self._put_back.add(id(output))
            record.placed[index] = Construction.values_of(output)
        if returned:
            self._notes.append(f"{self._subject(record)} {self._are(record)} shown again.")

    def _hide(self, record: Construction, reason: str) -> None:
        note_hidden_by_construction()
        record.placed = record.output_values()
        if not record.undefined:
            self._notes.append(
                f"{self._subject(record)} {self._are(record)} hidden now, because {reason}; "
                f"changing the figure so that it exists again brings it back."
            )
        self._tracker.note_hidden(record)
        record.undefined = True
        record.hidden_from = inputs_signature(record.inputs)
        for output in record.live_outputs():
            output.undefined = True

    @staticmethod
    def _write(output: Any, values: Values) -> None:
        if output.get_class_name() == "Circle":
            output.radius = values[0]
        else:
            output.update_position(*values)

    def _compute(self, record: Construction, params: Dict[str, Any]) -> List[Values]:
        """The construction's numbers for where its inputs are now.

        Raises:
            ValueError: If it does not exist there
        """
        if self._tracker.tracks(record):
            return [self._tracker.place(record)]
        return list(compute_construction(record.op, input_values(record.inputs), params))

    def _tolerance(self, record: Construction) -> float:
        places = [values for values in record.output_values() if values is not None]
        for part in record.inputs:
            places.extend(self._extent(part))
        largest: float = max((abs(value) for values in places for value in values), default=0.0)
        size: float = figure_size(places)
        return _SAME_PLACE * size + _COORDINATE_ROUNDING * largest

    @staticmethod
    def _extent(part: Any) -> List[Tuple[float, float]]:
        """Points that show how large an input is."""
        class_name = part.get_class_name()
        if class_name == "Point":
            return [(part.x, part.y)]
        if class_name == "CircleArc":
            return [(part.center_x - part.radius, part.center_y), (part.center_x + part.radius, part.center_y)]
        if class_name in ("Circle", "Ellipse"):
            radius = part.radius if class_name == "Circle" else max(part.radius_x, part.radius_y)
            return [(part.center.x - radius, part.center.y), (part.center.x + radius, part.center.y)]
        if class_name in POLYGON_CLASSES:
            return [(point.x, point.y) for point in part.get_vertices()]
        return [(0.0, 0.0), (1.0, 1.0)]  # a curve given by functions has no size: one unit

    # ------------------------------------------------------------------
    # Arcs stay on circles that follow
    # ------------------------------------------------------------------

    def _carry_arc(self, arc: Any, moved: Dict[int, Any]) -> None:
        """Keep an arc's ends on its circle when the circle moved or its radius changed.

        Each end keeps its direction from the centre. An end stays where it is when something
        else placed it: the change itself (a corner of the figure that was moved), its own
        construction or parameters; and when the circle depends on it.
        """
        circle = arc.circle
        if circle is None or is_undefined(circle):
            return
        center, radius = circle.center, circle.radius
        old_x, old_y, old_radius = arc.center_x, arc.center_y, arc.radius
        if (center.x, center.y, radius) == (old_x, old_y, old_radius):
            arc.settled_ends = arc.end_places()
            return
        for point, settled in zip((arc.point1, arc.point2), arc.settled_ends):
            if (point.x, point.y) != settled or not self._is_carried(point, circle):
                continue
            if abs(math.hypot(point.x - center.x, point.y - center.y) - radius) <= _SAME_PLACE * radius:
                continue  # on the circle already, as a corner on the axis of a reflection is
            dx, dy = point.x - old_x, point.y - old_y
            distance = math.hypot(dx, dy)
            if distance == 0 or abs(distance - old_radius) > _SAME_PLACE * old_radius:
                continue
            point.update_position(center.x + dx * (radius / distance), center.y + dy * (radius / distance))
            moved[id(point)] = point
        arc.sync_with_circle()
        arc.settled_ends = arc.end_places()

    def _is_carried(self, point: "Point", circle: Any) -> bool:
        if point.has_definition or self.record_placing(point) is not None:
            return False
        return not self.depends_on(circle, point)

    def _sources_of(self, drawable: Any) -> Set[int]:
        """The drawable, what it is built on and every input they were constructed from, by identity."""
        sources = self._parts_of(drawable)
        for record in reversed(self.records):
            if any(id(output) in sources for output in record.live_outputs()):
                for part in record.inputs:
                    sources.update(self._parts_of(part))
        return sources

    def _parts_of(self, drawable: Any) -> Set[int]:
        """An object with a circle's centre, an arc's ends and circle, or a polygon's corners, by identity."""
        parts = {id(drawable)}
        if drawable.get_class_name() in POLYGON_CLASSES:
            parts.update(id(point) for point in drawable.get_vertices())
        for attribute in ("center", "point1", "point2"):
            parts.add(id(getattr(drawable, attribute, drawable)))
        circle = getattr(drawable, "circle", None)
        return parts if circle is None else parts | self._parts_of(circle)

    # ------------------------------------------------------------------
    # Notes for the tool result
    # ------------------------------------------------------------------

    def note(self, text: str) -> None:
        self._notes.append(text)

    def clear_notes(self) -> None:
        self._notes = []
        self._moved = {}

    def take_notes(self) -> List[str]:
        """What followed, was freed, hidden or shown since the notes were taken last."""
        notes = self._notes + self._moved_notes()
        self.clear_notes()
        return notes

    def _moved_notes(self) -> List[str]:
        shown = [drawable for drawable in self._moved.values() if not is_undefined(drawable)]
        if not shown:
            return []
        listed = [self._place_text(drawable) for drawable in shown[:_OBJECTS_LISTED]]
        more = len(shown) - len(listed)
        return [f"Moved along: {', '.join(listed)}{f' and {more} more' if more else ''}."]

    @staticmethod
    def _place_text(drawable: Any) -> str:
        if drawable.get_class_name() == "Circle":
            return f"{drawable.name} (radius {drawable.radius:.6g})"
        return f"{drawable.name} ({drawable.x:.6g}, {drawable.y:.6g})"

    def _subject(self, record: Construction) -> str:
        return f"{self._names(record.live_outputs())} ({describe_construction(record)})"

    @staticmethod
    def _are(record: Construction) -> str:
        return "is" if len(record.live_outputs()) == 1 else "are"

    @staticmethod
    def _names(drawables: Sequence[Any]) -> str:
        names = [str(drawable.name) for drawable in drawables]
        return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)
