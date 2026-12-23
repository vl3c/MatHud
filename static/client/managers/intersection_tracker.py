"""Tracks the intersections that placed points mark, from one change to the next.

Points placed on the intersections of the same two objects share a ``TrackedPair``: where all the
intersections near them were (utils/geometry/tracked_intersections.py) and for which state of the
two objects. When the objects changed, ConstructionFollower asks for a point's place, and the
tracker moves the whole pair on, once.

What sliders did is taken back exactly: for every value a slider had, the pair remembers where the
intersections were. When a value jumps (an animation starts over, set_parameter), the tracker
starts from the remembered value nearest to the new one instead of the last one. So a wave that
runs along with ``a`` has its points at the same places whenever ``a`` is the same. Any other
change of the two objects ends that memory.

A TrackedPair is never changed, only replaced, so undo copies share it.

No browser imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from drawables.construction import Construction
from utils.geometry.followed_intersections import (
    crossings_now,
    figure_signature,
    is_at,
    is_told_by_position,
    walk_now,
)
from utils.geometry.intersections.curve_shapes import pair_size
from utils.geometry.intersections.tolerances import distance_between, round_pair
from utils.geometry.intersections.walks import Crossing, Walk
from utils.geometry.tracked_intersections import Track, matched, moved_a_little, only_near_labels, tracks_of

if TYPE_CHECKING:
    from managers.parameter_manager import ParameterManager

# Values of a slider's range for which places are remembered
_REMEMBERED_STEPS = 40


class _Memory:
    """The pairs for the slider values they had, by the values in steps; shared by copies."""

    def __init__(self) -> None:
        self.pairs: Dict[str, "TrackedPair"] = {}

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_Memory":
        return self


class TrackedPair:
    """The tracked intersections of two objects in one state of theirs.

    Attributes:
        signature: What the objects were like, to notice a change
        values: The sliders' values then
        tracks: The intersections, in the order of the walk
        searched: Whether all the intersections were looked at, not only those near the last places
        memory: The pairs for other slider values
    """

    def __init__(
        self, signature: str, values: Dict[str, float], tracks: Sequence[Track], searched: bool, memory: _Memory
    ) -> None:
        self.signature = signature
        self.values = values
        self.tracks = list(tracks)
        self.searched = searched
        self.memory = memory

    def __deepcopy__(self, memo: Dict[int, Any]) -> "TrackedPair":
        return self

    def track(self, label: int) -> Optional[Track]:
        for track in self.tracks:
            if track.label == label:
                return track
        return None

    def with_tracks(self, tracks: Sequence[Track]) -> "TrackedPair":
        return TrackedPair(self.signature, self.values, tracks, self.searched, self.memory)


class IntersectionTracker:
    """Finds the places of the constructed points whose intersections are tracked."""

    def __init__(self, parameter_manager: "ParameterManager") -> None:
        self.parameter_manager = parameter_manager
        self._records: List[Construction] = []
        self._nearby = False
        self._by_parameter = False
        # The pairs already brought up to date in this pass, each with the walk of its objects
        self._up_to_date: List[Tuple[TrackedPair, Walk]] = []

    @staticmethod
    def tracks(record: Construction) -> bool:
        if record.op != "intersection":
            return False
        return record.tracked is not None or not is_told_by_position(_values(record))

    def begin(self, records: Sequence[Construction], nearby: bool, by_parameter: bool) -> None:
        """A pass over the records begins, in which the objects of a pair change no more.

        Args:
            nearby: The change is one small step of a slider
            by_parameter: Nothing but sliders changed the objects
        """
        self._records = list(records)
        self._nearby = nearby
        self._by_parameter = by_parameter
        self._up_to_date = []

    def place(self, record: Construction) -> Tuple[float, float]:
        """Where the record's intersection is now.

        Raises:
            ValueError: If it is not there (why, for the middle of a sentence)
        """
        pair, walk = self._pair_now(record)
        track = pair.track(_label(record))
        if track is None or not track.alive:
            meet = any(track.alive for track in pair.tracks)
            raise ValueError("they meet in fewer points" if meet else "they do not meet")
        x, y = round_pair((track.x, track.y), pair_size(walk.walked, walk.other))
        return x, y

    def accept_moved(self, record: Construction, tolerance: float) -> bool:
        """Whether something else moved the record's point onto an intersection, which it then marks."""
        pair, walk = self._pair_now(record)
        [place] = record.output_values()
        label = _label(record)
        if place is None:
            return False
        near = [
            crossing
            for crossing in crossings_now(_values(record), record.params, walk)
            if distance_between((crossing.x, crossing.y), (place[0], place[1])) <= tolerance
        ]
        if not near:
            missed = walk.crossing_near(Track(walk.parameter_of(*place), place[0], place[1], 0), tolerance)
            near = [missed] if missed is not None else []
        if not near:
            return False
        tracks: List[Track] = list(pair.tracks)
        former = pair.track(label)
        found = [i for i, track in enumerate(tracks) if track.alive and any(track.s == other.s for other in near)]
        if found:
            taken = tracks[found[0]]
            if former is not None:
                tracks[tracks.index(former)] = former.labelled(taken.label)
            tracks[found[0]] = taken.labelled(label)
        else:
            tracks = [track for track in tracks if track is not former]
            tracks.append(tracks_of(near[:1])[0].labelled(label))
            tracks.sort(key=lambda track: track.s)
        self._replace(pair, TrackedPair(pair.signature, pair.values, tracks, pair.searched, _Memory()))
        return True

    def carry_hidden(self, record: Construction) -> None:
        """A hidden point was moved with its figure: its intersection is expected where it is now."""
        try:
            pair, walk = self._pair_now(record)
        except ValueError:
            return
        [place] = record.output_values()
        label = _label(record)
        if place is None:
            return
        s = walk.parameter_of(*place)
        tracks = [
            Track(s, place[0], place[1], track.sign, label, alive=False)
            if track.label == label and not track.alive
            else track
            for track in pair.tracks
        ]
        self._replace(pair, pair.with_tracks(tracks))

    # ------------------- Pairs -------------------

    def _pair_now(self, record: Construction) -> Tuple[TrackedPair, Walk]:
        """The record's pair for the present state of its objects, and the walk past the intersections.

        Raises:
            ValueError: If one of the objects has no size, or no place, now
        """
        pair: Optional[TrackedPair] = record.tracked
        for known, known_walk in self._up_to_date:
            if known is pair:
                return known, known_walk
        values = _values(record)
        walk = walk_now(values, record.params)
        signature = repr([figure_signature(value) for value in values])
        if pair is None:
            pair = self._new_pair(record, walk, signature)
        elif pair.signature != signature or not (pair.searched or self._nearby):
            pair = self._replace(pair, self._moved_on(pair, record, walk, signature))
        self._up_to_date.append((pair, walk))
        return pair, walk

    def _replace(self, pair: TrackedPair, new: TrackedPair) -> TrackedPair:
        for record in self._records:
            if record.tracked is pair:
                record.tracked = new
        self._up_to_date = [(new if other is pair else other, walk) for other, walk in self._up_to_date]
        return new

    def _moved_on(self, pair: TrackedPair, record: Construction, walk: Walk, signature: str) -> TrackedPair:
        values = self._slider_values(record)
        same_state = pair.signature == signature
        memory = pair.memory if self._by_parameter or same_state else _Memory()
        tracks: Optional[List[Track]] = None
        if self._nearby:
            tracks = moved_a_little(pair.tracks, walk)
        searched = tracks is None
        if tracks is None:
            start = pair if self._nearby or same_state else self._nearest_remembered(pair, values, memory)
            tracks = self._matched(start.tracks, record, walk)
        moved = TrackedPair(signature, values, tracks, searched, memory)
        key = self._memory_key(values)
        if key not in memory.pairs:
            memory.pairs[key] = moved
        return moved

    @staticmethod
    def _matched(tracks: Sequence[Track], record: Construction, walk: Walk) -> List[Track]:
        """The tracks among all the intersections there are now."""
        crossings = crossings_now(_values(record), record.params, walk)
        found: List[Track] = matched(tracks, crossings, walk)
        missed = [track for track in found if track.label is not None and not track.alive]
        # Right beside an asymptote the search can step over a place
        added = [
            crossing
            for crossing in (walk.crossing_near(track, (walk.high - walk.low) / _REMEMBERED_STEPS) for track in missed)
            if crossing is not None and walk.crosses_at(crossing.s) and not _is_among(crossing, crossings, walk)
        ]
        if not added:
            return found
        found = matched(tracks, sorted([*crossings, *added], key=lambda crossing: crossing.s), walk)
        return found

    def _new_pair(self, record: Construction, walk: Walk, signature: str) -> TrackedPair:
        """The pair of points that were just placed, or restored from a saved drawing."""
        together: List[Construction] = []
        for other in self._records:
            is_new = other.op == record.op and other.tracked is None and _same_objects(other, record)
            if is_new and _label(other) not in [_label(taken) for taken in together]:
                together.append(other)
        tracks = tracks_of(crossings_now(_values(record), record.params, walk))
        for other in together:
            _put_label(tracks, other, walk)
        values = self._slider_values(record)
        pair = TrackedPair(signature, values, only_near_labels(tracks, walk), True, _Memory())
        pair.memory.pairs[self._memory_key(values)] = pair
        for other in together:
            other.tracked = pair
        return pair

    # ------------------- What sliders did -------------------

    def _slider_values(self, record: Construction) -> Dict[str, float]:
        """The sliders the two objects read, or all of them where that cannot be told."""
        names: List[str] = []
        for part in record.inputs:
            for drawable in (part, getattr(part, "center", part)):
                names.extend(drawable.parameter_names() if hasattr(drawable, "parameter_names") else ())
        parameters = self.parameter_manager.parameters
        return {p.name: float(p.value) for p in parameters if p.name in names or not names}

    def _in_steps(self, values: Dict[str, float]) -> Dict[str, float]:
        """The values, each as a number of steps of its slider."""
        steps: Dict[str, float] = {}
        for parameter in self.parameter_manager.parameters:
            if parameter.name in values and parameter.max > parameter.min:
                steps[parameter.name] = values[parameter.name] * _REMEMBERED_STEPS / (parameter.max - parameter.min)
        return steps

    def _memory_key(self, values: Dict[str, float]) -> str:
        return ",".join(f"{name}:{round(step)}" for name, step in sorted(self._in_steps(values).items()))

    def _nearest_remembered(self, pair: TrackedPair, values: Dict[str, float], memory: _Memory) -> TrackedPair:
        """The pair for the slider values nearest to these: the last one, unless one is nearer."""
        now = self._in_steps(values)

        def distance(other: TrackedPair) -> float:
            then = self._in_steps(other.values)
            return sum(abs(step - then.get(name, step)) for name, step in now.items())

        nearest, least = pair, distance(pair)
        for other in memory.pairs.values():
            if distance(other) < least:
                nearest, least = other, distance(other)
        return nearest


def _values(record: Construction) -> List[Any]:
    """The two objects: a point by its place, any other object as it is."""
    return [(part.x, part.y) if part.get_class_name() == "Point" else part for part in record.inputs]


def _label(record: Construction) -> int:
    return int(record.params.get("which") or 0)


def _same_objects(first: Construction, second: Construction) -> bool:
    if len(first.inputs) != len(second.inputs) or any(a is not b for a, b in zip(first.inputs, second.inputs)):
        return False
    return all(first.params.get(key) == second.params.get(key) for key in ("extended", "x_range"))


def _is_among(crossing: Crossing, crossings: Sequence[Crossing], walk: Walk) -> bool:
    size = pair_size(walk.walked, walk.other)
    return any(is_at((other.x, other.y), (crossing.x, crossing.y), size) for other in crossings)


def _put_label(tracks: List[Track], record: Construction, walk: Walk) -> None:
    """Mark the intersection that a point is on, or keep one that has vanished where the point is."""
    [place] = record.output_values()
    if place is None:
        return
    at, label = (place[0], place[1]), _label(record)
    if "sign" not in record.params:  # which only a hidden point has, also one just restored
        size = pair_size(walk.walked, walk.other)
        near = [i for i, track in enumerate(tracks) if track.alive and is_at((track.x, track.y), at, size)]
        free = [i for i in near if tracks[i].label is None]
        if free:
            tracks[free[0]] = tracks[free[0]].labelled(label)
            return
        missed = walk.crossing_near(Track(walk.parameter_of(*at), at[0], at[1], 0), size) if not near else None
        if missed is not None and is_at((missed.x, missed.y), at, size):
            tracks.append(tracks_of([missed])[0].labelled(label))
            tracks.sort(key=lambda track: track.s)
            return
    s = walk.parameter_of(*at)
    position = len([track for track in tracks if track.s < s])
    tracks.insert(position, Track(s, at[0], at[1], int(record.params.get("sign") or 0), label, alive=False))
