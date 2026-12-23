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
from expressions.compiled_expression import parameter_values, set_parameter_values
from managers.standing_points import is_same_pair
from utils.geometry.constructions import input_values
from utils.geometry.figure_motions import Pose, motion_between, pose_of
from utils.geometry.followed_intersections import (
    crossings_now,
    figure_signature,
    is_at,
    is_told_by_position,
    overlap_now,
    paired,
    walk_now,
)
from utils.geometry.intersections.curve_shapes import pair_size
from utils.geometry.intersections.tolerances import Point2, distance_between, round_pair
from utils.geometry.intersections.walks import Crossing, Walk
from utils.geometry.intersections_that_stay import Others, has_two_in_one, is_doubled, the_touch
from utils.geometry.tracked_intersections import (
    Track,
    carried,
    matched,
    moved_a_little,
    moved_surely,
    only_near_labels,
    parted,
    seen_from_line,
    tracks_of,
    unmarked_taken,
    with_marks_of,
)

if TYPE_CHECKING:
    from managers.parameter_manager import ParameterManager
    from managers.standing_points import StandingPoints

# Values of a slider's range for which places are remembered
_REMEMBERED_STEPS = 1000
# The part of the walk in which a place is looked for that the search stepped over
_MISSED_REACH = 0.025
# How many earlier states of a pair are kept, for a figure that comes back to one of them
_EARLIER_KEPT = 6
# Where between two values of a slider it is looked whether an intersection stays, and how exactly
_PARTS_OF_THE_WAY = (0.381966, 0.723607)
_SAME_HEIGHT = 1e-6
# Instead of the label of the point before, for the first one of the walk
_FIRST = -1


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
        poses: Where the two objects were
        tracks: The intersections, in the order of the walk
        direction: The way a line that a graph crosses pointed then (Walk.direction)
        count: How many intersections there were, with the ones that are not tracked; 0 if not known
        searched: Whether all the intersections were looked at, not only those near the last places
        jumped: Whether a point went over to another intersection when its own vanished
        is_sure: Whether it is certain which point belongs where: False after a large jump
        memory: The pairs for other slider values
        earlier: Pairs before this one that are sure and have no point hidden, the last one first
    """

    def __init__(
        self,
        signature: str,
        values: Dict[str, float],
        poses: Sequence[Pose],
        tracks: Sequence[Track],
        direction: Optional[Point2],
        memory: _Memory,
        count: int = 0,
        searched: bool = True,
    ) -> None:
        self.signature = signature
        self.values = values
        self.poses = list(poses)
        self.tracks = list(tracks)
        self.direction = direction
        self.count = count
        self.searched = searched
        self.jumped = False
        self.is_sure = True
        self.memory = memory
        self.earlier: List["TrackedPair"] = []

    def __deepcopy__(self, memo: Dict[int, Any]) -> "TrackedPair":
        return self

    def track(self, label: int) -> Optional[Track]:
        for track in self.tracks:
            if track.label == label:
                return track
        return None

    def with_tracks(self, tracks: Sequence[Track]) -> "TrackedPair":
        """The same state with other points marked: what was before says nothing about them."""
        return TrackedPair(
            self.signature, self.values, self.poses, tracks, self.direction, _Memory(), self.count, self.searched
        )

    def has_hidden(self) -> bool:
        return any(track.label is not None and not track.alive for track in self.tracks)

    def lost_track(self) -> bool:
        """Whether the places alone no longer tell where every point belongs."""
        return self.jumped or self.has_hidden() or self.has_two_in_one()

    def has_two_in_one(self) -> bool:
        """Whether two points are where the objects touch, and may go on either way."""
        return bool(has_two_in_one(self.tracks))


def with_own_memory(pair: TrackedPair) -> TrackedPair:
    """The same state for a copy of the figure, whose further way the original does not remember."""
    memory = _Memory()
    memory.pairs = dict(pair.memory.pairs)
    copied = TrackedPair(
        pair.signature, pair.values, pair.poses, pair.tracks, pair.direction, memory, pair.count, pair.searched
    )
    copied.jumped, copied.is_sure, copied.earlier = pair.jumped, pair.is_sure, list(pair.earlier)
    return copied


class IntersectionTracker:
    """Finds the places of the constructed points whose intersections are tracked."""

    def __init__(self, parameter_manager: "ParameterManager", standing_points: "StandingPoints") -> None:
        self.parameter_manager = parameter_manager
        self.standing_points = standing_points
        self._records: List[Construction] = []
        self._nearby = False
        self._by_parameter = False
        # The pairs already brought up to date in this pass, each with the walk of its objects
        self._up_to_date: List[Tuple[TrackedPair, Walk]] = []

    @staticmethod
    def tracks(record: Construction) -> bool:
        if record.op != "intersection":
            return False
        return record.tracked is not None or not is_told_by_position(input_values(record.inputs))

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
            if any(other.alive for other in pair.tracks):
                raise ValueError("they no longer cross there")
            overlap = pair.searched and overlap_now(input_values(record.inputs), record.params, walk)
            raise ValueError("they lie on each other" if overlap else "they do not meet")
        size = pair_size(walk.walked, walk.other)
        x, y = round_pair((track.x, track.y), size)
        [last] = record.output_values()
        if last is not None and round_pair(last, size) == [x, y]:
            return last[0], last[1]  # placed with more digits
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
            for crossing in crossings_now(input_values(record.inputs), record.params, walk)
            if distance_between((crossing.x, crossing.y), (place[0], place[1])) <= tolerance
        ]
        if not near:
            missed = walk.crossing_near(Track(walk.parameter_of(*place), place[0], place[1], 0), tolerance)
            if missed is not None and is_at((missed.x, missed.y), (place[0], place[1]), 1.0):
                near = [missed]
        if not near:
            return False
        tracks: List[Track] = list(pair.tracks)
        former = pair.track(label)
        found = [i for i, track in enumerate(tracks) if track.alive and any(track.s == other.s for other in near)]
        if found:
            taken = tracks[found[0]]
            if taken is former:
                return True
            if former is not None:
                tracks[tracks.index(former)] = former.labelled(taken.label)
            tracks[found[0]] = taken.labelled(label)
        else:
            tracks = [track for track in tracks if track is not former]
            tracks.append(tracks_of(near[:1])[0].labelled(label))
            tracks.sort(key=lambda track: track.s)
        self._replace(pair, pair.with_tracks(tracks))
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

    @staticmethod
    def note_hidden(record: Construction) -> None:
        """Write into the record what a saved drawing needs of a hidden point, besides its place:
        which way the walk crosses there, and the point before it in the order of the walk (-1: none).
        """
        pair: Optional[TrackedPair] = record.tracked
        track = pair.track(_label(record)) if pair is not None else None
        if pair is None or track is None or track.alive:
            return  # its intersection is there, only one of the two objects is not defined
        before = [other.label for other in pair.tracks[: pair.tracks.index(track)] if other.label is not None]
        record.params["sign"] = track.sign
        record.params["after"] = before[-1] if before else _FIRST

    @staticmethod
    def forget_hidden(record: Construction) -> None:
        for key in ("sign", "after"):
            record.params.pop(key, None)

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
        values = input_values(record.inputs)
        walk = walk_now(values, record.params)
        signature = repr([figure_signature(value) for value in values])
        if pair is None:
            pair = self._new_pair(record, walk, signature)
        elif pair.signature != signature or not (pair.searched or self._nearby):
            moved = None if self._nearby else self._carried(pair, record, walk, signature)
            pair = self._replace(pair, moved or self._moved_on(pair, record, walk, signature))
        self._up_to_date.append((pair, walk))
        return pair, walk

    def _replace(self, pair: TrackedPair, new: TrackedPair) -> TrackedPair:
        for record in self._records:
            if record.tracked is pair:
                record.tracked = new
        self._up_to_date = [(new if other is pair else other, walk) for other, walk in self._up_to_date]
        return new

    def _carried(self, pair: TrackedPair, record: Construction, walk: Walk, signature: str) -> Optional[TrackedPair]:
        """The pair where a motion of the whole figure took it, from the last state or, once it is
        not sure any more which point is which, from an earlier one; None without such a motion.
        """
        poses = _poses(record)
        starts = [] if pair.signature == signature else [pair]
        if pair.lost_track() or not pair.is_sure:
            starts += pair.earlier
        crossings = crossings_now(input_values(record.inputs), record.params, walk)
        for start in starts:
            motion = motion_between(start.poses, poses)
            if motion is None or (start is pair and motion.is_none()):
                continue  # nothing moved: the whole search tells more than the last places
            tracks = carried(start.tracks, motion, crossings, walk)
            if tracks is None:
                continue
            tracks = self._with_holders(tracks, record, walk)
            values = self._slider_values(record)
            keeps_memory = self._by_parameter or pair.signature == signature
            memory = pair.memory if keeps_memory else _Memory()
            moved = TrackedPair(signature, values, poses, tracks, walk.direction, memory, len(crossings))
            moved.jumped, moved.is_sure = start.jumped, start.is_sure
            return self._remembered(moved, pair)
        return None

    def _remembered(self, moved: TrackedPair, before: TrackedPair) -> TrackedPair:
        """The new pair, noted in the memories."""
        key = self._memory_key(moved.values)
        if before.signature == moved.signature and moved.memory.pairs.get(key) is before:
            moved.memory.pairs[key] = moved  # looked at again, more exactly
        moved.memory.pairs.setdefault(key, moved)
        moved.earlier = before.earlier
        if before.is_sure and before.searched and not before.lost_track():
            # The first one is where the points were placed: it is never forgotten
            moved.earlier = [before, *before.earlier[: _EARLIER_KEPT - 2], *before.earlier[_EARLIER_KEPT - 2 :][-1:]]
        return moved

    def _moved_on(self, pair: TrackedPair, record: Construction, walk: Walk, signature: str) -> TrackedPair:
        values = self._slider_values(record)
        same_state = pair.signature == signature
        memory = pair.memory if self._by_parameter or same_state else _Memory()
        key = self._memory_key(values)
        tracks: Optional[List[Track]] = None
        start = pair
        if self._nearby and not (pair.jumped and key in memory.pairs) and not pair.has_two_in_one():
            tracks = moved_a_little(seen_from_line(pair.tracks, pair.direction, walk.direction)[0], walk)
            if tracks is not None and (_lost_a_holder(pair.tracks, tracks) or self._passed_a_holder(tracks, walk)):
                tracks = None
        searched = tracks is None
        count = pair.count if self._nearby else 0
        if tracks is None:
            if pair.lost_track() or not (self._nearby or same_state):
                # Several places may look as near: a point is where it was for this value of the slider
                start = self._nearest_remembered(
                    pair, values, memory, crossings_now(input_values(record.inputs), record.params, walk)
                )
            tracks, count = self._matched(start, record, walk)
            tracks = self._with_holders(tracks, record, walk)
        if searched and not self._nearby and not same_state:
            tracks = parted(start.tracks, tracks)
        settled = unmarked_taken(tracks, walk, count if searched else None, _shown(record))
        poses = _poses(record)
        moved = TrackedPair(signature, values, poses, settled, walk.direction, memory, count, searched)
        moved.jumped = start.jumped or settled is not tracks
        moved.is_sure = start.is_sure and moved_surely(start.tracks, settled, walk)
        return self._remembered(moved, pair)

    def _matched(self, start: TrackedPair, record: Construction, walk: Walk) -> Tuple[List[Track], int]:
        """The pair's tracks among all the intersections there are now, and how many these are."""
        crossings = self._crossings(start, record, walk)
        tracks, is_sure = seen_from_line(start.tracks, start.direction, walk.direction)
        were_all = 0 < start.count == len(tracks)
        others = Others(tracks, crossings, self._staying(start, tracks, crossings, record, walk), walk)
        found: List[Track] = matched(others.tracks, others.crossings, walk, is_sure, were_all)
        missed = [track for track in found if track.label is not None and not track.alive]
        # Right beside an asymptote the search can step over a place
        added = [
            crossing
            for crossing in (walk.crossing_near(track, (walk.high - walk.low) * _MISSED_REACH) for track in missed)
            if crossing is not None and walk.crosses_at(crossing.s) and not _is_among(crossing, crossings, walk)
        ]
        if added:
            others.add(added)
            found = matched(others.tracks, others.crossings, walk, is_sure, were_all)
        return others.with_stayed(found), len(crossings) + len(added)

    def _crossings(self, start: TrackedPair, record: Construction, walk: Walk) -> List[Crossing]:
        """All the intersections there are now, with those where a point stands, which the search may
        step over when another one is close by.
        """
        found = crossings_now(input_values(record.inputs), record.params, walk)
        for track in start.tracks:
            place = self.standing_points.place_of(track.holder) if track.holder else None
            here = self._crossing_at(place, walk) if place is not None else None
            if here is not None and walk.crosses_at(here.s) and not _is_among(here, found, walk):
                found.append(here)
        return sorted(found, key=lambda crossing: crossing.s)

    @staticmethod
    def _crossing_at(place: Point2, walk: Walk) -> Optional[Crossing]:
        """The crossing at this very place, if there is one."""
        size = pair_size(walk.walked, walk.other)
        here = walk.crossing_near(Track(walk.parameter_of(*place), place[0], place[1], 0), size)
        return here if here is not None and is_at((here.x, here.y), place, size) else None

    # ------------------- Points that stay on their intersections -------------------

    def _staying(
        self,
        start: TrackedPair,
        tracks: Sequence[Track],
        crossings: Sequence[Crossing],
        record: Construction,
        walk: Walk,
    ) -> List[Tuple[int, int]]:
        """The tracks that surely go to a certain crossing, each with it, by their positions.

        They are those where a point that does not follow stands, now as before; where a graph
        always passes a place, whatever the slider's value; and the one place where the objects
        touch, before and now.
        """
        size = pair_size(walk.walked, walk.other)
        has_graph = _has_graph(start.poses)
        staying: List[Tuple[int, int]] = []
        for i, track in enumerate(tracks):
            place: Optional[Point2] = None
            if track.alive and track.holder:
                place = self.standing_points.place_of(track.holder)
            elif track.alive and track.label is not None and has_graph and not is_doubled(tracks, i):
                place = track.x, track.y
            if place is None:
                continue
            taken = [j for _, j in staying]
            there = [
                j
                for j, crossing in enumerate(crossings)
                if j not in taken and is_at((crossing.x, crossing.y), place, size)
            ]
            if there and self._always_meet_at(place, start, record, not track.holder):
                staying.append((i, min(there, key=lambda j: crossings[j].sign != track.sign)))
        if staying:
            in_order = all(first[1] < second[1] for first, second in zip(staying, staying[1:]))
            return staying if in_order or walk.period else staying[:1]
        before, now = the_touch(tracks), the_touch(crossings)
        return [] if before is None or now is None else [(before, now), (before + 1, now + 1)]

    def _always_meet_at(self, place: Point2, start: TrackedPair, record: Construction, is_followed: bool) -> bool:
        """Whether the graphs pass the place on the whole way from the start to now, so that this
        intersection stays while others move; a wave comes back to its places only now and then.

        Args:
            is_followed: The point there follows, and does not show by itself that the place stays
        """
        now = parameter_values()
        changed = {name: value for name, value in start.values.items() if name in now and now[name] != value}
        poses = _poses(record)
        if is_followed and any(not a.only_shifts and a.points != b.points for a, b in zip(poses, start.poses)):
            return False  # a line that moved: where it was on the way is not known
        graphs = [
            (figure, pose.points[0] - before.points[0])
            for figure, pose, before in zip(paired(input_values(record.inputs)), poses, start.poses)
            if pose.only_shifts and before.only_shifts
        ]
        if not (self._by_parameter and changed) and not any(shift for _, shift in graphs):
            return not is_followed  # a graph was drawn anew: there is nothing between before and now
        x, y = place
        try:
            for part in _PARTS_OF_THE_WAY:
                left = 1 - part
                between = {name: value + part * (now[name] - value) for name, value in changed.items()}
                set_parameter_values({**now, **between})
                for graph, shift in graphs:
                    height = graph.function(x + left * shift.real) - left * shift.imag
                    if not abs(height - y) <= _SAME_HEIGHT * max(1.0, abs(x), abs(y)):
                        return False
        except (ValueError, TypeError, ArithmeticError, NameError):
            return False
        finally:
            set_parameter_values(now)
        return True

    def _with_holders(self, tracks: Sequence[Track], record: Construction, walk: Walk) -> List[Track]:
        """The tracks, with the points that stand on the ones that no point follows."""
        following = [output for other in self._records if is_same_pair(other, record) for output in other.outputs]
        points = self.standing_points.visible_except([output for output in following if output is not None])
        size = pair_size(walk.walked, walk.other)
        result: List[Track] = []
        for track in tracks:
            holder = ""
            if track.alive and track.label is None:
                holder = self.standing_points.name_at(points, (track.x, track.y), size)
            if holder:
                points = [point for point in points if point.name != holder]
            result.append(track.held_by(holder) if holder != track.holder else track)
        return result

    def _passed_a_holder(self, tracks: Sequence[Track], walk: Walk) -> bool:
        """Whether a small change took a track away from the point that stands there, which is on both objects still."""
        size = pair_size(walk.walked, walk.other)
        for track in tracks:
            place = self.standing_points.place_of(track.holder) if track.holder else None
            if place is None or is_at((track.x, track.y), place, size):
                continue
            if self._crossing_at(place, walk) is not None:
                return True
        return False

    def _new_pair(self, record: Construction, walk: Walk, signature: str) -> TrackedPair:
        """The pair of points that were just placed, or restored from a saved drawing, together with
        those that follow the same two objects already.
        """
        together: List[Construction] = []
        for other in self._records:
            is_new = other.tracked is None and is_same_pair(other, record)
            if is_new and _label(other) not in [_label(taken) for taken in together]:
                together.append(other)
        before = next((r for r in self._records if r.tracked is not None and is_same_pair(r, record)), None)
        known = self._pair_now(before)[0] if before is not None else None
        tracks = tracks_of(crossings_now(input_values(record.inputs), record.params, walk))
        count = len(tracks)
        if known is not None:
            labels = [_label(other) for other in self._records if other.tracked is known]
            tracks = with_marks_of([track for track in known.tracks if track.label in labels], tracks)
        hidden = [other for other in together if "sign" in other.params]
        for other in together:
            if "sign" not in other.params:
                _put_label(tracks, other, walk)
        for other in _in_order_of_the_walk(hidden, tracks):
            _put_hidden(tracks, other, walk)
        values = self._slider_values(record)
        poses = _poses(record)
        tracks = only_near_labels(self._with_holders(tracks, record, walk), walk)
        pair = TrackedPair(signature, values, poses, tracks, walk.direction, _Memory(), count)
        pair.memory.pairs[self._memory_key(values)] = pair
        for other in together:
            other.tracked = pair
        if known is not None:
            pair.jumped, pair.is_sure = known.jumped, known.is_sure
            self._replace(known, pair)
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

    def _ranges(self, values: Dict[str, float]) -> Dict[str, float]:
        """How long the range of each of these sliders is."""
        parameters = self.parameter_manager.parameters
        return {p.name: float(p.max - p.min) for p in parameters if p.name in values and p.max > p.min}

    def _memory_key(self, values: Dict[str, float]) -> str:
        ranges = sorted(self._ranges(values).items())
        return ",".join(f"{name}:{round(values[name] / size * _REMEMBERED_STEPS)}" for name, size in ranges)

    def _nearest_remembered(
        self, pair: TrackedPair, values: Dict[str, float], memory: _Memory, crossings: Sequence[Crossing]
    ) -> TrackedPair:
        """The pair for the slider values nearest to these: the last one, unless one is as near.

        Where the objects touch and cross close together (the tangent at x = 0.01 of ``x^3``), points
        lose their places for a moment. When the objects touch in one place again, as they did in the
        nearest pair with all points shown, that pair tells which point is there.
        """
        ranges = self._ranges(values)

        def distance(other: TrackedPair) -> float:
            then = other.values
            return sum(abs(values[name] - then.get(name, values[name])) / size for name, size in ranges.items())

        # The one noted last of those that are as near
        remembered = [other for other in reversed(list(memory.pairs.values())) if not other.has_two_in_one()]
        if the_touch(crossings) is not None:
            complete = min((other for other in remembered if not other.has_hidden()), key=distance, default=None)
            if complete is not None and the_touch(complete.tracks) is not None:
                return complete
        nearest = min(remembered, key=distance, default=pair)
        return nearest if pair.has_two_in_one() or distance(nearest) <= distance(pair) else pair


def _poses(record: Construction) -> List[Pose]:
    return [pose_of(figure) for figure in paired(input_values(record.inputs))]


def _has_graph(poses: Sequence[Pose]) -> bool:
    return any(pose.only_shifts for pose in poses)


def _lost_a_holder(before: Sequence[Track], now: Sequence[Track]) -> bool:
    """Whether a small change left a standing point without its track: a line that is upright for a
    moment, say, which another point would be put on when it leans again.
    """
    held = [track.holder for track in now if track.alive]
    return any(track.alive and track.holder and track.holder not in held for track in before)


def _label(record: Construction) -> int:
    return int(record.params.get("which") or 0)


def _shown(record: Construction) -> Optional[Sequence[float]]:
    """The stretch of x that was visible when the point was placed, the middle of the one searched."""
    x_range = record.params.get("x_range")
    if x_range is None:
        return None
    part = (x_range[1] - x_range[0]) / 3
    return x_range[0] + part, x_range[1] - part


def _is_among(crossing: Crossing, crossings: Sequence[Crossing], walk: Walk) -> bool:
    size = pair_size(walk.walked, walk.other)
    return any(is_at((other.x, other.y), (crossing.x, crossing.y), size) for other in crossings)


def _put_label(tracks: List[Track], record: Construction, walk: Walk) -> None:
    """Mark the intersection that a point is on, or keep one that has vanished where the point is."""
    [place] = record.output_values()
    if place is None:
        return
    at, label = (place[0], place[1]), _label(record)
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
    _put_hidden(tracks, record, walk)


def _in_order_of_the_walk(hidden: Sequence[Construction], tracks: Sequence[Track]) -> List[Construction]:
    """The restored records of hidden points, each after the one of the point before it."""
    ordered: List[Construction] = []
    known = [_FIRST, *(track.label for track in tracks if track.label is not None)]
    left = list(hidden)
    while left:
        ready = [record for record in left if record.params.get("after", _FIRST) in known] or left[:1]
        ordered.append(ready[0])
        known.append(_label(ready[0]))
        left.remove(ready[0])
    return ordered


def _put_hidden(tracks: List[Track], record: Construction, walk: Walk) -> None:
    """Keep a vanished intersection where its point is: by its place, but in order among the other points."""
    [place] = record.output_values()
    if place is None:
        return
    s = walk.parameter_of(*place)
    before = record.params.get("after")
    position = 0
    if before is None:
        position = len([track for track in tracks if track.s < s])
    else:
        labels = [track.label for track in tracks]
        position = labels.index(before) + 1 if before in labels else 0
        while position < len(tracks) and tracks[position].label is None and tracks[position].s < s:
            position += 1
    sign = int(record.params.get("sign") or 0)
    tracks.insert(position, Track(s, place[0], place[1], sign, _label(record), alive=False))
