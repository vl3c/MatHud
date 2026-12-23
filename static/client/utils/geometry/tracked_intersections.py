"""Keeps the intersections of two objects apart while the objects change.

Two circles meet in at most two points, told apart by a formula. A wave and a line meet in many,
and as the wave slides some leave on one side, others come in, and pairs of neighbours meet and
vanish. So the intersections are *tracked*: after each change, every one of them is matched with
one of the new intersections, all of them together, the way that moves them least and keeps

- their order along the curve,
- the way each crosses (upwards stays upwards, see ``Crossing.sign``).

Those that vanish leave a trace, so that they come back when the change is taken back. A placed
point is one of the tracked intersections, by its label.

Tracked are the labelled ones, those between them, and a few beyond on both sides.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

from utils.geometry.figure_motions import Motion
from utils.geometry.intersections.curve_shapes import pair_size
from utils.geometry.intersections.tolerances import Point2, distance_between
from utils.geometry.intersections.walks import Crossing, Walk

# Tracked intersections without a point beyond the outermost points
_KEPT_BEYOND = 2
# Part of the distance to the next crossing of the same direction, or of the walk without one,
# within which the place after a small change is looked for
_NEARBY_NEIGHBOUR = 0.5
_NEARBY_WALK = 0.1
# The same for the next crossing, which crosses the other way
_NEARLY_NEIGHBOUR = 0.9
# Places looked at for a pair that comes back: evenly over the stretches where one can (all of them
# together, and in each at least), and close to its last place (as parts of the stretch)
_EVEN_LOOKS = 48
_FEWEST_EVEN_LOOKS = 8
_CLOSE_LOOKS = (-0.05, -0.02, -0.005, -0.001, 0.0, 0.001, 0.005, 0.02, 0.05)
_ROUND_LOOKS = 48
_FAR = 1e300
# The cosine of the angle by which a line may turn, and it is sure which way round it is
_SURELY_TURNED = 0.5
# As parts of the cost and of the way of the points otherwise: a graph has turned upside down
_CLEARLY_CHEAPER = 0.5
_CLEARLY_NEARER = 0.25
# How far from where the figure's motion takes it an intersection may be, for the figure's size
_CARRIED_SLACK = 1e-6
# How near each other two intersections are one, for the size of s: where the objects touch, the
# quick search from the last places ends beside the place
_SAME_PLACE = 1e-4
# What it costs to match a crossing with a vanished intersection, as a part of leaving it over
_COMING_BACK = 0.5


class Track:
    """An intersection that is followed: where it is, or was last (``alive`` False).

    ``label`` tells the placed point that marks it; ``holder`` is the name of another point of the
    drawing that stands there, as one does that was there before the intersections were marked.
    """

    def __init__(
        self,
        s: float,
        x: float,
        y: float,
        sign: int,
        label: Optional[int] = None,
        alive: bool = True,
        holder: str = "",
    ) -> None:
        self.s = s
        self.x = x
        self.y = y
        self.sign = sign
        self.label = label
        self.alive = alive
        self.holder = holder

    def at(self, crossing: Crossing) -> "Track":
        return Track(crossing.s, crossing.x, crossing.y, crossing.sign or self.sign, self.label, holder=self.holder)

    def gone(self) -> "Track":
        return Track(self.s, self.x, self.y, self.sign, self.label, alive=False)

    def crossed_from_behind(self) -> "Track":
        return Track(self.s, self.x, self.y, -self.sign, self.label, self.alive, self.holder)

    def labelled(self, label: Optional[int]) -> "Track":
        return Track(self.s, self.x, self.y, self.sign, label, self.alive)

    def held_by(self, holder: str) -> "Track":
        return Track(self.s, self.x, self.y, self.sign, self.label, self.alive, holder)

    @property
    def is_marked(self) -> bool:
        return self.label is not None or bool(self.holder)


def are_one(first: Any, second: Any) -> bool:
    """Whether two tracks or crossings are at the same place, where the objects touch."""
    alive = getattr(first, "alive", True) and getattr(second, "alive", True)
    return bool(alive and abs(first.s - second.s) <= _SAME_PLACE * max(1.0, abs(first.s)))


def tracks_of(crossings: Sequence[Crossing]) -> List[Track]:
    return [Track(crossing.s, crossing.x, crossing.y, crossing.sign) for crossing in crossings]


def only_near_labels(tracks: Sequence[Track], walk: Walk) -> List[Track]:
    """Without the traces that no point waits for, and the intersections far beyond the points."""
    kept = [track for track in tracks if track.alive or track.label is not None]
    if walk.period:
        return kept
    labelled = [index for index, track in enumerate(kept) if track.is_marked]
    if len([track for track in kept if track.alive]) <= len(labelled):
        return kept
    if not labelled:
        return []
    return kept[max(0, labelled[0] - _KEPT_BEYOND) : labelled[-1] + _KEPT_BEYOND + 1]


def with_marks_of(marked: Sequence[Track], tracks: Sequence[Track]) -> List[Track]:
    """The tracks of all the intersections there are, with the labels of these, which are some of
    them; those that have vanished keep their places in the order.
    """
    result = list(tracks)
    position = 0
    for index, track in enumerate(marked):
        there = [i for i, other in enumerate(result) if other.label is None and other.alive and are_one(other, track)]
        if there:
            position = min(there, key=lambda i: result[i].sign != track.sign)
            result[position] = result[position].labelled(track.label)
        else:
            following = min((other.s for other in marked[index + 1 :] if other.alive), default=math.inf)
            while position < len(result) and result[position].s < min(track.s, following):
                position += 1
            result.insert(position, track.gone())
        position += 1
    return result


def seen_from_line(
    tracks: Sequence[Track], before: Optional[Point2], now: Optional[Point2]
) -> Tuple[List[Track], bool]:
    """The tracks for a line that points another way now, and whether it is sure which way round it is.

    A segment reflected, or whose ends passed each other, is the same line pointing back, and its two
    sides have changed places. After a turn by about a right angle nothing tells.
    """
    cosine = 1.0 if before is None or now is None else before[0] * now[0] + before[1] * now[1]
    return _turned_over(tracks) if cosine < 0 else list(tracks), abs(cosine) > _SURELY_TURNED


def _turned_over(tracks: Sequence[Track]) -> List[Track]:
    return [track.crossed_from_behind() for track in tracks]


# ------------------- After the whole figure moved -------------------


def carried(
    tracks: Sequence[Track], motion: Motion, crossings: Sequence[Crossing], walk: Walk
) -> Optional[List[Track]]:
    """The tracks where the motion of both objects takes them; None if there is no intersection for a point."""
    size = pair_size(walk.walked, walk.other)
    result = tracks_of(crossings)
    hidden: List[Track] = []
    for track in tracks:
        if track.label is None:
            continue
        x, y = motion.moved(track.x, track.y)
        if not track.alive:
            hidden.append(
                Track(walk.parameter_of(x, y), x, y, 0 if motion.reflects else track.sign, track.label, False)
            )
            continue
        near = [i for i, place in enumerate(result) if place.label is None and _is_there(place, x, y, size)]
        if not near:
            return None
        index = next((i for i in near if result[i].sign == track.sign), near[0])
        result[index] = result[index].labelled(track.label)
    return only_near_labels(_merged(hidden, result), walk)


def _is_there(place: Track, x: float, y: float, size: float) -> bool:
    return bool(distance_between((place.x, place.y), (x, y)) <= _CARRIED_SLACK * max(size, abs(x), abs(y)))


# ------------------- After any change: with all the new intersections -------------------


def matched(
    tracks: Sequence[Track],
    crossings: Sequence[Crossing],
    walk: Walk,
    sure_of_sides: bool = True,
    were_all: bool = False,
) -> List[Track]:
    """The tracks at the new intersections, which are all there are, in the order of the walk.

    Args:
        sure_of_sides: False if the two sides of the other object may have changed places
        were_all: Whether the tracks were all the intersections there were
    """
    if were_all and _are_as_many(tracks, crossings) and not walk.period:
        return only_near_labels([track.at(crossing) for track, crossing in zip(tracks, crossings)], walk)
    tracks, pairs = _paired(tracks, crossings, walk, sure_of_sides)
    tracks = _points_go_on(tracks, pairs)
    if walk.period and pairs:
        # Turn both lists so that the walk starts at a matched pair: then no stretch lies across the cut
        (i, j), *_ = pairs
        tracks, crossings = [*tracks[i:], *tracks[:i]], [*crossings[j:], *crossings[:j]]
        count, places = len(tracks), len(crossings)
        pairs = sorted(((old - i) % count, (new - j) % places) for old, new in pairs)
    elif walk.period:
        crossings = _turned_to(tracks, crossings, walk)
    result: List[Track] = []
    old_start = new_start = 0
    for position, (old, new) in enumerate([*pairs, (len(tracks), len(crossings))]):
        is_last = position == len(pairs)
        stretch = _matched_stretch(
            tracks[old_start:old],
            crossings[new_start:new],
            walk,
            inner_first=not is_last or not pairs,
            open_end=bool(pairs) and not walk.period and (position == 0 or is_last),
        )
        result.extend(stretch)
        if not is_last:
            result.append(tracks[old].at(crossings[new]))
        old_start, new_start = old + 1, new + 1
    return only_near_labels(result, walk)


def _are_as_many(tracks: Sequence[Track], crossings: Sequence[Crossing]) -> bool:
    """Whether there are as many intersections as before, crossed the same ways: a cubic moved over its line."""
    if len(tracks) != len(crossings):
        return False
    return all(track.alive and _fits(track, crossing) for track, crossing in zip(tracks, crossings))


def _paired(
    tracks: Sequence[Track], crossings: Sequence[Crossing], walk: Walk, sure_of_sides: bool
) -> Tuple[List[Track], List[Tuple[int, int]]]:
    """The tracks, and which of those that are there go to which crossing.

    A graph turned upside down (a slider ``a`` of ``a*(x^2 - 4)`` that passes zero) crosses the other
    way at every place, so the ways are all turned round too where that fits clearly better.
    """
    cost, pairs = _least_movement(tracks, crossings, walk)
    pairs = [(i, j) for i, j in pairs if tracks[i].alive]
    if not walk.may_turn_over or not crossings or (sure_of_sides and _went_on(tracks, crossings, pairs, walk)):
        return list(tracks), pairs
    turned = _turned_over(tracks)
    turned_cost, turned_pairs = _least_movement(turned, crossings, walk)
    turned_pairs = [(i, j) for i, j in turned_pairs if tracks[i].alive]
    kept, turned_kept = (len([i for i, _ in found if tracks[i].label is not None]) for found in (pairs, turned_pairs))
    if turned_kept < kept:
        return list(tracks), pairs
    if pairs or turned_pairs:
        way, turned_way = (
            sum(walk.distance(tracks[i], crossings[j]) for i, j in found) / len(found) if found else math.inf
            for found in (pairs, turned_pairs)
        )
        is_better = turned_cost < cost * (_CLEARLY_CHEAPER if sure_of_sides else 1.0)
        is_better = is_better or (turned_cost < cost and turned_way <= _CLEARLY_NEARER * way)
        return (turned, turned_pairs) if is_better else (list(tracks), pairs)
    # All of them had vanished
    (count, way), (turned_count, turned_way) = (_claims_cost(seen, crossings, walk) for seen in (tracks, turned))
    is_better = turned_count > count or (turned_count == count and turned_way < _CLEARLY_NEARER * way)
    return turned if is_better else list(tracks), []


def moved_surely(before: Sequence[Track], after: Sequence[Track], walk: Walk) -> bool:
    """Whether every point is still shown, and moved less than would take it near another intersection."""
    places = {str(track.label): track for track in before if track.label is not None and track.alive}
    points = [track for track in after if track.label is not None]
    if any(not track.alive or str(track.label) not in places for track in points):
        return False
    alive = [track for track in after if track.alive]
    if len(alive) < 2:
        return True
    way = max((walk.distance(track, places[str(track.label)]) for track in points), default=0.0)
    return bool(way <= _CLEARLY_NEARER * _mean_distance(alive, walk))


def _went_on(
    tracks: Sequence[Track], crossings: Sequence[Crossing], pairs: Sequence[Tuple[int, int]], walk: Walk
) -> bool:
    """Whether every track that was there still is, a short way from its place."""
    if not pairs or len(pairs) < len([track for track in tracks if track.alive]):
        return False
    way = sum(walk.distance(tracks[i], crossings[j]) for i, j in pairs) / len(pairs)
    return bool(way <= _CLEARLY_NEARER * _mean_distance(crossings, walk))


def _claims_cost(tracks: Sequence[Track], crossings: Sequence[Crossing], walk: Walk) -> Tuple[int, float]:
    """How many of the points find a place again, and how far they go."""
    waiting = [track for track in tracks if track.label is not None]
    claims = _claimed_nearest(waiting, crossings, walk)
    return len(claims), float(sum(walk.distance(waiting[i], crossings[j]) for i, j in claims))


def _turned_to(tracks: Sequence[Track], crossings: Sequence[Crossing], walk: Walk) -> List[Crossing]:
    """The crossings of a closed figure from the one on, from which most points find their places again."""
    waiting = [track for track in tracks if track.label is not None]
    best: Tuple[int, float] = (0, 0.0)
    best_turn = 0
    for turn in range(len(crossings)):
        turned = [*crossings[turn:], *crossings[:turn]]
        claims = _claimed_nearest(waiting, turned, walk)
        cost = -len(claims), sum(walk.distance(waiting[i], turned[j]) for i, j in claims)
        if cost < best:
            best, best_turn = cost, turn
    return [*crossings[best_turn:], *crossings[:best_turn]]


def unmarked_taken(
    tracks: List[Track], walk: Walk, count: Optional[int] = None, shown: Optional[Sequence[float]] = None
) -> List[Track]:
    """No point stays hidden while one of the few places where the objects meet has no mark.

    A circle that passes through an ellipse meets it on one side, on both, and then on the other.
    A graph may have many more intersections than points: there it is done when every intersection
    can have a point.

    Args:
        count: The number of all the intersections, one where the objects touch twice, if known
        shown: The stretch of x in which a graph's intersections can be seen, if it is limited: a
            point is not sent out of the picture

    Returns:
        The same list if nothing changed
    """
    labels = len([track for track in tracks if track.is_marked])
    touches = len([1 for first, second in zip(tracks, tracks[1:]) if are_one(first, second)])
    result = tracks
    while walk.period or (count is not None and count - touches <= labels):
        # Where every intersection can have a point, the way it is crossed is no reason against it
        any_way = not walk.period or len([track for track in result if track.alive]) <= labels
        ways = [
            (walk.distance(gone, free), i, j)
            for i, gone in enumerate(result)
            for j, free in enumerate(result)
            if gone.label is not None and not gone.alive and free.alive and not free.is_marked
            if not any(other.is_marked and are_one(other, free) for other in result)
            if walk.period or shown is None or shown[0] <= free.x <= shown[1]
            if any_way or not gone.sign or not free.sign or gone.sign == free.sign
        ]
        if not ways:
            return result
        _, i, j = min(ways, key=lambda way: (result[way[1]].sign != result[way[2]].sign, way))
        result = list(result)
        result[j] = result[j].labelled(result[i].label)
        del result[i]
    return result


def parted(before: Sequence[Track], tracks: List[Track]) -> List[Track]:
    """No point goes to where the objects touch, and another point is, while they cross elsewhere.

    Where they touch there are two intersections in one place, so two points can be matched with it.
    One that comes back takes the only other place instead, and when they are all the points there
    are, both take the only two others.
    """
    gone = [track.label for track in before if track.label is not None and not track.alive]
    free = [
        j
        for j, track in enumerate(tracks)
        if track.alive and not any(other.is_marked and are_one(other, track) for other in tracks)
    ]
    sharing = [
        i
        for i, track in enumerate(tracks)
        if track.alive
        and track.label is not None
        and any(other is not track and other.is_marked and are_one(other, track) for other in tracks)
    ]
    points = [track for track in tracks if track.label is not None]
    leaving = [i for i in sharing if tracks[i].label in gone]
    if not gone and len(sharing) == len(points) == 2:
        leaving = sharing
    if not leaving or len(leaving) != len(free):
        return tracks
    result = list(tracks)
    for i, j in zip(leaving, free):
        result[i], result[j] = tracks[i].labelled(None), tracks[j].labelled(tracks[i].label)
    return result


def _points_go_on(tracks: Sequence[Track], pairs: Sequence[Tuple[int, int]]) -> List[Track]:
    """Where the objects touch, two intersections are one. If only one of them goes on, it is the point's."""
    result = list(tracks)
    going_on = [i for i, _ in pairs]
    for i in going_on:
        for twin in (i - 1, i + 1):
            if not 0 <= twin < len(result) or twin in going_on or result[i].label is not None:
                continue
            if result[twin].alive and result[twin].s == result[i].s:
                result[i], result[twin] = result[i].labelled(result[twin].label), result[twin].labelled(None)
    return result


def _fits(track: Track, crossing: Crossing) -> bool:
    return not track.sign or not crossing.sign or track.sign == crossing.sign


def _least_movement(
    tracks: Sequence[Track], crossings: Sequence[Crossing], walk: Walk
) -> Tuple[float, List[Tuple[int, int]]]:
    """Which track goes to which crossing, as pairs of indices in order, and what that costs."""
    if not tracks or not crossings:
        return 0.0, []
    # Leaving one over costs as much as moving one to the place of its neighbour. Not of the wider
    # spread of the two: when four of six vanish, the two that stay are far apart
    alive = [track for track in tracks if track.alive]
    if len(alive) < 2:
        alive = [track for track in tracks if track.alive or track.label is not None]
    distances = _mean_distance(alive, walk), _mean_distance(crossings, walk)
    vanishing = min((distance for distance in distances if distance > 0), default=_FAR)
    if not walk.period:
        costs = [
            [
                cost if track.alive else 0.0
                for track, cost in zip(tracks, _costs_of_leaving(tracks, walk, vanishing, direction))
            ]
            + _costs_of_leaving(crossings, walk, vanishing, direction)
            for direction in (-1, 1)
        ]
        more = _more_beyond(tracks, -1), _more_beyond(tracks, 1)
        return _aligned(tracks, crossings, walk, vanishing, costs[0], costs[1], more)
    costs_round = [vanishing if track.alive else 0.0 for track in tracks] + [vanishing] * len(crossings)
    best: Tuple[float, List[Tuple[int, int]]] = (math.inf, [])
    for turn in range(len(crossings)):
        turned = [*crossings[turn:], *crossings[:turn]]
        cost, pairs = _aligned(tracks, turned, walk, vanishing, costs_round, costs_round)
        if cost < best[0]:
            best = cost, [(i, (j + turn) % len(crossings)) for i, j in pairs]
    return best


def _mean_distance(places: Sequence[Any], walk: Walk) -> float:
    if len(places) < 2:
        return 0.0
    return float(sum(walk.distance(a, b) for a, b in zip(places, places[1:])) / (len(places) - 1))


def _costs_of_leaving(places: Sequence[Any], walk: Walk, limit: float, direction: int) -> List[float]:
    """How far each had to go to leave (or come in) over the start (-1) or the end (1) of the walk."""
    ways = [place.s - walk.first_end if direction < 0 else walk.last_end - place.s for place in places]
    return [min(limit, max(0.0, float(way))) for way in ways]


def _more_beyond(tracks: Sequence[Track], direction: int) -> bool:
    """Whether there may have been intersections beyond the tracked ones on this side."""
    outer = tracks[:_KEPT_BEYOND] if direction < 0 else tracks[-_KEPT_BEYOND:]
    return len(outer) == _KEPT_BEYOND and all(track.label is None for track in outer)


def _aligned(
    tracks: Sequence[Track],
    crossings: Sequence[Crossing],
    walk: Walk,
    vanishing: float,
    starts: Sequence[float],
    ends: Sequence[float],
    more_beyond: Tuple[bool, bool] = (False, False),
) -> Tuple[float, List[Tuple[int, int]]]:
    """The cheapest matching in order, and its cost.

    A matched track costs the way it goes; one that had vanished, a part of ``vanishing``, so that
    room is left for it where it may come back. Between two matched ones, a track or a crossing left
    over costs ``vanishing``; before the first and after the last it costs what ``starts`` and
    ``ends`` say, for the tracks and then for the crossings. Where there may have been more
    intersections beyond the tracked ones, crossings come in for nothing, unless a track is left
    over there too.
    """
    # What is left over before the i-th track or the j-th crossing, and after it
    count = len(tracks)
    tracks_before, tracks_after = _sums_around(starts[:count], ends[:count])
    charged_before, charged_after = _sums_around(starts[count:], ends[count:])
    free = [0.0] * len(crossings)
    alive_before, alive_after = _sums_around(*[[float(track.alive) for track in tracks]] * 2)
    # costs[j]: the best matching of the tracks so far whose last crossing is j or before, with
    # every track and crossing left over since counted
    costs = [math.inf] * len(crossings)
    chains: List[Any] = [None] * len(crossings)
    best = math.inf
    best_chain: Any = None
    for i, track in enumerate(tracks):
        row: List[float] = []
        row_chains: List[Any] = []
        crossings_before = free if more_beyond[0] and not alive_before[i] else charged_before
        crossings_after = free if more_beyond[1] and not alive_after[i] else charged_after
        for j, crossing in enumerate(crossings):
            cost, chain = costs[j] + (vanishing if track.alive else 0.0), chains[j]
            if j and row[j - 1] + vanishing < cost:
                cost, chain = row[j - 1] + vanishing, row_chains[j - 1]
            if _fits(track, crossing):
                before, chain_before = tracks_before[i] + crossings_before[j], None
                if j and costs[j - 1] < before:
                    before, chain_before = costs[j - 1], chains[j - 1]
                so_far = before + (walk.distance(track, crossing) if track.alive else _COMING_BACK * vanishing)
                if so_far + tracks_after[i] + crossings_after[j] < best:
                    best, best_chain = so_far + tracks_after[i] + crossings_after[j], (i, j, chain_before)
                if so_far <= cost:
                    cost, chain = so_far, (i, j, chain_before)
            row.append(cost)
            row_chains.append(chain)
        costs, chains = row, row_chains
    pairs: List[Tuple[int, int]] = []
    while best_chain is not None:
        i, j, best_chain = best_chain
        pairs.append((i, j))
    pairs.reverse()
    return best, pairs


def _sums_around(starts: Sequence[float], ends: Sequence[float]) -> Tuple[List[float], List[float]]:
    """For each position, the sum of the starts before it and of the ends after it."""
    before, total = [], 0.0
    for value in starts:
        before.append(total)
        total += value
    after, total = [], 0.0
    for value in reversed(ends):
        after.append(total)
        total += value
    after.reverse()
    return before, after


def _matched_stretch(
    tracks: Sequence[Track], crossings: Sequence[Crossing], walk: Walk, inner_first: bool, open_end: bool
) -> List[Track]:
    """What becomes of the tracks between two matched ones, or beyond the last: a crossing that has
    come up there is one that had vanished, if a point waits for one.

    Args:
        inner_first: False beyond the last matched one, where what left last comes back first
        open_end: The stretch goes on to the end of the walk
    """
    waiting = [track for track in tracks if track.label is not None]
    if not open_end:
        claims = _claimed_nearest(waiting, crossings, walk)
    elif inner_first:  # before the first matched one: the last ones here left last
        count, places = len(waiting) - 1, len(crossings) - 1
        claims = _claimed_in_turn(waiting[::-1], crossings[::-1])
        claims = [(count - i, places - j) for i, j in reversed(claims)]
    else:
        claims = _claimed_in_turn(waiting, crossings)
    if not claims and not open_end:
        # A graph drawn anew, or a segment that covers another part of it: any crossing will do
        claims = _claimed_nearest(waiting, crossings, walk, either_way=True)
    result: List[Track] = []
    old = new = 0
    for i, j in [*claims, (len(waiting), len(crossings))]:
        result.extend(_merged([track.gone() for track in waiting[old:i]], tracks_of(crossings[new:j])))
        if i < len(waiting):
            result.append(waiting[i].at(crossings[j]))
        old, new = i + 1, j + 1
    return result


def _claimed_nearest(
    waiting: Sequence[Track], crossings: Sequence[Crossing], walk: Walk, either_way: bool = False
) -> List[Tuple[int, int]]:
    """As many as possible, in order, with the least movement."""
    if not waiting or not crossings:
        return []
    table: List[List[Tuple[int, float, Any]]] = [[(0, 0.0, None)] * (len(crossings) + 1)]
    for i, track in enumerate(waiting):
        row: List[Tuple[int, float, Any]] = [(0, 0.0, None)]
        for j, crossing in enumerate(crossings):
            best = min(table[i][j + 1], row[j], key=lambda entry: entry[:2])
            if either_way or _fits(track, crossing):
                count, cost, chain = table[i][j]
                taken = (count - 1, cost + walk.distance(track, crossing), (i, j, chain))
                best = min(best, taken, key=lambda entry: entry[:2])
            row.append(best)
        table.append(row)
    chain = table[-1][-1][2]
    claims: List[Tuple[int, int]] = []
    while chain is not None:
        i, j, chain = chain
        claims.append((i, j))
    claims.reverse()
    return claims


def _claimed_in_turn(waiting: Sequence[Track], crossings: Sequence[Crossing]) -> List[Tuple[int, int]]:
    """From the inside out: the nearest crossing is the first one waiting that crosses the same way."""
    claims: List[Tuple[int, int]] = []
    next_track = 0
    for j, crossing in enumerate(crossings):
        for i in range(next_track, len(waiting)):
            if _fits(waiting[i], crossing):
                claims.append((i, j))
                next_track = i + 1
                break
    return claims


def _merged(gone: Sequence[Track], new: Sequence[Track]) -> List[Track]:
    """Both lists in one, by the place along the walk, each in its own order."""
    result: List[Track] = []
    left = list(new)
    for track in gone:
        while left and left[0].s < track.s:
            result.append(left.pop(0))
        result.append(track)
    return result + left


# ------------------- After a small change: from the last places -------------------


def moved_a_little(tracks: Sequence[Track], walk: Walk) -> Optional[List[Track]]:
    """The tracks after a small change, each found from its last place, which is quick.

    None when that is not sure: when one is lost other than by leaving over an end of the walk or
    with its neighbour, and when one may have come back. Then ``matched`` has to decide.
    """
    alive = [track for track in tracks if track.alive]
    if any(are_one(first, second) for first, second in zip(alive, alive[1:])):
        return None  # where the objects touch they need not cross at all a little later
    found = [walk.crossing_near(track, _reach(alive, index, walk)) for index, track in enumerate(alive)]
    for index, crossing in enumerate(found):
        if crossing is not None and not _fits(alive[index], crossing):
            return None  # one of a pair that met, or all of a graph that turned over
    if not _in_order(found, walk) or not all(_may_be_lost(alive, found, index, walk) for index in range(len(alive))):
        return None
    result: List[Track] = []
    position = 0
    for track in tracks:
        if not track.alive:
            result.append(track)
            continue
        crossing = found[position]
        result.append(track.gone() if crossing is None else track.at(crossing))
        position += 1
    if _may_have_come_back(result, walk):
        return None
    return only_near_labels(result, walk)


def _reach(alive: Sequence[Track], index: int, walk: Walk) -> float:
    count, reach = len(alive), float(_NEARBY_WALK * (walk.high - walk.low))
    for way, part in ((1, _NEARLY_NEIGHBOUR), (2, _NEARBY_NEIGHBOUR)):
        for other in (index - way, index + way):
            if 0 <= other < count:
                reach = min(reach, part * abs(alive[other].s - alive[index].s))
    return reach


def _in_order(found: Sequence[Optional[Crossing]], walk: Walk) -> bool:
    places = [crossing.s for crossing in found if crossing is not None]
    if any(second <= first + _SAME_PLACE * max(1.0, abs(first)) for first, second in zip(places, places[1:])):
        return False
    return not walk.period or not places or places[-1] - places[0] < walk.period


def _may_be_lost(alive: Sequence[Track], found: Sequence[Optional[Crossing]], index: int, walk: Walk) -> bool:
    """Whether a track that was not found has a reason: it left over an end, or met its neighbour."""
    if found[index] is not None:
        return True
    track, reach = alive[index], _reach(alive, index, walk)
    if not walk.period:
        if index == 0 and track.s - walk.low < reach or index == len(alive) - 1 and walk.high - track.s < reach:
            return True
    for other in (index - 1, index + 1):
        if 0 <= other < len(alive) and found[other] is None and alive[other].sign == -track.sign:
            return True
    return False


def _may_have_come_back(tracks: Sequence[Track], walk: Walk) -> bool:
    if all(track.alive for track in tracks):
        return False
    if walk.period:
        step = walk.period / _ROUND_LOOKS
        sides = [walk.side(k * step) for k in range(_ROUND_LOOKS)]
        changes = sum(1 for a, b in zip(sides, [*sides[1:], sides[0]]) if a * b < 0)
        return changes > sum(1 for track in tracks if track.alive)
    stretches = 1 + sum(1 for a, b in zip(tracks, tracks[1:]) if a.alive and not b.alive)
    looks = max(_FEWEST_EVEN_LOOKS, _EVEN_LOOKS // stretches)
    # A point that stands on its intersection can be passed: beyond it one may come back as well
    everywhere = any(track.holder for track in tracks)
    start = walk.low
    gone: List[Track] = [track for track in tracks if everywhere and not track.alive]
    for track in [*tracks, None]:
        if track is not None and not track.alive:
            gone = gone if everywhere else [*gone, track]
            continue
        end = walk.high if track is None else track.s
        if gone and end > start and _changes_side(walk, start, end, gone, looks):
            return True
        if track is not None:
            start = track.s
        gone = gone if everywhere else []
    return False


def _changes_side(walk: Walk, start: float, end: float, gone: Sequence[Track], count: int) -> bool:
    """Whether there is a crossing between two neighbouring ones."""
    if not (math.isfinite(start) and math.isfinite(end)):
        return True
    span = end - start
    looks = [start + span * k / (count + 1) for k in range(1, count + 1)]
    looks += [track.s + span * part for track in gone for part in _CLOSE_LOOKS]
    looks = sorted(s for s in looks if start < s < end)
    sides = [walk.side(s) for s in looks]
    for index in range(1, len(looks)):
        if sides[index] * sides[index - 1] < 0:
            s = (looks[index] + looks[index - 1]) / 2
            x, y = walk.point(s)
            middle = Track(s, x, y, 0)
            if walk.crossing_near(middle, looks[index] - looks[index - 1]) is not None:
                return True  # and not a pole, where the curve changes sides without a crossing
    return False
