"""Intersections that surely go on, and the others looked at without them.

As the slope ``m`` changes, ``x^2`` and ``m*x`` always meet at the origin, and the other intersection
passes over it when ``m`` changes its sign. Nothing in the order of the intersections, or in the way
they cross, tells that the two have changed places. But it is known when a point stands at the
origin and still does so. Then the other intersections are matched as if that one were not there:
``x*(x - m)`` without the factor ``x`` has one zero, which goes from one side to the other.

Used by IntersectionTracker, with the tracks of tracked_intersections.py.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from utils.geometry.intersections.walks import Crossing, Walk
from utils.geometry.tracked_intersections import Track, are_one


class Others:
    """The tracks and the crossings besides those that belong together for sure.

    Attributes:
        tracks: The other tracks, crossing as they would without the ones that stay
        crossings: The other crossings, seen in the same way
    """

    def __init__(
        self,
        tracks: Sequence[Track],
        crossings: Sequence[Crossing],
        staying: Sequence[Tuple[int, int]],
        walk: Walk,
    ) -> None:
        """
        Args:
            staying: Pairs of a track and its crossing, by their positions, in order
        """
        self._walk = walk
        self._stayed = [tracks[i].at(crossings[j]) for i, j in staying]
        self._crossings = [crossing for j, crossing in enumerate(crossings) if j not in [new for _, new in staying]]
        self._signs = {str(track.label): track.sign for track in tracks if track.label is not None}
        # Round a closed figure there is no before and after: once one of them was passed, the ways
        # to cross tell nothing any more
        passed = any(tracks[i].sign * crossings[j].sign < 0 for i, j in staying)
        self._tells_ways = not walk.period or not passed
        gone, taken = [i for i, _ in staying], [j for _, j in staying]
        self.tracks = [
            Track(track.s, track.x, track.y, self._seen(track.sign, i, gone), track.label, track.alive)
            for i, track in enumerate(tracks)
            if i not in gone
        ]
        self.crossings = [
            Crossing(crossing.s, crossing.x, crossing.y, self._seen(crossing.sign, j, taken))
            for j, crossing in enumerate(crossings)
            if j not in taken
        ]

    def _seen(self, sign: int, position: int, left_out: Sequence[int]) -> int:
        """A way to cross without the ones left out: turned over for each one that comes after."""
        if self._walk.period:
            return sign if self._tells_ways else 0
        return -sign if len([other for other in left_out if other > position]) % 2 else sign

    def add(self, found: Sequence[Crossing]) -> None:
        """Take in crossings that the search had stepped over."""
        for crossing in found:
            before = len([track for track in self._stayed if track.s > crossing.s])
            sign = self._seen(crossing.sign, 0, [1] * before)
            self._crossings.append(crossing)
            self.crossings.append(Crossing(crossing.s, crossing.x, crossing.y, sign))
        self.crossings.sort(key=lambda crossing: crossing.s)

    def with_stayed(self, tracks: Sequence[Track]) -> List[Track]:
        """The matched tracks together with those that stayed, crossing as they really do."""
        result = list(tracks)
        for stayed in self._stayed:
            result.insert(self._position(result, stayed), stayed)
        left = list(self._crossings)
        for index, track in enumerate(result):
            if any(track is stayed for stayed in self._stayed):
                continue
            sign = self._sign_of_hidden(result, index)
            if track.alive:
                crossing = next((crossing for crossing in left if crossing.s == track.s), None)
                if crossing is not None:
                    left.remove(crossing)
                    sign = crossing.sign
            result[index] = Track(track.s, track.x, track.y, sign, track.label, track.alive)
        return result

    def _position(self, tracks: Sequence[Track], stayed: Track) -> int:
        """Where a track belongs: after the last one there is before it, and after the vanished ones before it."""
        before: Optional[int] = None
        least = 0.0
        for index, track in enumerate(tracks):
            way = stayed.s - track.s
            way = way % self._walk.period if self._walk.period else way
            if track.alive and way >= 0 and (before is None or way <= least):
                before, least = index, way
        position = 0 if before is None else before + 1
        while position < len(tracks) and not tracks[position].alive and tracks[position].s < stayed.s:
            position += 1
        return position

    def _sign_of_hidden(self, tracks: Sequence[Track], index: int) -> int:
        track = tracks[index]
        if self._walk.period:
            known: int = self._signs.get(str(track.label), track.sign)
            return known
        after = [other for other in tracks[index + 1 :] if any(other is stayed for stayed in self._stayed)]
        sign: int = track.sign
        return -sign if len(after) % 2 else sign


def the_touch(places: Sequence[Any]) -> Optional[int]:
    """The first of the two tracks or crossings where the objects touch, if they do so in one place."""
    touches = [i for i in range(len(places) - 1) if are_one(places[i], places[i + 1])]
    return touches[0] if len(touches) == 1 else None


def has_two_in_one(tracks: Sequence[Track]) -> bool:
    """Whether two points are where the objects touch, and may go on either way."""
    marked = [track for track in tracks if track.alive and track.is_marked]
    return any(are_one(first, second) for first, second in zip(marked, marked[1:]))


def is_doubled(tracks: Sequence[Track], index: int) -> bool:
    """Whether another intersection is at the same place."""
    return any(are_one(tracks[index], other) for i, other in enumerate(tracks) if i != index)
