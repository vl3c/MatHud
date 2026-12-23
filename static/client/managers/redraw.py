"""Redrawing the canvas after a change, once everything that depends on it is in step."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from view.canvas import Canvas


def redraw_if_enabled(canvas: "Canvas") -> None:
    """Let the constructed objects follow the change, then draw the canvas.

    With drawing switched off (tests, a restore that draws once at its end) they still follow.
    """
    settle_constructions(canvas)
    if getattr(canvas, "draw_enabled", False):
        canvas.draw()


def settle_constructions(
    canvas: "Canvas", live: bool = False, nearby: bool = False, by_parameter: bool = False
) -> bool:
    """Put the constructed objects of the canvas where their constructions say (ConstructionFollower),
    and bring the paths of points up to date (LocusManager). True if anything changed."""
    managers = getattr(canvas, "drawable_manager", None)
    follower = getattr(managers, "construction_follower", None)
    if follower is None:
        return False
    has_moved = bool(follower.settle(live=live, nearby=nearby, by_parameter=by_parameter))
    loci = getattr(managers, "locus_manager", None)
    if loci is not None and not follower.held:
        return bool(loci.refresh(live=live)) or has_moved
    return has_moved
