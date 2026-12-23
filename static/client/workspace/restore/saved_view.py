"""The zoom and pan a saved workspace opens with."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List

if TYPE_CHECKING:
    from view.canvas import Canvas

SAVED_VIEW_KEY = "view"

# Workspaces saved before the view was recorded open as they always did: one pixel per unit
# around the origin, with the grid spacings the canvas started with then.
_VIEW_OF_OLDER_SAVES: Dict[str, Any] = {
    "scale_factor": 1.0,
    "offset": [0.0, 0.0],
    "grid_spacing": {"cartesian": 100.0, "polar": 50.0},
}

# Zooming out stops at 1e-9 (CoordinateMapper). Zooming in has no such limit; this one avoids overflow.
_SMALLEST_SCALE = 1e-9
_LARGEST_SCALE = 1e100


def view_to_save(canvas: "Canvas") -> Dict[str, Any]:
    """The canvas's zoom and pan, and the canvas size they were seen at. The grids follow from the zoom."""
    view = canvas.get_view_state()
    return {
        "scale_factor": view["scale_factor"],
        "offset": view["offset"],
        "canvas_size": [float(canvas.width), float(canvas.height)],
    }


def restore_saved_view(canvas: "Canvas", state: Dict[str, Any]) -> None:
    """Show the view saved in ``state``; everything it showed stays visible on a canvas of another size.

    Raises:
        ValueError, TypeError or KeyError: the saved view is unusable; the canvas shows the older saves' view
    """
    canvas.restore_view_state(_VIEW_OF_OLDER_SAVES)
    view = state.get(SAVED_VIEW_KEY)
    if view is None:
        return
    scale = _positive(view["scale_factor"])
    offset = _finite_pair(view["offset"])
    fit = _fit(canvas, _finite_pair(view["canvas_size"]))
    if not _SMALLEST_SCALE <= scale * fit <= _LARGEST_SCALE:
        raise ValueError(f"the zoom level {scale * fit} is out of range")
    canvas.restore_view_state({"scale_factor": scale * fit, "offset": [value * fit for value in offset]})
    canvas.coordinate_system_manager.invalidate_cache_on_zoom()


def _fit(canvas: "Canvas", saved_size: List[float]) -> float:
    """How much to enlarge the saved view so that all of it fits on this canvas."""
    if canvas.width <= 0 or canvas.height <= 0:
        return 1.0
    return float(min(canvas.width / _positive(saved_size[0]), canvas.height / _positive(saved_size[1])))


def _finite(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value} is not a finite number")
    return number


def _positive(value: Any) -> float:
    number = _finite(value)
    if number <= 0:
        raise ValueError(f"{value} is not a positive number")
    return number


def _finite_pair(values: Any) -> List[float]:
    first, second = values
    return [_finite(first), _finite(second)]
