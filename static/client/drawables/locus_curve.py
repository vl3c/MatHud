"""
Locus Curve Drawable for MatHud

The path of a point while something it depends on moves: a slider over its range, or a point over
the whole curve it is on. The midpoint of a fixed point and a point running round a circle, for
example, draws a circle of half the size.

Key Features:
    - Sampled by managers/locus_manager.py, again whenever the figure changes
    - Holds the point and what moves; the sampled places are derived and are not saved
    - Hidden (undefined) while the point has no path
    - No translate or rotate: it is where the figure puts it
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, cast

from constants import default_color
from drawables.drawable import Drawable
from utils.geometry.path_sampling import SampledPath

# Counts the paths that were sampled, so that renderers notice a new one
_paths_sampled = 0


class LocusCurve(Drawable):
    """The path of a point.

    Attributes:
        point: The point that draws it
        mover: The slider (Parameter) or the point on a curve that moves
        x_range: From where to where a point on a function without bounds moves; None otherwise
        path: The sampled places; None before the first sampling and while there is no path
        shape: The line or circle it runs along, "" for any other path
        figure_text: What the path was sampled from, to notice a change; "" before the first sampling
        undefined: It has no path at the moment, so it is hidden
    """

    def __init__(
        self,
        name: str,
        point: Any,
        mover: Any,
        x_range: Optional[Tuple[float, float]] = None,
        color: str = default_color,
    ) -> None:
        super().__init__(name=name, color=color)
        self.point = point
        self.mover = mover
        self.x_range = x_range
        self.path: Optional[SampledPath] = None
        self.shape: str = ""
        self.figure_text: str = ""
        self.undefined: bool = False
        self._path_number: int = 0

    def get_class_name(self) -> str:
        return "LocusCurve"

    def show_path(self, path: Optional[SampledPath], figure_text: str) -> None:
        """Take a newly sampled path, or None when there is none for this figure."""
        global _paths_sampled
        _paths_sampled += 1
        self._path_number = _paths_sampled
        self.path = path
        self.figure_text = figure_text
        self.undefined = path is None
        self.shape = path.shape if path is not None else ""

    @property
    def moves_a_slider(self) -> bool:
        return bool(self.mover.get_class_name() == "Parameter")

    def parameter_names(self) -> Tuple[str, ...]:
        """The slider that moves, which cannot be deleted while the path needs it."""
        return (str(self.mover.name),) if self.moves_a_slider else ()

    def drawn_state(self) -> int:
        """Changes with every new path, which ``get_state`` need not show (rendering/signature_state.py)."""
        return self._path_number

    def get_state(self) -> Dict[str, Any]:
        """The point and what moves; and, only for the reader, what the path looks like."""
        args: Dict[str, Any] = {"point": self.point.name, "moving": self.mover.name}
        if self.x_range is not None:
            args["x_range"] = list(self.x_range)
        if self.undefined:
            args["undefined"] = True
        elif self.path is not None:
            args["path"] = self.describe()
        state: Dict[str, Any] = {"name": self.name, "args": args}
        self._add_color_to_state(state)
        return state

    def describe(self) -> Dict[str, Any]:
        """What the path looks like, for the model: its shape, extent and pieces."""
        path = self.path
        if path is None:
            return {}
        result: Dict[str, Any] = {}
        if self.shape:
            result["on"] = self.shape
        if path.is_endless:
            result["goes_to_infinity"] = True
        else:
            size = max(end - start for start, end in (path.x_range, path.y_range))
            result["x"], result["y"] = _rounded(path.x_range, size), _rounded(path.y_range, size)
        if len(path.runs) > 1:
            result["pieces"] = len(path.runs)
        return result

    def __deepcopy__(self, memo: Dict[int, Any]) -> "LocusCurve":
        if id(self) in memo:
            return cast("LocusCurve", memo[id(self)])
        copied = LocusCurve(self.name, deepcopy(self.point, memo), deepcopy(self.mover, memo), self.x_range, self.color)
        copied.path, copied.shape = self.path, self.shape  # never changed in place
        copied.figure_text, copied.undefined = self.figure_text, self.undefined
        copied._path_number = self._path_number
        memo[id(self)] = copied
        return copied

    def update_color(self, color: str) -> None:
        self.color = str(color)

    def rotate(self, angle: float) -> None:
        """Nothing to turn: the figure says where the path is."""


def _rounded(ends: Tuple[float, float], size: float) -> List[float]:
    """Both ends with 4 digits: a turning point of the path lies between two sampled places."""
    own_size = max(abs(ends[0]), abs(ends[1]))
    digits = 3 - math.floor(math.log10(ends[1] - ends[0])) if ends[1] - ends[0] > 1e-9 * size else -400
    return [0.0 if abs(end) < max(1e-4 * own_size, 1e-9 * size) else _to_digits(end, digits) for end in ends]


def _to_digits(number: float, decimals: int) -> float:
    """4 digits, and as many more as it takes to tell the ends apart."""
    own = 3 - math.floor(math.log10(abs(number)))
    return round(number, max(own, decimals))
