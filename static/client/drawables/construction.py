"""How points and circles were constructed: the record that lets them follow their inputs.

``construct_midpoint`` places an ordinary point, and a construction record remembers that it is
the midpoint of A and B. ConstructionFollower computes the record's formula
(utils/geometry/constructions.py) again after every change, so the point follows when A or B
moves. A record is never drawn; the canvas text lists it, and it is saved with the drawing.

Math only: no browser imports.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple

from drawables.drawable import Drawable


class Construction(Drawable):
    """One construction: which objects it places, and from what.

    Attributes:
        op: The construction, a key of ``utils.geometry.constructions.CONSTRUCTIONS``.
        inputs: The points it is computed from. A segment, triangle or angle given to the tool
            is recorded by its points, so deleting the segment AB keeps the midpoint of A and B.
        outputs: The points and circles it places; None for one deleted since.
        params: Plain values such as the length of a constructed segment.
        placed: The numbers written into each output last, to notice one that something else moved.
        undefined: The construction does not exist for the inputs' present positions; its
            outputs are hidden at their last places.
    """

    def __init__(
        self,
        name: str,
        op: str,
        inputs: Sequence[Drawable],
        outputs: Sequence[Optional[Drawable]],
        params: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(name=name, is_renderable=False)
        self.op: str = op
        self.inputs: List[Any] = list(inputs)
        self.outputs: List[Any] = list(outputs)
        self.params: Dict[str, Any] = dict(params or {})
        self.undefined: bool = False
        self.placed: List[Optional[Tuple[float, ...]]] = self.output_values()

    def get_class_name(self) -> str:
        return "Construction"

    @staticmethod
    def values_of(output: Any) -> Tuple[float, ...]:
        """The numbers a construction sets on an output: a point's place, or a circle's radius."""
        if output.get_class_name() == "Circle":
            return (output.radius,)
        return (output.x, output.y)

    def output_values(self) -> List[Optional[Tuple[float, ...]]]:
        return [None if output is None else self.values_of(output) for output in self.outputs]

    def live_outputs(self) -> List[Any]:
        """The outputs still on the canvas."""
        return [output for output in self.outputs if output is not None]

    def places(self, drawable: Any) -> bool:
        return any(output is drawable for output in self.outputs)

    def get_state(self) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "op": self.op,
            "inputs": [self._reference(drawable) for drawable in self.inputs],
            "outputs": [self._reference(drawable) for drawable in self.outputs],
        }
        args.update({key: value for key, value in self.params.items() if value not in (None, False)})
        if self.undefined:
            args["undefined"] = True
        return {"name": self.name, "args": args}

    @staticmethod
    def _reference(drawable: Any) -> Optional[List[str]]:
        """An object as saved: its class and its name (a point and a circle can share a name)."""
        return None if drawable is None else [drawable.get_class_name(), drawable.name]

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Construction":
        if id(self) in memo:
            copied: Construction = memo[id(self)]
            return copied
        copied = Construction(
            self.name,
            self.op,
            [deepcopy(drawable, memo) for drawable in self.inputs],
            [deepcopy(drawable, memo) for drawable in self.outputs],
            self.params,
        )
        copied.placed = list(self.placed)
        copied.undefined = self.undefined
        memo[id(self)] = copied
        return copied

    def rotate(self, angle: float) -> None:
        """Nothing to turn: a construction has no place of its own."""
