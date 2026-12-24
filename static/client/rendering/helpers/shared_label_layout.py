"""One label layout for a picture drawn on several canvases.

Each Canvas2D adapter moves overlapping point names apart by itself. A picture whose objects are
split over two layers (the explanation stage) would then show names that collide, or that jump when
an object changes its layer. The adapters of such a picture share one of these instead: they add
their labels while they draw, and the first one to end its frame has them all placed together.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from rendering.helpers.screen_offset_label_layout import LabelTextCall, Rect, solve_dy_with_hide_for_text_calls

Placement = Tuple[Dict[Any, float], Set[Any]]


class SharedLabelLayout:
    """The labels of one frame, over all layers, and where they go.

    Attributes:
        calls: The labels in drawing order
        obstacles: Rectangles (min_x, max_x, min_y, max_y) that the labels keep clear of; what fills them
            must be placed after all layers have drawn and before the first one ends its frame
    """

    def __init__(self) -> None:
        self.calls: List[LabelTextCall] = []
        self.obstacles: List[Rect] = []
        self._placement: Optional[Placement] = None

    def begin(self) -> None:
        """Start a frame, before any layer draws."""
        self.calls = []
        self.obstacles = []
        self._placement = None

    def add(self, call: LabelTextCall) -> None:
        self.calls.append(call)

    def solve(self) -> Placement:
        """The vertical shift of each label group, and the groups without room; after all layers have drawn."""
        if self._placement is None:
            self._placement = solve_dy_with_hide_for_text_calls(self.calls, obstacles=self.obstacles)
        return self._placement
