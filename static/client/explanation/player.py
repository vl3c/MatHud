"""Where an explanation is: its current step, and whether it is switched on.

No browser imports.
"""

from __future__ import annotations


class Player:
    """The current step of an explanation.

    Attributes:
        count: How many steps there are, at least one
        index: The current step, from 0
        is_on: Whether the explanation shows; switched off, it keeps its place
    """

    def __init__(self, count: int) -> None:
        self.count = count
        self.index = 0
        self.is_on = True

    def go_to(self, index: int) -> bool:
        """Move to a step, at most to the first or the last; whether that is another one."""
        index = min(max(index, 0), self.count - 1)
        is_other = index != self.index
        self.index = index
        return is_other
