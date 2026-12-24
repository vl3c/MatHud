"""An explanation: a title, and steps that each say what to look at.

No browser imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Step:
    """One step.

    Attributes:
        focus: Names of the objects that stay bright; None for all of them
        hide: Names of the objects left out in this step
    """

    focus: Optional[Tuple[str, ...]] = None
    hide: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Explanation:
    title: str
    steps: Tuple[Step, ...]
