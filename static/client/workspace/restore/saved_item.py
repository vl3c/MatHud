"""What the restore functions read from one saved item, and how they say why it cannot come back."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas

SavedItem = Dict[str, Any]


def item_name(item: SavedItem) -> str:
    return str(item.get("name", "") or "")


def item_args(item: SavedItem) -> Dict[str, Any]:
    """The item's saved arguments; an item saved without any reads as empty."""
    args = item.get("args", {})
    return args if isinstance(args, dict) else {}


def item_color(item: SavedItem) -> Optional[str]:
    """The color stored in a drawable's state, or None (the default) for older saves without one."""
    color = item_args(item).get("color")
    return color if isinstance(color, str) and color else None


def named_point(canvas: "Canvas", name: Any) -> "Point":
    """The restored point an item refers to; ValueError when it is not on the canvas."""
    point: Optional["Point"] = canvas.get_point_by_name(name) if name else None
    if point is None:
        raise ValueError(f"its point '{name}' is missing" if name else "it names no point")
    return point
