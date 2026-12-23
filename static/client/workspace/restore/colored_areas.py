"""Restores colored areas and inequality regions from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from constants import default_area_fill_color, default_area_opacity, default_closed_shape_resolution
from workspace.restore.saved_item import SavedItem, item_args, item_name

if TYPE_CHECKING:
    from view.canvas import Canvas


def restore_inequality_area(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    canvas.drawable_manager.implicit_curve_manager.create_inequality_area(
        args.get("inequality", ""),
        name=item_name(item),
        color=args.get("color"),
        opacity=args.get("opacity"),
    )


def restore_closed_shape_area(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    area = canvas.create_region_colored_area(
        **_closed_shape_operands(args),
        resolution=args.get("resolution", default_closed_shape_resolution),
        color=args.get("color", default_area_fill_color),
        opacity=args.get("opacity", default_area_opacity),
    )
    _apply_saved_name(area, item)


def _closed_shape_operands(args: Dict[str, Any]) -> Dict[str, Any]:
    """The arguments that say which region to color, for the saved ``shape_type``."""
    shape_type = args.get("shape_type")
    if shape_type == "region" and args.get("expression"):
        return {"expression": args["expression"]}
    round_shapes = ("circle", "ellipse", "circle_segment", "ellipse_segment")
    return {
        "polygon_segment_names": None if shape_type in round_shapes else args.get("segments"),
        "circle_name": args.get("circle"),
        "ellipse_name": args.get("ellipse"),
        "chord_segment_name": None if shape_type in ("circle", "ellipse") else args.get("chord_segment"),
        "arc_clockwise": args.get("arc_clockwise", False),
    }


def restore_bounded_area(canvas: "Canvas", item: SavedItem) -> None:
    """An area between two functions or segments, or under one of them.

    Each class saves its operands under its own names; one bounded by a function and a
    segment saves them as "func" and "segment".
    """
    args = item_args(item)
    first = args.get("drawable1_name") or args.get("segment1") or args.get("func1") or args.get("func")
    second = args.get("drawable2_name") or args.get("segment2") or args.get("func2") or args.get("segment")
    area = canvas.create_colored_area(
        drawable1_name=first,
        drawable2_name=second,
        left_bound=args.get("left_bound"),
        right_bound=args.get("right_bound"),
        color=args.get("color", default_area_fill_color),
        opacity=args.get("opacity", default_area_opacity),
    )
    _apply_saved_name(area, item)


def _apply_saved_name(area: Any, item: SavedItem) -> None:
    if area and item.get("name"):
        area.name = item["name"]
