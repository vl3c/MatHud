"""Restores parameters, points and labels from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from drawables.label_render_mode import LabelRenderMode
from workspace.restore.saved_item import SavedItem, item_args, item_color, item_name

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas


def restore_parameter(canvas: "Canvas", item: SavedItem) -> None:
    """A parameter (slider); a saved animation does not restart."""
    args = item_args(item)
    canvas.drawable_manager.parameter_manager.set_parameter(
        item_name(item),
        value=args.get("value"),
        min=args.get("min"),
        max=args.get("max"),
        step=args.get("step"),
    )


def restore_plain_point(canvas: "Canvas", item: SavedItem) -> None:
    """A point at fixed coordinates; points that follow parameters are left to the next step."""
    if not _follows_parameters(item):
        _add_point(canvas, item)


def restore_defined_point(canvas: "Canvas", item: SavedItem) -> None:
    """A point that follows parameters (saved x_expression / y_expression), at their current values."""
    if not _follows_parameters(item):
        return
    args = item["args"]
    point = _add_point(canvas, item)
    x_expression, y_expression = args.get("x_expression"), args.get("y_expression")
    point.set_definition(
        x_expression if isinstance(x_expression, str) else None,
        y_expression if isinstance(y_expression, str) else None,
    )


def _add_point(canvas: "Canvas", item: SavedItem) -> "Point":
    """The saved point under its saved name, always a new one: several points can lie on the same spot."""
    name = item_name(item)
    if name and canvas.get_point_by_name(name) is not None:
        raise ValueError("another point has its name")
    position = item["args"]["position"]
    point = canvas.drawable_manager.point_manager.create_point(
        position["x"], position["y"], name, color=item_color(item), extra_graphics=False, distinct=True
    )
    if name and point.name != name:
        point.update_name(name)
    return point


def _follows_parameters(item: SavedItem) -> bool:
    args = item_args(item)
    return isinstance(args.get("x_expression"), str) or isinstance(args.get("y_expression"), str)


def restore_label(canvas: "Canvas", item: SavedItem) -> None:
    """A label that stands on its own; the labels of points and segments come back with them."""
    args = item_args(item)
    position = _label_position(args)
    label = canvas.create_label(
        float(position.get("x", 0.0)),
        float(position.get("y", 0.0)),
        str(args.get("text", "") or ""),
        name=item_name(item),
        color=args.get("color"),
        font_size=args.get("font_size"),
        rotation_degrees=args.get("rotation_degrees"),
    )
    label.visible = bool(args.get("visible", True))
    label.update_reference_scale(args.get("reference_scale_factor"))
    if args.get("render_mode") is not None:
        label.render_mode = LabelRenderMode.from_state(args["render_mode"])


def _label_position(args: Dict[str, Any]) -> Dict[str, Any]:
    position = args.get("position")
    return position if isinstance(position, dict) else {}
