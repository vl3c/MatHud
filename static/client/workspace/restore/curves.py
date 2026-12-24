"""Restores circles, arcs, ellipses and every plotted function or curve from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING

from utils.data.column_values import DataSource
from workspace.restore.saved_item import SavedItem, item_args, item_color, item_name, named_point

if TYPE_CHECKING:
    from view.canvas import Canvas


def restore_circle(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    center = named_point(canvas, args.get("center"))
    circle = canvas.drawable_manager.circle_manager.create_circle(
        center.x,
        center.y,
        args["radius"],
        name=item_name(item),
        color=item_color(item),
        extra_graphics=False,
        reuse_existing=False,
        center=center,
    )
    radius_expression = args.get("radius_expression")
    if isinstance(radius_expression, str) and circle is not None:
        circle.set_radius_definition(radius_expression)
        if not circle.has_custom_name:  # named after the expression again: A(b)
            circle.regenerate_name(canvas.drawable_manager.drawables.names_in_use(exclude=circle))


def restore_circle_arc(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    point1 = named_point(canvas, args.get("point1_name"))
    point2 = named_point(canvas, args.get("point2_name"))
    canvas.drawable_manager.arc_manager.create_circle_arc(
        point1_x=point1.x,
        point1_y=point1.y,
        point2_x=point2.x,
        point2_y=point2.y,
        point1_name=point1.name,
        point2_name=point2.name,
        circle_name=args.get("circle_name"),
        center_x=args.get("center_x"),
        center_y=args.get("center_y"),
        radius=args.get("radius"),
        arc_name=item.get("name"),
        color=args.get("color"),
        use_major_arc=args.get("use_major_arc", False),
        extra_graphics=False,
    )


def restore_ellipse(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    center = named_point(canvas, args.get("center"))
    canvas.drawable_manager.ellipse_manager.create_ellipse(
        center.x,
        center.y,
        args["radius_x"],
        args["radius_y"],
        rotation_angle=args.get("rotation_angle", 0),
        name=item_name(item),
        color=item_color(item),
        extra_graphics=False,
        reuse_existing=False,
        center=center,
    )


def restore_function(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    function = canvas.draw_function(
        args["function_string"],
        name=item_name(item),
        left_bound=args.get("left_bound"),
        right_bound=args.get("right_bound"),
        color=item_color(item),
        undefined_at=args.get("undefined_at"),
    )
    if function is not None:
        function.source = DataSource.from_state(args.get("source"))


def restore_piecewise_function(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    canvas.draw_piecewise_function(args.get("pieces", []), name=item_name(item), color=args.get("color"))


def restore_parametric_function(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    canvas.draw_parametric_function(
        args.get("x_expression", "t"),
        args.get("y_expression", "t"),
        name=item_name(item),
        t_min=args.get("t_min", 0.0),
        t_max=args.get("t_max"),
        color=args.get("color"),
    )


def restore_polar_function(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    canvas.drawable_manager.polar_function_manager.draw_polar_function(
        args.get("r_expression", ""),
        name=item_name(item),
        theta_min=args.get("theta_min"),
        theta_max=args.get("theta_max"),
        color=args.get("color"),
    )


def restore_implicit_curve(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    canvas.drawable_manager.implicit_curve_manager.create_implicit_curve(
        args.get("equation", ""), name=item_name(item), color=args.get("color")
    )
