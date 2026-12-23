"""Restores triangles, rectangles and the larger polygons from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Tuple

from managers.polygon_type import PolygonType
from utils.geometry.geometry_utils import GeometryUtils
from utils.geometry.polygon_subtype_checks import cyclic_vertex_order
from workspace.restore.saved_item import SavedItem, item_args, item_color, item_name, named_point

if TYPE_CHECKING:
    from view.canvas import Canvas


def restore_triangle(canvas: "Canvas", item: SavedItem) -> None:
    canvas.create_polygon(
        _saved_vertices(canvas, item, 3),
        polygon_type=PolygonType.TRIANGLE,
        name=item_name(item),
        color=item_color(item),
        extra_graphics=False,
    )


def restore_rectangle(canvas: "Canvas", item: SavedItem) -> None:
    """The saved vertices verbatim, in cyclic order.

    A rectangle that a transform turned into another quadrilateral comes back as a
    quadrilateral rather than a different rectangle.
    """
    vertices = cyclic_vertex_order(_saved_vertices(canvas, item, 4))
    canvas.create_polygon(
        vertices,
        polygon_type=PolygonType.RECTANGLE if GeometryUtils.is_rectangle(vertices) else PolygonType.QUADRILATERAL,
        name=item.get("name", "UnnamedRectangle"),
        color=item_color(item),
        extra_graphics=False,
    )


def _saved_vertices(canvas: "Canvas", item: SavedItem, count: int) -> List[Tuple[float, float]]:
    args = item_args(item)
    points = [named_point(canvas, args.get(f"p{index}")) for index in range(1, count + 1)]
    return [(point.x, point.y) for point in points]


def ordered_polygon_restorer(polygon_type: PolygonType) -> Callable[["Canvas", SavedItem], None]:
    """The restore function for a polygon class whose state stores ordered vertex names p1..pN."""

    def restore_polygon(canvas: "Canvas", item: SavedItem) -> None:
        # The vertices already exist, so no name is needed to derive point names.
        canvas.create_polygon(
            _saved_vertices(canvas, item, _vertex_count(item)),
            polygon_type=polygon_type,
            color=item_color(item),
            extra_graphics=False,
        )

    return restore_polygon


def _vertex_count(item: SavedItem) -> int:
    args = item_args(item)
    count = 0
    while f"p{count + 1}" in args:
        count += 1
    if not count:
        raise ValueError("it names no vertices")
    return count
