"""Restores triangles, rectangles and the larger polygons from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, List, Tuple

from managers.polygon_type import PolygonType
from utils.geometry.geometry_utils import GeometryUtils
from utils.geometry.polygon_subtype_checks import cyclic_vertex_order
from workspace.restore.saved_item import SavedItem, item_args, item_color, named_point

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas


def restore_triangle(canvas: "Canvas", item: SavedItem) -> None:
    _add_polygon(canvas, _saved_vertices(canvas, item, 3), PolygonType.TRIANGLE, item)


def restore_rectangle(canvas: "Canvas", item: SavedItem) -> None:
    """The saved vertices verbatim, in cyclic order.

    A rectangle that a transform turned into another quadrilateral comes back as a
    quadrilateral rather than a different rectangle.
    """
    vertices = _in_cyclic_order(_saved_vertices(canvas, item, 4))
    corners = [(point.x, point.y) for point in vertices]
    _add_polygon(canvas, vertices, PolygonType.RECTANGLE if _is_rectangle(corners) else PolygonType.QUADRILATERAL, item)


def _is_rectangle(corners: List[Tuple[float, float]]) -> bool:
    try:
        return bool(GeometryUtils.is_rectangle(corners))
    except ValueError:  # corners on the same spot
        return False


def _in_cyclic_order(points: List["Point"]) -> List["Point"]:
    remaining = list(points)
    ordered: List["Point"] = []
    for corner in cyclic_vertex_order([(point.x, point.y) for point in points]):
        ordered.append(next(point for point in remaining if (point.x, point.y) == corner))
        remaining = [point for point in remaining if point is not ordered[-1]]
    return ordered


def _add_polygon(canvas: "Canvas", vertices: List["Point"], polygon_type: PolygonType, item: SavedItem) -> None:
    canvas.drawable_manager.polygon_manager.create_polygon_from_points(vertices, polygon_type, color=item_color(item))


def _saved_vertices(canvas: "Canvas", item: SavedItem, count: int) -> List["Point"]:
    args = item_args(item)
    return [named_point(canvas, args.get(f"p{index}")) for index in range(1, count + 1)]


def ordered_polygon_restorer(polygon_type: PolygonType) -> Callable[["Canvas", SavedItem], None]:
    """The restore function for a polygon class whose state stores ordered vertex names p1..pN."""

    def restore_polygon(canvas: "Canvas", item: SavedItem) -> None:
        _add_polygon(canvas, _saved_vertices(canvas, item, _vertex_count(item)), polygon_type, item)

    return restore_polygon


def _vertex_count(item: SavedItem) -> int:
    args = item_args(item)
    count = 0
    while f"p{count + 1}" in args:
        count += 1
    if not count:
        raise ValueError("it names no vertices")
    return count
