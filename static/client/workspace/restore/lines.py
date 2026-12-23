"""Restores segments, vectors and angles from a saved workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from constants import default_color
from drawables.label_render_mode import LabelRenderMode
from utils.geometry.points import point_matches_coordinates
from workspace.restore.saved_item import SavedItem, item_args, item_color, item_name, named_point

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas


def restore_segment(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    p1, p2 = _segment_end_points(canvas, item)
    label_args = _label_args(args)
    segment = canvas.create_segment(
        p1.x,
        p1.y,
        p2.x,
        p2.y,
        name=item_name(item),
        color=item_color(item),
        # Restore exactly what was saved: no implicit triangles (also avoids O(n^4) scans).
        extra_graphics=False,
        label_text=str(label_args.get("text", "") or ""),
        label_visible=bool(label_args.get("visible", False)),
    )
    _restore_segment_label_style(segment, label_args)


def reapply_segment_color(canvas: "Canvas", item: SavedItem) -> None:
    """Give a segment its saved color again after polygons are restored.

    Restoring a colored polygon colors all its edges, so an edge recolored on its own
    would otherwise come back in the polygon's color. A segment saved without a color
    has the default color.
    """
    name = item_name(item)
    segment = canvas.get_segment_by_name(name) if name else None
    if segment is None:
        return
    color = item_color(item) or default_color
    if segment.color != color:
        segment.update_color(color)


def _segment_end_points(canvas: "Canvas", item: SavedItem) -> Tuple["Point", "Point"]:
    """The end points, in the direction the saved coordinates give.

    Older saves can name them in the wrong order, or name a point that is no longer at the
    saved coordinates. Two saved points on the same spot come back as one, so the segment of
    the other finds its end by coordinates.
    """
    args = item_args(item)
    p1_coords = args.get("p1_coords") or item.get("_p1_coords")
    p2_coords = args.get("p2_coords") or item.get("_p2_coords")
    p1 = _named_or_located_point(canvas, args.get("p1"), p1_coords)
    p2 = _named_or_located_point(canvas, args.get("p2"), p2_coords)
    if _is_at(p1, p1_coords) and _is_at(p2, p2_coords):
        return p1, p2
    if _is_at(p1, p2_coords) and _is_at(p2, p1_coords):
        return p2, p1
    return _point_at(canvas, p1_coords) or p1, _point_at(canvas, p2_coords) or p2


def _named_or_located_point(canvas: "Canvas", name: Any, coords: Optional[List[float]]) -> "Point":
    point: Optional["Point"] = canvas.get_point_by_name(name) if name else None
    return point or _point_at(canvas, coords) or named_point(canvas, name)


def _point_at(canvas: "Canvas", coords: Optional[List[float]]) -> Optional["Point"]:
    if not coords or len(coords) != 2:
        return None
    return canvas.get_point(coords[0], coords[1])


def _is_at(point: "Point", coords: Optional[List[float]]) -> bool:
    if not coords or len(coords) != 2:
        return False
    return bool(point_matches_coordinates(point, coords[0], coords[1]))


def _label_args(args: Dict[str, Any]) -> Dict[str, Any]:
    label_args = args.get("label")
    return label_args if isinstance(label_args, dict) else {}


def _restore_segment_label_style(segment: Any, label_args: Dict[str, Any]) -> None:
    label = getattr(segment, "label", None)
    if label is None:
        return
    if label_args.get("font_size") is not None:
        label.update_font_size(float(label_args["font_size"]))
    if label_args.get("rotation_degrees") is not None:
        label.update_rotation(float(label_args["rotation_degrees"]))
    if isinstance(label_args.get("render_mode"), dict):
        label.render_mode = LabelRenderMode.from_state(label_args["render_mode"])


def restore_vector(canvas: "Canvas", item: SavedItem) -> None:
    args = item_args(item)
    origin, tip = named_point(canvas, args.get("origin")), named_point(canvas, args.get("tip"))
    vector = canvas.create_vector(
        origin.x,
        origin.y,
        tip.x,
        tip.y,
        name=item_name(item),
        color=item_color(item),
        extra_graphics=False,
    )
    # Vector labels carry directed graph edge weights; older saves have no label.
    label_args = _label_args(args)
    label_text = str(label_args.get("text", "") or "")
    if label_text:
        vector.segment.update_label_text(label_text)
        vector.segment.set_label_visibility(bool(label_args.get("visible", False)))


def restore_angle(canvas: "Canvas", item: SavedItem) -> None:
    canvas.drawable_manager.angle_manager.restore_angle(item)
