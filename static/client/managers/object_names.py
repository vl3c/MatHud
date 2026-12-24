"""Which objects the model means by a name, for the tools that take any kind of object.

The names are tried in this order (``objects_named``):

1. objects with exactly this name; a segment also by its end points the other way round (BA for AB),
2. a segment or vector whose end points spell the name, as the canvas text shows the edges of a
   graph (Paris-Rome, A->B), a polygon by its corners in turn from any of them (BCDA, DCBA), and
   a curve written with its variable (f(x) for f).

No browser imports.
"""

from __future__ import annotations

from typing import Any, Iterable, List

from managers.point_lookup import names_spelled_in
from view.content_extent import FUNCTION_CLASSES, POLYGON_CLASSES, TRACED_CLASSES

_CURVE_CLASSES = FUNCTION_CLASSES + TRACED_CLASSES + ("ImplicitCurve", "LocusCurve")
_CURVE_VARIABLES = ("x", "t", "θ", "theta")
# What may stand between the end points of an edge: "AB", "A-B", "A->B"
_EDGE_SIGNS = ("", "-", "–", "->", "→")


def objects_named(candidates: Iterable[Any], name: str) -> List[Any]:
    """The objects a name stands for; [] for none. A segment and a vector can both be AB."""
    if not name:
        return []
    drawables = list(candidates)
    exact = [drawable for drawable in drawables if drawable.name == name or _is_segment_backwards(drawable, name)]
    return exact or [drawable for drawable in drawables if points_spell(drawable, name) or _is_dataset(drawable, name)]


def points_spell(drawable: Any, name: str) -> bool:
    """Whether the present names of an object's points spell the name, or it is a curve's name with its variable."""
    class_name = drawable.get_class_name()
    if class_name == "Segment":
        return _is_edge(name, drawable.point1, drawable.point2) or _is_edge(name, drawable.point2, drawable.point1)
    if class_name == "Vector":
        return _is_edge(name, drawable.origin, drawable.tip)
    if class_name in _CURVE_CLASSES:
        return name in [f"{drawable.name}({variable})" for variable in _CURVE_VARIABLES]
    if class_name not in POLYGON_CLASSES:
        return False
    corners = [corner.name for corner in drawable.get_vertices()]
    spelled = names_spelled_in(name)
    return "".join(spelled) == name and (_is_rotation(spelled, corners) or _is_rotation(spelled, corners[::-1]))


def _is_segment_backwards(drawable: Any, name: str) -> bool:
    return bool(drawable.get_class_name() == "Segment" and drawable.point2.name + drawable.point1.name == name)


def _is_dataset(drawable: Any, name: str) -> bool:
    """The dataset tools ignore case in names."""
    return bool(drawable.get_class_name() == "Dataset" and drawable.name.casefold() == name.casefold())


def _is_rotation(names: List[str], corners: List[str]) -> bool:
    """Whether the names are the corners in turn, from any of them."""
    return any(names == corners[start:] + corners[:start] for start in range(len(corners)))


def _is_edge(name: str, start: Any, end: Any) -> bool:
    """Whether the name is the two points' names with nothing, a dash or an arrow between them."""
    if not (name.startswith(start.name) and name.endswith(end.name) and len(name) >= len(start.name) + len(end.name)):
        return False
    return name[len(start.name) : len(name) - len(end.name)].strip() in _EDGE_SIGNS
