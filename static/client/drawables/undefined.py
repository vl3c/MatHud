"""Objects that have no place at the moment: which are hidden, and the refusal to compute with them.

A point defined by parameters (``sqrt(a)`` with a < 0), a circle whose radius is not a finite
real number, and what a construction places where it does not exist (the circumcircle of three
points on one line) carry ``undefined = True``. They keep their last place, are not drawn, and
come back when they are defined again. Everything built on them is hidden with them.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from expressions import compiled_expression

# The attributes that hold what an object is built on, by its class.
_SEGMENT_AREA = ("segment1", "segment2", "segment", "chord_segment", "circle", "ellipse")
_BUILT_ON: Dict[str, Tuple[str, ...]] = {
    "Segment": ("point1", "point2"),
    "Vector": ("segment",),
    "Circle": ("center",),
    "Ellipse": ("center",),
    "CircleArc": ("point1", "point2", "circle"),
    "Angle": ("segment1", "segment2"),
    "SegmentsBoundedColoredArea": _SEGMENT_AREA,
    "FunctionSegmentBoundedColoredArea": _SEGMENT_AREA,
    "ClosedShapeColoredArea": _SEGMENT_AREA,
}

# Set once a construction has hidden something, and never cleared: with neither parameters nor
# this, nothing can be undefined, and the renderers' question costs nothing (most drawings).
_construction_hid_something = False


def note_hidden_by_construction() -> None:
    """A construction marks an object undefined: from now on every frame has to look."""
    global _construction_hid_something
    _construction_hid_something = True


def is_undefined(drawable: Any) -> bool:
    """Whether drawable is hidden: it, or something it is built on, is undefined."""
    if not (_construction_hid_something or compiled_expression.has_parameters()):
        return False
    return is_or_stands_on(drawable, _has_no_place)


def _has_no_place(drawable: Any) -> bool:
    return getattr(drawable, "undefined", False) is True


def is_or_stands_on(drawable: Any, test: Callable[[Any], bool]) -> bool:
    """Whether the test holds for the drawable or for something it is built on."""
    if test(drawable):
        return True
    get_class_name = getattr(drawable, "get_class_name", None)
    class_name = get_class_name() if callable(get_class_name) else ""
    for attribute in _BUILT_ON.get(class_name, ()):
        part = getattr(drawable, attribute, None)
        if part is not None and is_or_stands_on(part, test):
            return True
    # The sides of a polygon, and of the area shaded inside one
    sides = getattr(drawable, "segments" if class_name == "ClosedShapeColoredArea" else "_segments", None)
    return isinstance(sides, (list, tuple)) and any(is_or_stands_on(side, test) for side in sides)


def refuse_undefined(drawable: Any, name: str = "") -> None:
    """Raise when drawable is hidden, so that no tool answers for the place it had last.

    Raises:
        ValueError: Naming the object, and saying how it comes back
    """
    if is_undefined(drawable):
        raise ValueError(
            f"'{name or drawable.name}' is not defined at the moment, so it is hidden and has no position. "
            "It returns when the points or parameters it depends on allow it; change those first."
        )
