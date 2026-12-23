"""delete_object: the one AI tool that deletes something drawn, whatever its kind.

``DELETABLE_CLASSES`` names every drawable class the tool deletes, with the object type the model
gives and the words its answers use; ``_deleters`` says which manager deletes each type.

The object is found by its name, in this order (``_named``):

1. objects with exactly this name; a segment also by its end points the other way round (BA for AB),
2. a segment or vector whose end points spell the name, as the canvas text shows the edges of a
   graph (Paris-Rome, A->B), and a polygon by the same corners in another order (BCA for ABC).

One name can fit two kinds (the segment and the vector AB): the call is refused until it gives the
type. Two objects of one kind can share a name too (a vector keeps its name when its point is
renamed): the one whose points spell the name now goes first, and the answer says that another is
left. Nothing is guessed beyond that.

No browser imports, so server-side pytest can import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from managers.plot_kinds import PLOT_CLASS_NAMES
from managers.point_lookup import names_spelled_in

if TYPE_CHECKING:
    from managers.drawable_manager import DrawableManager
    from view.canvas import Canvas


class Deletable(NamedTuple):
    """A drawable class the tool deletes: the object type the model gives, and what answers call it."""

    object_type: str
    words: str


DELETABLE_CLASSES: Dict[str, Deletable] = {
    "Point": Deletable("point", "point"),
    "Segment": Deletable("segment", "segment"),
    "Vector": Deletable("vector", "vector"),
    "Triangle": Deletable("polygon", "triangle"),
    "Quadrilateral": Deletable("polygon", "quadrilateral"),
    "Rectangle": Deletable("polygon", "rectangle"),
    "Pentagon": Deletable("polygon", "pentagon"),
    "Hexagon": Deletable("polygon", "hexagon"),
    "Heptagon": Deletable("polygon", "heptagon"),
    "Octagon": Deletable("polygon", "octagon"),
    "Nonagon": Deletable("polygon", "nonagon"),
    "Decagon": Deletable("polygon", "decagon"),
    "GenericPolygon": Deletable("polygon", "polygon"),
    "Angle": Deletable("angle", "angle"),
    "Circle": Deletable("circle", "circle"),
    "CircleArc": Deletable("circle_arc", "circle arc"),
    "Ellipse": Deletable("ellipse", "ellipse"),
    "Label": Deletable("label", "label"),
    "Function": Deletable("function", "function"),
    "PiecewiseFunction": Deletable("function", "piecewise function"),
    "ParametricFunction": Deletable("function", "parametric function"),
    "PolarFunction": Deletable("function", "polar function"),
    "ImplicitCurve": Deletable("function", "implicit curve"),
    "FunctionsBoundedColoredArea": Deletable("colored_area", "colored area"),
    "FunctionSegmentBoundedColoredArea": Deletable("colored_area", "colored area"),
    "SegmentsBoundedColoredArea": Deletable("colored_area", "colored area"),
    "ClosedShapeColoredArea": Deletable("colored_area", "colored area"),
    "InequalityColoredArea": Deletable("colored_area", "shaded inequality"),
    "Graph": Deletable("graph", "graph"),
    "UndirectedGraph": Deletable("graph", "graph"),
    "DirectedGraph": Deletable("graph", "directed graph"),
    "Tree": Deletable("graph", "tree"),
    **{class_name: Deletable("plot", "plot") for class_name in PLOT_CLASS_NAMES},
    "Parameter": Deletable("parameter", "parameter"),
}

OBJECT_TYPES: Tuple[str, ...] = tuple(dict.fromkeys(entry.object_type for entry in DELETABLE_CLASSES.values()))

# Polygon types, which are object types too: they choose between two polygons of one name.
_POLYGON_CLASSES: Dict[str, str] = {
    **{entry.words: name for name, entry in DELETABLE_CLASSES.items() if entry.object_type == "polygon"},
    "square": "Rectangle",
}
# Other words a model may give for a type; the schema's enum is not enforced for every provider.
_TYPE_WORDS: Dict[str, str] = {
    "line": "segment",
    "line_segment": "segment",
    "arc": "circle_arc",
    "curve": "function",
    "piecewise_function": "function",
    "parametric_function": "function",
    "polar_function": "function",
    "implicit_curve": "function",
    "area": "colored_area",
    "region": "colored_area",
    "shaded_region": "colored_area",
    "tree": "graph",
    "chart": "plot",
    "histogram": "plot",
    "slider": "parameter",
    "text": "label",
}
# What may stand between the end points of an edge: "AB", "A-B", "A->B"
_EDGE_SIGNS = ("", "-", "–", "->", "→")


def delete_object_tool(canvas: "Canvas") -> Callable[..., Any]:
    """The delete_object tool of a canvas."""

    def delete_object(name: str, object_type: Optional[str] = None) -> Any:
        """Delete one object by name and say what was deleted.

        Raises:
            ValueError: Nothing has the name, objects of different types have it and no type says
                which, or the type is unknown
        """
        managers = canvas.drawable_manager
        wanted = str(name or "").strip()
        given_type, polygon_class = _read_type(object_type)
        found = _named(managers, wanted, given_type)
        if not found:
            raise ValueError(_not_found_message(managers, wanted, given_type))
        types = list(dict.fromkeys(_type_of(drawable) for drawable in found))
        if len(types) > 1:
            raise ValueError(
                f"'{wanted}' names {_listed(found)}; give object_type ({' or '.join(types)}) to say which."
            )
        found.sort(key=lambda drawable: _preference(drawable, wanted, polygon_class))
        target = found[0]
        description = _described(target)
        if not _deleters(managers)[types[0]](target):
            return False
        return f"Deleted the {description}.{_same_name_left(managers, target)}"

    return delete_object


def _read_type(object_type: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """The object type asked for and, for a polygon type such as rectangle, its class."""
    word = str(object_type or "").strip().lower().replace(" ", "_")
    if not word:
        return None, None
    if word in OBJECT_TYPES:
        return word, None
    if word in _POLYGON_CLASSES:
        return "polygon", _POLYGON_CLASSES[word]
    if word in _TYPE_WORDS:
        return _TYPE_WORDS[word], None
    raise ValueError(f"'{object_type}' is not an object type; use one of: {', '.join(OBJECT_TYPES)}, or null.")


def _type_of(drawable: Any) -> str:
    return DELETABLE_CLASSES[drawable.get_class_name()].object_type


def _described(drawable: Any) -> str:
    """ "triangle ABC", "polar function r1"."""
    return f"{DELETABLE_CLASSES[drawable.get_class_name()].words} {drawable.name}"


def _listed(drawables: List[Any]) -> str:
    return " and ".join(f"the {description}" for description in dict.fromkeys(map(_described, drawables)))


def _named(managers: "DrawableManager", name: str, object_type: Optional[str] = None) -> List[Any]:
    """The objects, of one type if given, that a name stands for (see the module docstring); [] for none."""
    if not name:
        return []
    candidates = [
        drawable
        for drawable in managers.drawables.get_all()
        if drawable.get_class_name() in DELETABLE_CLASSES and object_type in (None, _type_of(drawable))
    ]
    exact = [drawable for drawable in candidates if drawable.name == name or _is_segment_backwards(drawable, name)]
    return exact or [drawable for drawable in candidates if _points_spell(drawable, name)]


def _is_segment_backwards(drawable: Any, name: str) -> bool:
    return bool(drawable.get_class_name() == "Segment" and drawable.point2.name + drawable.point1.name == name)


def _points_spell(drawable: Any, name: str) -> bool:
    """Whether the present names of an object's points spell the name."""
    class_name = drawable.get_class_name()
    if class_name == "Segment":
        return _is_edge(name, drawable.point1, drawable.point2) or _is_edge(name, drawable.point2, drawable.point1)
    if class_name == "Vector":
        return _is_edge(name, drawable.origin, drawable.tip)
    if _type_of(drawable) != "polygon":
        return False
    corners = names_spelled_in(name)
    return "".join(corners) == name and sorted(corners) == sorted(corner.name for corner in drawable.get_vertices())


def _is_edge(name: str, start: Any, end: Any) -> bool:
    """Whether the name is the two points' names with nothing, a dash or an arrow between them."""
    if not (name.startswith(start.name) and name.endswith(end.name) and len(name) >= len(start.name) + len(end.name)):
        return False
    return name[len(start.name) : len(name) - len(end.name)].strip() in _EDGE_SIGNS


def _preference(drawable: Any, name: str, polygon_class: Optional[str]) -> Tuple[bool, bool, bool]:
    """Sorts objects of one type and one name: the class asked for, then the exact name, then points that spell it."""
    return (
        polygon_class is not None and drawable.get_class_name() != polygon_class,
        drawable.name != name,
        not _points_spell(drawable, name),
    )


def _deleters(managers: "DrawableManager") -> Dict[str, Callable[[Any], Any]]:
    """How each type is deleted: one undo step, with everything built on the object."""
    return {
        "point": managers.point_manager.remove_point,
        "segment": managers.segment_manager.remove_segment,
        "vector": managers.vector_manager.remove_vector,
        "polygon": managers.polygon_manager.remove_polygon,
        "angle": lambda angle: managers.angle_manager.delete_angle(angle.name),
        "circle": lambda circle: managers.circle_manager.delete_circle(circle.name),
        "circle_arc": lambda arc: managers.arc_manager.delete_circle_arc(arc.name),
        "ellipse": lambda ellipse: managers.ellipse_manager.delete_ellipse(ellipse.name),
        "label": lambda label: managers.label_manager.delete_label(label.name),
        "function": lambda function: _delete_function(managers, function),
        "colored_area": lambda area: managers.colored_area_manager.delete_colored_area(area.name),
        "graph": lambda graph: managers.graph_manager.delete_graph(graph.name),
        "plot": lambda plot: managers.statistics_manager.delete_plot(plot.name),
        "parameter": lambda parameter: managers.parameter_manager.delete_parameter(parameter.name),
    }


def _delete_function(managers: "DrawableManager", function: Any) -> bool:
    delete: Dict[str, Callable[[str], bool]] = {
        "Function": managers.function_manager.delete_function,
        "PiecewiseFunction": managers.piecewise_function_manager.delete_piecewise_function,
        "ParametricFunction": managers.parametric_function_manager.delete_parametric_function,
        "PolarFunction": managers.polar_function_manager.delete_polar_function,
        "ImplicitCurve": managers.implicit_curve_manager.delete_implicit_curve,
    }
    return bool(delete[function.get_class_name()](function.name))


def _same_name_left(managers: "DrawableManager", deleted: Any) -> str:
    """A sentence for another object of the same type and name, which another call would delete."""
    left = [drawable for drawable in _named(managers, deleted.name, _type_of(deleted)) if drawable.name == deleted.name]
    return f" Another object with this name is still there: {_listed(left)}." if left else ""


def _not_found_message(managers: "DrawableManager", name: str, given_type: Optional[str]) -> str:
    others = _named(managers, name)
    if others and given_type is not None:
        kind = given_type.replace("_", " ")
        return f"Nothing was deleted: no {kind} is named '{name}', but {_listed(others)} is on the canvas."
    if any(bar.name == name for bar in managers.drawables.get_by_class_name("Bar")):
        return f"Nothing was deleted: '{name}' is a bar of a chart; delete the chart (object_type plot) instead."
    return (
        f"Nothing was deleted: nothing on the canvas is named '{name}'. get_current_canvas_state lists the names "
        "(drawable_types limits it to one kind, e.g. ['Points'])."
    )
