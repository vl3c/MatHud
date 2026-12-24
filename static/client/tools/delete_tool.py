"""delete_object: the one AI tool that deletes something drawn, whatever its kind.

``DELETABLE_CLASSES`` names every drawable class the tool deletes, with the object type the model
gives and the words its answers use; ``_deleters`` says which manager deletes each type.

The object is found by its name, in this order (``_named``):

1. objects with exactly this name; a segment also by its end points the other way round (BA for AB),
2. a segment or vector whose end points spell the name, as the canvas text shows the edges of a
   graph (Paris-Rome, A->B), a polygon by its corners in turn from any of them (BCDA, DCBA), and
   a curve written with its variable (f(x) for f).

One name can fit two kinds (the segment and the vector AB): the call is refused until it gives the
type. Two objects of one kind can share a name too. When one of them is the vector AB from before a
point was renamed, the one whose points spell the name now goes first, and the answer says that
another is left. When the points of both spell it (the edges 1-12 and 11-2 are both named 112), the
call is refused until it names the end points; so it is for the quadrilateral and the rectangle ABCD
until it gives that type.

No browser imports, so server-side pytest can import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from managers.plot_kinds import PLOT_CLASS_NAMES
from managers.point_lookup import names_spelled_in

if TYPE_CHECKING:
    from managers.drawable_manager import DrawableManager
    from view.canvas import Canvas


class Wanted(NamedTuple):
    """The type a call asks for: its word, the object type and, for a word such as rectangle, the classes it fits."""

    word: str
    object_type: str
    class_names: Tuple[str, ...] = ()

    def fits(self, drawable: Any) -> bool:
        if self.class_names:
            return drawable.get_class_name() in self.class_names
        return _type_of(drawable) == self.object_type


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
    "LocusCurve": Deletable("function", "path"),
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
    "Dataset": Deletable("dataset", "dataset"),
}

OBJECT_TYPES: Tuple[str, ...] = tuple(dict.fromkeys(entry.object_type for entry in DELETABLE_CLASSES.values()))

# Words for one class of a type, with the classes they fit, the best first. A rectangle is a quadrilateral.
_CLASS_WORDS: Dict[str, Tuple[str, ...]] = {
    **{entry.words: (name,) for name, entry in DELETABLE_CLASSES.items() if entry.object_type == "polygon"},
    "quadrilateral": ("Quadrilateral", "Rectangle"),
    "square": ("Rectangle",),
    "edge": ("Segment", "Vector"),
    "piecewise_function": ("PiecewiseFunction",),
    "parametric_function": ("ParametricFunction",),
    "polar_function": ("PolarFunction",),
    "implicit_curve": ("ImplicitCurve",),
    "locus": ("LocusCurve",),
    "path": ("LocusCurve",),
}
# Other words a model may give for a type; the schema's enum is not enforced for every provider.
_TYPE_WORDS: Dict[str, str] = {
    "line": "segment",
    "line_segment": "segment",
    "arc": "circle_arc",
    "curve": "function",
    "area": "colored_area",
    "region": "colored_area",
    "shaded_region": "colored_area",
    "tree": "graph",
    "chart": "plot",
    "histogram": "plot",
    "slider": "parameter",
    "table": "dataset",
    "data": "dataset",
    "text": "label",
}
# What may stand between the end points of an edge: "AB", "A-B", "A->B"
_EDGE_SIGNS = ("", "-", "–", "->", "→")


def delete_object_tool(canvas: "Canvas") -> Callable[..., Any]:
    """The delete_object tool of a canvas."""

    def delete_object(name: str, object_type: Optional[str] = None) -> Any:
        """Delete one object by name and say what was deleted.

        Raises:
            ValueError: Nothing has the name, several objects have it and nothing says which one is
                meant, or the type is unknown
        """
        managers = canvas.drawable_manager
        wanted = str(name or "").strip()
        wanted_type = _read_type(object_type)
        found = _named(managers, wanted, wanted_type)
        if not found:
            raise ValueError(_not_found_message(managers, wanted, wanted_type))
        types = list(dict.fromkeys(_type_of(drawable) for drawable in found))
        if len(types) > 1:
            raise ValueError(
                f"'{wanted}' names {_listed(found)}; give object_type ({' or '.join(types)}) to say which."
            )
        target = _best(found, wanted, wanted_type)
        same_type = _named(managers, target.name, Wanted(types[0], types[0]))
        left = [drawable for drawable in same_type if drawable is not target and drawable.name == target.name]
        description = _described(target, with_ends=bool(left))
        if not _deleters(managers)[types[0]](target):
            return False
        return f"Deleted the {description}.{_same_name_left(managers, left)}"

    return delete_object


def _read_type(object_type: Optional[str]) -> Optional[Wanted]:
    """The type asked for; None when the call gives none."""
    word = str(object_type or "").strip().lower().replace(" ", "_")
    if not word:
        return None
    if word in OBJECT_TYPES:
        return Wanted(word, word)
    if word in _CLASS_WORDS:
        class_names = _CLASS_WORDS[word]
        return Wanted(word, DELETABLE_CLASSES[class_names[0]].object_type, class_names)
    if word in _TYPE_WORDS:
        return Wanted(_TYPE_WORDS[word], _TYPE_WORDS[word])
    raise ValueError(f"'{object_type}' is not an object type; use one of: {', '.join(OBJECT_TYPES)}, or null.")


def _type_of(drawable: Any) -> str:
    return DELETABLE_CLASSES[drawable.get_class_name()].object_type


def _described(drawable: Any, with_ends: bool = False) -> str:
    """ "triangle ABC", "polar function r1"; with its end points, "segment 112 (1-12)"."""
    ends = _ends(drawable) if with_ends else ""
    return f"{DELETABLE_CLASSES[drawable.get_class_name()].words} {drawable.name}{f' ({ends})' if ends else ''}"


def _ends(drawable: Any) -> str:
    """The end points as the canvas text writes them: "1-12" for a segment, "1->12" for a vector; "" for others."""
    if drawable.get_class_name() == "Segment":
        return f"{drawable.point1.name}-{drawable.point2.name}"
    if drawable.get_class_name() == "Vector":
        return f"{drawable.origin.name}->{drawable.tip.name}"
    return ""


def _listed(drawables: List[Any], with_ends: bool = False) -> str:
    descriptions = dict.fromkeys(_described(drawable, with_ends) for drawable in drawables)
    return " and ".join(f"the {description}" for description in descriptions)


def _named(managers: "DrawableManager", name: str, wanted_type: Optional[Wanted] = None) -> List[Any]:
    """The objects, of one type if given, that a name stands for (see the module docstring); [] for none."""
    if not name:
        return []
    candidates = [
        drawable
        for drawable in managers.drawables.get_all()
        if drawable.get_class_name() in DELETABLE_CLASSES and (wanted_type is None or wanted_type.fits(drawable))
    ]
    exact = [drawable for drawable in candidates if drawable.name == name or _is_segment_backwards(drawable, name)]
    return exact or [
        drawable for drawable in candidates if _points_spell(drawable, name) or _is_dataset(drawable, name)
    ]


def _is_segment_backwards(drawable: Any, name: str) -> bool:
    return bool(drawable.get_class_name() == "Segment" and drawable.point2.name + drawable.point1.name == name)


def _is_dataset(drawable: Any, name: str) -> bool:
    """The dataset tools ignore case in names."""
    return bool(drawable.get_class_name() == "Dataset" and drawable.name.casefold() == name.casefold())


def _points_spell(drawable: Any, name: str) -> bool:
    """Whether the present names of an object's points spell the name, or it is a curve's name with its variable."""
    class_name = drawable.get_class_name()
    if class_name == "Segment":
        return _is_edge(name, drawable.point1, drawable.point2) or _is_edge(name, drawable.point2, drawable.point1)
    if class_name == "Vector":
        return _is_edge(name, drawable.origin, drawable.tip)
    if _type_of(drawable) == "function":
        return name in [f"{drawable.name}({variable})" for variable in ("x", "t", "θ", "theta")]
    if _type_of(drawable) != "polygon":
        return False
    corners = [corner.name for corner in drawable.get_vertices()]
    spelled = names_spelled_in(name)
    return "".join(spelled) == name and (_is_rotation(spelled, corners) or _is_rotation(spelled, corners[::-1]))


def _is_rotation(names: List[str], corners: List[str]) -> bool:
    """Whether the names are the corners in turn, from any of them."""
    return any(names == corners[start:] + corners[:start] for start in range(len(corners)))


def _is_edge(name: str, start: Any, end: Any) -> bool:
    """Whether the name is the two points' names with nothing, a dash or an arrow between them."""
    if not (name.startswith(start.name) and name.endswith(end.name) and len(name) >= len(start.name) + len(end.name)):
        return False
    return name[len(start.name) : len(name) - len(end.name)].strip() in _EDGE_SIGNS


def _best(found: List[Any], name: str, wanted_type: Optional[Wanted]) -> Any:
    """The object meant among those of one type that have the name.

    The class asked for goes first, then the exact name, then points that spell it now.

    Raises:
        ValueError: Several fit equally well, and their end points or polygon types tell them apart
    """

    def rank(drawable: Any) -> Tuple[int, bool, bool]:
        class_names = wanted_type.class_names if wanted_type is not None else ()
        class_rank = class_names.index(drawable.get_class_name()) if class_names else 0
        return class_rank, drawable.name != name, not _points_spell(drawable, name)

    ranks = [rank(drawable) for drawable in found]
    best = [drawable for drawable, its_rank in zip(found, ranks) if its_rank == min(ranks)]
    ends = [_ends(drawable) for drawable in best if _ends(drawable)]
    if len(set(ends)) > 1:
        raise ValueError(f"'{name}' names {_listed(best, with_ends=True)}; give {' or '.join(ends)} as the name.")
    words = list(dict.fromkeys(DELETABLE_CLASSES[drawable.get_class_name()].words for drawable in best))
    if len(words) > 1 and set(words) <= set(_CLASS_WORDS):
        raise ValueError(f"'{name}' names {_listed(best)}; give object_type ({' or '.join(words)}) to say which.")
    return best[0]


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
        "dataset": lambda dataset: managers.dataset_manager.delete_dataset(dataset.name),
    }


def _delete_function(managers: "DrawableManager", function: Any) -> bool:
    delete: Dict[str, Callable[[str], bool]] = {
        "Function": managers.function_manager.delete_function,
        "PiecewiseFunction": managers.piecewise_function_manager.delete_piecewise_function,
        "ParametricFunction": managers.parametric_function_manager.delete_parametric_function,
        "PolarFunction": managers.polar_function_manager.delete_polar_function,
        "ImplicitCurve": managers.implicit_curve_manager.delete_implicit_curve,
        "LocusCurve": managers.locus_manager.delete_locus,
    }
    return bool(delete[function.get_class_name()](function.name))


def _same_name_left(managers: "DrawableManager", candidates: List[Any]) -> str:
    """A sentence for the other objects of the deleted one's type and name that are still drawn."""
    drawn = managers.drawables.get_all()
    left = [drawable for drawable in candidates if any(drawable is other for other in drawn)]
    return f" Another object with this name is still there: {_listed(left, with_ends=True)}." if left else ""


def _not_found_message(managers: "DrawableManager", name: str, wanted_type: Optional[Wanted]) -> str:
    others = _named(managers, name)
    if others and wanted_type is not None:
        kind = wanted_type.word.replace("_", " ")
        return f"Nothing was deleted: no {kind} is named '{name}', but {_listed(others)} is on the canvas."
    if any(bar.name == name for bar in managers.drawables.get_by_class_name("Bar")):
        return f"Nothing was deleted: '{name}' is a bar of a chart; delete the chart (object_type plot) instead."
    return (
        f"Nothing was deleted: nothing on the canvas is named '{name}'. get_current_canvas_state lists the names "
        "(drawable_types limits it to one kind, e.g. ['Points'])."
    )
