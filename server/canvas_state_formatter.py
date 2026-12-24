"""
Canvas state rendering for LLM prompts.

The client serializes the canvas with ``Canvas.get_canvas_state()``: a dict of
drawable buckets (``Points``, ``Segments``, ``Triangles``, ...) plus viewport
metadata. Sent verbatim, that JSON is expensive for the model to read: float
noise such as ``199.20000000000002`` costs one token per digit on local models,
render-only fields (``_p1_coords``, ``circle_formula``) repeat information, and
facts the model is asked about (lengths, areas, angle sizes) are not present.

This module turns the state into prompt text. It is pure (no Flask, no I/O):

``render_text``      one object per line, math notation first, with facts
                     computed from the coordinates (``AB = Segment(A, B)  len 4``)
``render_min_json``  the JSON state with noise removed and numbers rounded
``render_delta``     the changes between two states, one line per object
``render_state``     dispatch on a ``CanvasFormat``
``render_update``    what to tell the model after a tool batch changed the canvas
                     (the changes are text lines in every format; see render_delta)

After a tool batch, a ``view_note`` line (server/canvas_view_note.py) can be passed
to ``render_update``: the last line of ``[canvas changes]``, or, when the full canvas
is sent instead, a header line in text (which the budget never trims) or a
``"view_note"`` key in min_json.

Budget: ``render_text`` and ``render_min_json`` accept ``budget_tokens``. In
text, large scenes first pack points several per line, then drop the least
important objects; min_json keeps the same fraction of every bucket. Either
way a note tells the model to call ``get_current_canvas_state`` for the rest.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from server.token_estimation import estimate_tokens_from_text

_logger = logging.getLogger("mathud")

CanvasFormat = Literal["json", "min_json", "text"]
CANVAS_FORMATS: Tuple[CanvasFormat, ...] = ("json", "min_json", "text")

SIGNIFICANT_DIGITS = 6
VIEW_SIGNIFICANT_DIGITS = 4

# Values closer to zero than this are float noise (e.g. cos(pi/2) * r).
_ZERO_EPSILON = 1e-11
# Values this close (relative) to an integer are printed as that integer.
_INTEGER_RELATIVE_EPSILON = 1e-9
# Relative tolerance for "point lies on circle".
_ON_CIRCLE_RELATIVE_TOLERANCE = 1e-6
# "passes through" is checked for every circle/point pair; skip it on scenes larger than this.
_MAX_ON_CIRCLE_CHECKS = 20000

# Longest list shown inline for asymptotes, discontinuities and similar lists.
_MAX_INLINE_LIST = 8
# Longest computation result shown before it is cut.
_MAX_COMPUTATION_RESULT_CHARS = 200
# Points are packed several per line when there are more than this many.
_PACK_POINTS_THRESHOLD = 8
_POINTS_PER_PACKED_ROW = 6

# Keys the client adds to the prompt's canvas_state only (never to saved workspaces) so the
# view note (server/canvas_view_note.py) can measure the drawing on screen: the canvas size in
# CSS pixels, {"width": w, "height": h}, and the sampled box of every function graph and curve,
# {bucket: {name: {"box": [left, right, bottom, top], "clipped": bool}}}.
CANVAS_SIZE_KEY = "canvas_size_px"
CURVE_EXTENTS_KEY = "curve_extents"

# Top-level keys describing the viewport rather than drawables.
_VIEW_KEYS = frozenset(
    {
        "Cartesian_System_Visibility",
        "current_tick_spacing",
        "default_tick_spacing",
        "current_tick_spacing_repr",
        "min_tick_spacing",
        "visible",
        "coordinate_system",
        CANVAS_SIZE_KEY,
        CURVE_EXTENTS_KEY,
    }
)
_COMPUTATIONS_KEY = "computations"

# Colors that are not worth showing: the drawable default (black), and blue for angles, whose default it is.
_DEFAULT_COLORS = frozenset({"", "black"})
_DEFAULT_ANGLE_COLORS = _DEFAULT_COLORS | {"blue"}
_DEFAULT_AREA_COLOR = "lightblue"
_DEFAULT_AREA_OPACITY = 0.3
_DEFAULT_LABEL_FONT_SIZE = 14.0

# Fields that only exist for rendering/persistence and never reach the model.
_RENDER_ONLY_FIELDS = frozenset(
    {
        "_p1_coords",
        "_p2_coords",
        "_origin_coords",
        "_tip_coords",
        "circle_formula",
        "ellipse_formula",
        "num_sample_points",
        "reference_scale_factor",
        "geometry_snapshot",
        "resolution",
        # Graph ownership bookkeeping: which reused drawables deleting the graph keeps.
        "preexisting_points",
        "preexisting_edges",
        "edge_label_records",
        # A dataset's rows; its "summary" is shown
        "table",
    }
)

OMITTED_NOTE = "call get_current_canvas_state with object_names to see them"

JsonDict = Dict[str, Any]
Point2D = Tuple[float, float]


# --------------------------------------------------------------------------- numbers


def format_number(value: Any, significant_digits: int = SIGNIFICANT_DIGITS) -> str:
    """Format a number compactly: snap float noise, keep at most N significant digits.

    Non-numbers are returned via ``str`` so callers can pass raw state values.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    try:
        number = float(value)
    except OverflowError:  # an int too large for a float
        return str(value)
    if not math.isfinite(number):
        return str(value)
    if abs(number) < _ZERO_EPSILON:
        return "0"
    nearest = round(number)
    if abs(number - nearest) <= _INTEGER_RELATIVE_EPSILON * max(1.0, abs(number)):
        return str(int(nearest))
    text = f"{number:.{significant_digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        if "." in mantissa:
            mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exponent)}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def round_numbers(value: Any) -> Any:
    """Recursively round floats the way ``format_number`` prints them."""
    if isinstance(value, float):
        text = format_number(value)
        try:
            number = float(text)
        except ValueError:
            return value
        return int(number) if number.is_integer() else number
    if isinstance(value, dict):
        return {key: round_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_numbers(item) for item in value]
    return value


_LONG_DECIMAL = re.compile(r"(?<![A-Za-z_\d.])(\d+\.\d{7,})")


def format_expression(expression: Any) -> str:
    """Shorten over-long decimal literals inside an expression (e.g. regression fits)."""
    if not isinstance(expression, str):
        return str(expression)
    return _LONG_DECIMAL.sub(lambda match: format_number(float(match.group(1))), expression)


def _point_text(x: Any, y: Any) -> str:
    return f"({format_number(x)}, {format_number(y)})"


def _compact_json(value: Any) -> str:
    return json.dumps(round_numbers(value), separators=(",", ":"), ensure_ascii=False)


def _as_float(value: Any) -> Optional[float]:
    """Return ``value`` as a finite float, or None for anything that is not a real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_number(value: Any) -> bool:
    return _as_float(value) is not None


def _differs(value: Any, default: float) -> bool:
    """True when ``value`` is a number other than ``default``."""
    number = _as_float(value)
    return number is not None and abs(number - default) > 1e-9


def _position(args: Mapping[str, Any]) -> JsonDict:
    position = args.get("position")
    return position if isinstance(position, dict) else {}


def _is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and len(value) == 0)


def _as_list(value: Any) -> List[Any]:
    """Return a list-typed field as a list: None/empty gives [], a lone scalar gives [value]."""
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if _is_empty(value) or value is False:
        return []
    return [value]


def _single_line_strings(value: Any) -> Any:
    """Escape line breaks in every string (names, labels, expressions, keys).

    The text format is one object per line inside a <canvas> block, so a name
    or label must not be able to start a new line (or close the block early).
    """
    if isinstance(value, str):
        return value.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\n")
    if isinstance(value, dict):
        return {_single_line_strings(key): _single_line_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_single_line_strings(item) for item in value]
    return value


def _inline_list(values: Sequence[Any]) -> str:
    shown = ", ".join(format_number(v) for v in values[:_MAX_INLINE_LIST])
    if len(values) > _MAX_INLINE_LIST:
        shown += f" (+{len(values) - _MAX_INLINE_LIST} more)"
    return shown


# --------------------------------------------------------------------------- scene index

# The args that name one point, or one segment, an object is built on.
_POINT_REFERENCES = frozenset({"origin", "tip", "center", "point1_name", "point2_name"})
_SEGMENT_REFERENCES = frozenset({"segment", "segment1", "segment2", "segment1_name", "segment2_name", "chord_segment"})
_VERTEX_KEY = re.compile(r"^p(\d+)$")


class _Scene:
    """Name lookups over a raw state so renderers can compute facts from coordinates."""

    def __init__(self, state: Mapping[str, Any]) -> None:
        self.state = state
        # Facts are never computed from ambiguous (duplicated) point names.
        duplicate_points = _duplicate_names(state).get("Points", set())
        self.points: Dict[str, Point2D] = {}
        # Objects that are hidden because they are not defined now: no facts are given about them.
        self.hidden_points = {str(item.get("name")) for item in _items(state, "Points") if _is_hidden(item)}
        for item in _items(state, "Points"):
            name = str(item.get("name", ""))
            if name in self.hidden_points:
                continue
            position = _args(item).get("position")
            if name in duplicate_points or not isinstance(position, dict):
                continue
            x, y = _as_float(position.get("x")), _as_float(position.get("y"))
            if x is not None and y is not None:
                self.points[name] = (x, y)
        self.segments: Dict[str, Tuple[str, str]] = {}
        self.segment_items: Dict[str, JsonDict] = {}
        for item in _items(state, "Segments"):
            args = _args(item)
            name = str(item.get("name", ""))
            self.segments[name] = (str(args.get("p1", "")), str(args.get("p2", "")))
            self.segment_items[name] = item
        self.hidden_segments = {name for name, ends in self.segments.items() if self.hidden_points & set(ends)}
        self.hidden_circles = {
            str(item.get("name"))
            for item in _items(state, "Circles")
            if _is_hidden(item) or str(_args(item).get("center")) in self.hidden_points
        }
        self.vector_items: Dict[str, JsonDict] = {str(v.get("name", "")): v for v in _items(state, "Vectors")}
        self.check_points_on_circles = len(self.points) * len(_items(state, "Circles")) <= _MAX_ON_CIRCLE_CHECKS
        self.graph_members: Set[str] = set()
        for bucket in _GRAPH_BUCKETS:
            for graph in _items(state, bucket):
                args = _args(graph)
                self.graph_members.update(str(name) for name in _as_list(args.get("segments")))
                self.graph_members.update(str(name) for name in _as_list(args.get("vectors")))

    def xy(self, name: Any) -> Optional[Point2D]:
        return self.points.get(str(name)) if name else None

    def stands_on_hidden(self, args: Mapping[str, Any]) -> bool:
        """Whether an object with these args is built on something hidden, and so is hidden itself."""
        if not (self.hidden_points or self.hidden_circles):
            return False
        points = {str(value) for key, value in args.items() if key in _POINT_REFERENCES or _VERTEX_KEY.match(key)}
        points.update(str(value) for key in ("points", "vertices") for value in _as_list(args.get(key)))
        circles = {str(args.get(key)) for key in ("circle", "circle_name")}
        segments = {str(value) for key, value in args.items() if key in _SEGMENT_REFERENCES}
        segments.update(str(value) for value in _as_list(args.get("segments")))
        return bool(points & self.hidden_points or circles & self.hidden_circles or segments & self.hidden_segments)

    def distance(self, first: Any, second: Any) -> Optional[float]:
        a, b = self.xy(first), self.xy(second)
        if a is None or b is None:
            return None
        return math.dist(a, b)


def _is_hidden(item: Mapping[str, Any]) -> bool:
    return bool(_args(item).get("undefined"))


def _items(state: Mapping[str, Any], bucket: str) -> List[JsonDict]:
    items = state.get(bucket)
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _args(item: Mapping[str, Any]) -> JsonDict:
    args = item.get("args")
    return args if isinstance(args, dict) else {}


def _duplicate_names(state: Mapping[str, Any]) -> Dict[str, Set[str]]:
    duplicates: Dict[str, Set[str]] = {}
    for bucket, items in state.items():
        # Computations have no names; tools never address them by name.
        if bucket == _COMPUTATIONS_KEY or not isinstance(items, list):
            continue
        seen: Set[str] = set()
        for item in items:
            if not isinstance(item, dict) or _is_empty(item.get("name")):
                continue
            name = str(item["name"])
            if name in seen:
                duplicates.setdefault(bucket, set()).add(name)
            seen.add(name)
    return duplicates


# --------------------------------------------------------------------------- shared line pieces


def _color_suffix(args: Mapping[str, Any], defaults: FrozenSet[str] = _DEFAULT_COLORS) -> str:
    color = args.get("color")
    if _is_empty(color) or (isinstance(color, str) and color in defaults):
        return ""
    return f" color {color}"


def _segment_label_suffix(args: Mapping[str, Any]) -> str:
    label = args.get("label")
    if not isinstance(label, dict) or not label.get("text"):
        return ""
    hidden = "" if label.get("visible", True) else " (hidden)"
    return f' label "{label["text"]}"{hidden}'


def _extras_suffix(args: Mapping[str, Any], handled: Set[str]) -> str:
    """Show args a renderer does not know about so nothing is silently dropped."""
    extras = [
        f"{key} {_compact_json(value)}"
        for key, value in args.items()
        if key not in handled and key not in _RENDER_ONLY_FIELDS and not _is_empty(value)
    ]
    return f"  [{'; '.join(extras)}]" if extras else ""


def _range_text(low: Any, high: Any) -> str:
    low_text = format_number(low) if low is not None else "-inf"
    high_text = format_number(high) if high is not None else "inf"
    return f"[{low_text}, {high_text}]"


def _polygon_area(coords: Sequence[Point2D]) -> float:
    total = 0.0
    for index, (x1, y1) in enumerate(coords):
        x2, y2 = coords[(index + 1) % len(coords)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


# --------------------------------------------------------------------------- per-bucket line renderers
# Each renderer returns the text for one object ("name = Definition  facts"),
# or None when the object is shown elsewhere (graph edges inside their graph).

Renderer = Callable[[_Scene, JsonDict], Optional[str]]


def _render_parameter(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = (
        f"{item.get('name', '?')} = {format_number(args.get('value'))}  slider "
        f"[{format_number(args.get('min'))}, {format_number(args.get('max'))}] step {format_number(args.get('step'))}"
    )
    animation = args.get("animation")
    if isinstance(animation, dict):
        line += (
            f"; animating {animation.get('repeat', 'once')} from {format_number(animation.get('start'))} "
            f"to {format_number(animation.get('end'))} over {format_number(animation.get('duration'))} s"
        )
    return line + _extras_suffix(args, {"value", "min", "max", "step", "animation", "color"})


# A dataset with more columns than this is shown by their names; read_dataset and
# get_current_canvas_state give the rest.
_MAX_COLUMNS_WITH_FIGURES = 15


def _render_dataset(scene: _Scene, item: JsonDict) -> str:
    """'heights = Dataset(120 rows; sex text F 60, M 60; weight 45..110 mean 70.2, 2 missing; edit 3)'.

    Only the summary is shown (static/client/chat/prompt_canvas_state.py), never a whole table.
    """
    args = _args(item)
    summary = args.get("summary")
    if not isinstance(summary, dict):
        return f"{item.get('name', '?')} = Dataset(read it with read_dataset)"
    columns = [column for column in summary.get("columns") or [] if isinstance(column, dict)]
    parts = [f"{summary.get('rows')} row{'' if summary.get('rows') == 1 else 's'}"]
    if len(columns) > _MAX_COLUMNS_WITH_FIGURES:
        parts.append(f"{len(columns)} columns: " + ", ".join(_column_name(column) for column in columns))
    else:
        parts.extend(_column_text(column) for column in columns)
    if args.get("revision"):
        parts.append(f"edit {args['revision']}")
    text = f"{item.get('name', '?')} = Dataset({'; '.join(parts)})"
    if isinstance(summary.get("cells"), list):
        text += "  rows: " + " | ".join(", ".join(_cell_text(cell) for cell in row) for row in summary["cells"])
    return text


def _column_name(column: Mapping[str, Any]) -> str:
    name = str(column.get("name", "?"))
    return name if name.replace("_", "a").isalnum() else json.dumps(name, ensure_ascii=False)


def _column_text(column: Mapping[str, Any]) -> str:
    text = _column_name(column)
    if column.get("kind") == "number":
        text += f" {_figure(column.get('min'), 12)}..{_figure(column.get('max'), 12)}"
        text += f" mean {_figure(column.get('mean'))}"
    elif isinstance(column.get("categories"), dict):
        counts = (f"{_cell_text(category)} {count}" for category, count in column["categories"].items())
        text += f" text {', '.join(counts)}"
    elif column.get("distinct"):
        text += f" text, {column['distinct']} different"
    else:
        text += " empty"
    return f"{text}, {column['missing']} missing" if column.get("missing") else text


def _figure(value: Any, digits: int = SIGNIFICANT_DIGITS) -> str:
    """A column's figure; unlike a coordinate, 6e-11 is not 0, and 6e26 is not written digit by digit."""
    if isinstance(value, float) and (0 < abs(value) < 1e-6 or abs(value) >= 1e15):
        return f"{value:.{digits}g}"
    return format_number(value, digits)


def _cell_text(cell: Any) -> str:
    if cell is None:
        return "-"
    if not isinstance(cell, str):
        return format_number(cell)
    return json.dumps(cell, ensure_ascii=False) if cell == "-" or any(sign in cell for sign in ',;|"') else cell


def _definition_suffix(args: Mapping[str, Any], keys: Sequence[Tuple[str, str]]) -> str:
    """'  defined by x = a, y = a^2' for the parameter expressions an object's state holds."""
    parts = [f"{label} = {format_expression(args[key])}" for key, label in keys if args.get(key) is not None]
    if not parts:
        # Placed by a construction that does not exist now (see _render_construction)
        return "  (not defined now, so hidden; these are its last values)" if args.get("undefined") else ""
    text = "  defined by " + ", ".join(parts)
    if args.get("undefined"):
        text += " (undefined at the current parameter values, so not drawn; the coordinates are its last ones)"
    return text


_POINT_DEFINITION_KEYS = (("x_expression", "x"), ("y_expression", "y"))


def _render_point(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    position = _position(args)
    line = f"{item.get('name', '?')} = {_point_text(position.get('x'), position.get('y'))}"
    line += _definition_suffix(args, _POINT_DEFINITION_KEYS)
    handled = {"position", "color", "x_expression", "y_expression", "undefined"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _render_segment(scene: _Scene, item: JsonDict) -> Optional[str]:
    name = str(item.get("name", "?"))
    if name in scene.graph_members:
        return None
    args = _args(item)
    p1, p2 = args.get("p1"), args.get("p2")
    line = f"{name} = Segment({p1}, {p2})"
    length = scene.distance(p1, p2)
    if length is not None:
        line += f"  len {format_number(length)}"
    return (
        line + _segment_label_suffix(args) + _color_suffix(args) + _extras_suffix(args, {"p1", "p2", "label", "color"})
    )


def _render_vector(scene: _Scene, item: JsonDict) -> Optional[str]:
    name = str(item.get("name", "?"))
    if name in scene.graph_members:
        return None
    args = _args(item)
    origin, tip = args.get("origin"), args.get("tip")
    line = f"{name} = Vector({origin} -> {tip})"
    start, end = scene.xy(origin), scene.xy(tip)
    if start is not None and end is not None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        line += f"  <{format_number(dx)}, {format_number(dy)}> len {format_number(math.hypot(dx, dy))}"
    return (
        line
        + _segment_label_suffix(args)
        + _color_suffix(args)
        + _extras_suffix(args, {"origin", "tip", "label", "color"})
    )


def _polygon_vertices(args: Mapping[str, Any]) -> List[str]:
    for list_key in ("points", "vertices"):
        if isinstance(args.get(list_key), list):
            return [str(v) for v in args[list_key]]
    numbered = [(int(m.group(1)), str(value)) for key, value in args.items() if (m := _VERTEX_KEY.match(key))]
    return [value for _, value in sorted(numbered)]


def _cyclic_order(vertices: List[str], scene: _Scene) -> List[str]:
    """Order vertices around their centroid (Rectangle state lists them alphabetically)."""
    coords = [scene.xy(v) for v in vertices]
    if not coords or any(c is None for c in coords):
        return vertices
    points = [c for c in coords if c is not None]
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    angles = {v: math.atan2(p[1] - cy, p[0] - cx) for v, p in zip(vertices, points)}
    ordered = sorted(vertices, key=lambda v: angles[v])
    start = ordered.index(vertices[0])
    return ordered[start:] + ordered[:start]


def _polygon_renderer(kind: str, reorder: bool = False) -> Renderer:
    def render(scene: _Scene, item: JsonDict) -> str:
        args = _args(item)
        vertices = _polygon_vertices(args)
        if reorder:
            vertices = _cyclic_order(vertices, scene)
        line = f"{item.get('name', '?')} = {kind}({', '.join(vertices)})"
        types = [str(t) for t in _as_list(item.get("types")) if str(t).lower() != kind.lower()]
        if types:
            line += "  " + " ".join(types)
        coords = [scene.xy(v) for v in vertices]
        if len(coords) >= 3 and all(c is not None for c in coords):
            points = [c for c in coords if c is not None]
            sides = []
            for index, vertex in enumerate(vertices):
                following = vertices[(index + 1) % len(vertices)]
                length = math.dist(points[index], points[(index + 1) % len(points)])
                sides.append(f"{vertex}{following}={format_number(length)}")
            line += f"; sides {' '.join(sides)}; area {format_number(_polygon_area(points))}"
        handled = {"points", "vertices", "color"} | {key for key in args if _VERTEX_KEY.match(key)}
        return line + _color_suffix(args) + _extras_suffix(args, handled)

    return render


def _render_circle(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    center, radius = args.get("center"), args.get("radius")
    line = f"{item.get('name', '?')} = Circle(center {center}, r {format_number(radius)})"
    line += _definition_suffix(args, (("radius_expression", "r"),))
    r = _as_float(radius)
    if r is not None and not args.get("undefined"):
        line += f"  area {format_number(math.pi * r * r)}"
        center_xy = scene.xy(center)
        if center_xy is not None and r > 0 and scene.check_points_on_circles:
            on_circle = [
                name
                for name, point in scene.points.items()
                if name != center and abs(math.dist(point, center_xy) - r) <= _ON_CIRCLE_RELATIVE_TOLERANCE * r
            ]
            if on_circle:
                line += "; passes through " + ", ".join(on_circle)
    handled = {"center", "radius", "color", "radius_expression", "undefined"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


# What a construction places and from what, by its op; {0}, {1}, ... are its inputs.
_CONSTRUCTION_TEXTS: Dict[str, str] = {
    "midpoint": "midpoint of {0} and {1}",
    "perpendicular_bisector": "ends of the perpendicular bisector of {0} and {1}",
    "perpendicular_foot": "foot of the perpendicular from {0} to line {1}{2}",
    "angle_bisector": "end of the bisector of angle {1}{0}{2}",
    "parallel_line": "ends of the parallel to {1}{2} through {0}",
    "circumcircle": "circumcircle of {0}, {1}, {2}",
    "incircle": "incircle of {0}, {1}, {2}",
    "tangent_line": "ends of the tangent to {0} at {parameter}",
    "normal_line": "ends of the normal of {0} at {parameter}",
    "point_on_curve": "point on {curve} at {parameter}",
}
# What the parameter of a tangent or of a point on a curve is called, by the class of the curve
_TANGENT_PARAMETERS: Dict[str, str] = {
    "Function": "x",
    "PiecewiseFunction": "x",
    "ParametricFunction": "t",
    "PolarFunction": "θ",
    "Point": "t",  # the ends of a segment, for a point on it
}


def _construction_words(args: Mapping[str, Any]) -> Dict[str, str]:
    """What the texts name besides single inputs: a tangent's place, and the two objects that meet."""
    parameter = args.get("parameter")
    extended = _as_list(args.get("extended"))
    figures: List[str] = []
    points: List[str] = []
    letter = "angle"
    for reference in _as_list(args.get("inputs")):
        if not isinstance(reference, list) or len(reference) != 2:
            continue
        class_name, name = str(reference[0]), str(reference[1])
        letter = _TANGENT_PARAMETERS.get(class_name, letter)
        if class_name != "Point":
            figures.append(name)
            continue
        points.append(name)
        if len(points) == 2:  # the line through two points
            figures.append(("line " if len(figures) in extended else "") + points[0] + points[1])
            points = []
    figures += ["?"] * (2 - len(figures))
    place = parameter if isinstance(parameter, str) else format_number(parameter)
    return {"parameter": f"{letter} = {place}", "curve": figures[0], "first": figures[0], "second": figures[1]}


# What the text of a construction says already, or only the app has to know
_CONSTRUCTION_KEYS = {
    "op",
    "inputs",
    "outputs",
    "length",
    "reflex",
    "mirrored",
    "undefined",
    "parameter",
    "which",
    "sign",
    "after",
    "extended",
    "x_range",
}


def _render_intersections(scene: _Scene, item: JsonDict) -> Optional[str]:
    """'P, Q = intersections of AB and c1', at the first of the points that two objects share."""
    pair = _args(item).get("inputs"), _args(item).get("extended")
    points: List[str] = []
    for other in _items(scene.state, "Constructions"):
        args = _args(other)
        if args.get("op") != "intersection" or (args.get("inputs"), args.get("extended")) != pair:
            continue
        if not points and other is not item:
            return None  # told already
        names = [str(output[1]) for output in _as_list(args.get("outputs")) if isinstance(output, list)]
        points += [f"{name} (not defined now, so hidden)" if args.get("undefined") else name for name in names]
    words = _construction_words(_args(item))
    noun = "intersection" if len(points) == 1 else "intersections"
    return f"{', '.join(points)} = {noun} of {words['first']} and {words['second']}"


def _render_construction(scene: _Scene, item: JsonDict) -> Optional[str]:
    """'M = midpoint of A and B': the objects that follow the points they were constructed from."""
    args = _args(item)
    op = str(args.get("op", "?"))
    if op == "intersection":
        return _render_intersections(scene, item)
    inputs = [str(reference[1]) for reference in _as_list(args.get("inputs")) if isinstance(reference, list)]
    template = _CONSTRUCTION_TEXTS.get(op)
    try:
        text = template.format(*inputs, **_construction_words(args)) if template else f"{op} of {', '.join(inputs)}"
    except IndexError:
        text = f"{op} of {', '.join(inputs)}"
    outputs = [str(reference[1]) for reference in _as_list(args.get("outputs")) if isinstance(reference, list)]
    if len(outputs) == 2 and op in ("circumcircle", "incircle"):
        outputs = [f"{outputs[1]} (centre {outputs[0]})"]
    elif _as_list(args.get("outputs"))[1:] == [None] and op in ("circumcircle", "incircle"):
        text = f"centre of the {text}"  # its circle was deleted
    line = f"{', '.join(outputs)} = {text}"
    if args.get("length") is not None:
        line += f", length {format_number(args.get('length'))}"
    if args.get("reflex"):
        line += ", on the reflex side"
    if args.get("undefined"):
        line += "  (not defined now, so hidden)"
    return line + _extras_suffix(args, _CONSTRUCTION_KEYS)


def _render_ellipse(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    rx, ry = args.get("radius_x"), args.get("radius_y")
    rotation = args.get("rotation_angle")
    line = (
        f"{item.get('name', '?')} = Ellipse(center {args.get('center')}, rx {format_number(rx)}, ry {format_number(ry)}"
    )
    if _differs(rotation, 0.0):
        line += f", rotation {format_number(rotation)} deg"
    line += ")"
    radius_x, radius_y = _as_float(rx), _as_float(ry)
    if radius_x is not None and radius_y is not None:
        line += f"  area {format_number(math.pi * radius_x * radius_y)}"
    handled = {"center", "radius_x", "radius_y", "rotation_angle", "color"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _render_arc(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    p1, p2 = args.get("point1_name"), args.get("point2_name")
    cx, cy, radius = args.get("center_x"), args.get("center_y"), args.get("radius")
    major = bool(args.get("use_major_arc"))
    parts = [f"{p1} to {p2}"]
    if args.get("circle_name"):
        parts.append(f"on {args['circle_name']}")
    parts.append(f"center {_point_text(cx, cy)}, r {format_number(radius)}")
    line = f"{item.get('name', '?')} = Arc({', '.join(parts)}){' major' if major else ''}"
    start, end = scene.xy(p1), scene.xy(p2)
    if str(args.get("circle_name")) in scene.hidden_circles:
        start = end = None
    center_x, center_y, r = _as_float(cx), _as_float(cy), _as_float(radius)
    if start is not None and end is not None and center_x is not None and center_y is not None and r is not None:
        a1 = math.atan2(start[1] - center_y, start[0] - center_x)
        a2 = math.atan2(end[1] - center_y, end[0] - center_x)
        minor = abs(math.degrees(a2 - a1)) % 360.0
        minor = min(minor, 360.0 - minor)
        sweep = 360.0 - minor if major else minor
        line += f"  sweep {format_number(sweep)} deg, length {format_number(math.radians(sweep) * r)}"
    handled = {"point1_name", "point2_name", "center_x", "center_y", "radius", "circle_name", "use_major_arc", "color"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _angle_degrees(scene: _Scene, args: Mapping[str, Any]) -> Optional[Tuple[str, float]]:
    first = scene.segments.get(str(args.get("segment1_name")))
    second = scene.segments.get(str(args.get("segment2_name")))
    if not first or not second:
        return None
    shared = set(first) & set(second)
    if len(shared) != 1:
        return None
    vertex = shared.pop()
    arm1 = first[0] if first[1] == vertex else first[1]
    arm2 = second[0] if second[1] == vertex else second[1]
    v, p, q = scene.xy(vertex), scene.xy(arm1), scene.xy(arm2)
    if v is None or p is None or q is None or p == v or q == v:
        return None
    raw = abs(math.degrees(math.atan2(q[1] - v[1], q[0] - v[0]) - math.atan2(p[1] - v[1], p[0] - v[0]))) % 360.0
    small = min(raw, 360.0 - raw)
    return vertex, (360.0 - small if args.get("is_reflex") else small)


def _render_angle(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = Angle({args.get('segment1_name')}, {args.get('segment2_name')})"
    if args.get("is_reflex"):
        line += " reflex"
    measured = _angle_degrees(scene, args)
    if measured is not None:
        line += f"  vertex {measured[0]}, {format_number(measured[1])} deg"
    handled = {"segment1_name", "segment2_name", "is_reflex", "color"}
    return line + _color_suffix(args, _DEFAULT_ANGLE_COLORS) + _extras_suffix(args, handled)


def _function_features(args: Mapping[str, Any]) -> str:
    features = []
    for key, label in (
        ("vertical_asymptotes", "vertical asymptotes x ="),
        ("horizontal_asymptotes", "horizontal asymptotes y ="),
        ("point_discontinuities", "discontinuities at x ="),
        ("undefined_at", "undefined at x ="),
    ):
        values = args.get(key)
        if isinstance(values, list) and values:
            features.append(f"{label} {_inline_list(values)}")
    return ("; " + "; ".join(features)) if features else ""


_FUNCTION_FEATURE_KEYS = {"vertical_asymptotes", "horizontal_asymptotes", "point_discontinuities", "undefined_at"}


def _render_function(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')}(x) = {format_expression(args.get('function_string'))}"
    left, right = args.get("left_bound"), args.get("right_bound")
    if left is not None or right is not None:
        line += f"  on {_range_text(left, right)}"
    line += _function_features(args) + _source_text(args, "fitted to")
    handled = {"function_string", "left_bound", "right_bound", "color"} | _FUNCTION_FEATURE_KEYS | _SOURCE_KEYS
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _render_piecewise(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    pieces = []
    for piece in _as_list(args.get("pieces")):
        if not isinstance(piece, dict):
            continue
        open_bracket = "[" if piece.get("left_inclusive", True) and piece.get("left") is not None else "("
        close_bracket = "]" if piece.get("right_inclusive", True) and piece.get("right") is not None else ")"
        low = format_number(piece["left"]) if piece.get("left") is not None else "-inf"
        high = format_number(piece["right"]) if piece.get("right") is not None else "inf"
        text = f"{format_expression(piece.get('expression'))} on {open_bracket}{low}, {high}{close_bracket}"
        undefined_at = _as_list(piece.get("undefined_at"))
        if undefined_at:
            text += f" (undefined at {_inline_list(undefined_at)})"
        pieces.append(text)
    line = f"{item.get('name', '?')}(x) = piecewise {{ {'; '.join(pieces)} }}" + _function_features(args)
    return line + _color_suffix(args) + _extras_suffix(args, {"pieces", "color"} | _FUNCTION_FEATURE_KEYS)


def _render_parametric(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    t_min, t_max = args.get("t_min"), args.get("t_max")
    t_range = f"t in {_range_text(t_min, t_max)}"
    if not _differs(t_max, 2 * math.pi) and _is_number(t_max) and not _differs(t_min or 0, 0.0):
        t_range = "t in [0, 2pi]"
    line = (
        f"{item.get('name', '?')} = Curve(x(t) = {format_expression(args.get('x_expression'))}, "
        f"y(t) = {format_expression(args.get('y_expression'))}, {t_range})"
    )
    handled = {"x_expression", "y_expression", "t_min", "t_max", "color"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _render_polar(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    theta_min, theta_max = args.get("theta_min"), args.get("theta_max")
    theta_range = f"θ in {_range_text(theta_min, theta_max)}"
    if not _differs(theta_max, 2 * math.pi) and _is_number(theta_max) and not _differs(theta_min or 0, 0.0):
        theta_range = "θ in [0, 2pi]"
    line = f"{item.get('name', '?')} = PolarCurve(r(θ) = {format_expression(args.get('r_expression'))}, {theta_range})"
    handled = {"r_expression", "theta_min", "theta_max", "color"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _render_implicit(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = ImplicitCurve({args.get('equation')})"
    return line + _color_suffix(args) + _extras_suffix(args, {"equation", "color"})


def _render_locus(scene: _Scene, item: JsonDict) -> str:
    """'L1 = path of M as P moves: on the circle with centre (0, 0) and radius 2, x -2..2, y -2..2'."""
    args = _args(item)
    line = f"{item.get('name', '?')} = path of {args.get('point')} as {args.get('moving')} moves"
    path = args.get("path")
    looks: List[str] = []
    if isinstance(path, dict):
        if path.get("on"):
            looks.append(f"on {path['on']}")
        looks.extend(f"{axis} in {_range_text(*path[axis])}" for axis in ("x", "y") if _is_range(path.get(axis)))
        if path.get("goes_to_infinity"):
            looks.append("goes to infinity")
        if path.get("pieces"):
            looks.append(f"{path['pieces']} pieces")
    if looks:
        line += f": {', '.join(looks)}"
    if args.get("undefined"):
        line += "  (not defined now, so hidden)"
    return (
        line + _color_suffix(args) + _extras_suffix(args, {"point", "moving", "x_range", "path", "undefined", "color"})
    )


def _is_range(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2


def _area_style(args: Mapping[str, Any]) -> str:
    style = []
    color = args.get("color")
    if color and color != _DEFAULT_AREA_COLOR:
        style.append(f"color {color}")
    opacity = args.get("opacity")
    if _differs(opacity, _DEFAULT_AREA_OPACITY):
        style.append(f"opacity {format_number(opacity)}")
    return ("  " + " ".join(style)) if style else ""


def _render_functions_area(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    refs = [str(args[key]) for key in ("func1", "func2") if args.get(key) is not None]
    line = f"{item.get('name', '?')} = AreaBetween({', '.join(refs)}"
    if args.get("left_bound") is not None or args.get("right_bound") is not None:
        line += f", x in {_range_text(args.get('left_bound'), args.get('right_bound'))}"
    line += ")"
    handled = {"func1", "func2", "left_bound", "right_bound", "color", "opacity"}
    return line + _area_style(args) + _extras_suffix(args, handled)


def _render_function_segment_area(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = AreaBetween({args.get('func')}, segment {args.get('segment')})"
    return line + _area_style(args) + _extras_suffix(args, {"func", "segment", "color", "opacity"})


def _render_segments_area(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = AreaBetween(segment {args.get('segment1')}, {args.get('segment2')})"
    return line + _area_style(args) + _extras_suffix(args, {"segment1", "segment2", "color", "opacity"})


def _render_closed_shape_area(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    parts = [str(args.get("shape_type") or "region")]
    if args.get("segments"):
        parts.append("segments " + " ".join(str(s) for s in _as_list(args["segments"])))
    for key in ("circle", "ellipse", "chord_segment"):
        if args.get(key):
            parts.append(f"{key.replace('_', ' ')} {args[key]}")
    if args.get("expression"):
        parts.append(f'expression "{args["expression"]}"')
    if args.get("arc_clockwise"):
        parts.append("clockwise arc")
    line = f"{item.get('name', '?')} = ShadedRegion({'; '.join(parts)})"
    handled = {
        "shape_type",
        "segments",
        "circle",
        "ellipse",
        "chord_segment",
        "expression",
        "arc_clockwise",
        "points",
        "color",
        "opacity",
    }
    return line + _area_style(args) + _extras_suffix(args, handled)


def _render_inequality_area(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = InequalityRegion({args.get('inequality')})"
    return line + _area_style(args) + _extras_suffix(args, {"inequality", "color", "opacity"})


_GRAPH_BUCKETS: Tuple[str, ...] = ("UndirectedGraphs", "DirectedGraphs", "Trees", "Graphs")
_GRAPH_KINDS = {"UndirectedGraphs": "undirected", "DirectedGraphs": "directed", "Trees": "tree", "Graphs": "graph"}


def _edge_weight(item: Optional[JsonDict]) -> str:
    label = _args(item or {}).get("label")
    return str(label.get("text") or "").strip() if isinstance(label, dict) else ""


def _graph_renderer(bucket: str) -> Renderer:
    def render(scene: _Scene, item: JsonDict) -> str:
        args = _args(item)
        edges: List[str] = []
        vertices: List[str] = []
        weighted = False

        def add_edge(start: Any, end: Any, arrow: str, weight: str) -> None:
            edges.append(f"{start}{arrow}{end}" + (f" {weight}" if weight else ""))
            for vertex in (start, end):
                if vertex and str(vertex) not in vertices:
                    vertices.append(str(vertex))

        for name in _as_list(args.get("segments")):
            segment = scene.segment_items.get(str(name))
            seg_args = _args(segment or {})
            weight = _edge_weight(segment)
            weighted = weighted or bool(weight)
            add_edge(seg_args.get("p1", "?"), seg_args.get("p2", "?"), "-", weight)
        for name in _as_list(args.get("vectors")):
            vector = scene.vector_items.get(str(name))
            vec_args = _args(vector or {})
            weight = _edge_weight(vector)
            weighted = weighted or bool(weight)
            add_edge(vec_args.get("origin", "?"), vec_args.get("tip", "?"), "->", weight)
        for isolated in _as_list(args.get("isolated_points")):
            if str(isolated) not in vertices:
                vertices.append(str(isolated))

        properties = [_GRAPH_KINDS.get(bucket, "graph")] + (["weighted"] if weighted else [])
        if args.get("root"):
            properties.append(f"root {args['root']}")
        header = f"{item.get('name', '?')} = Graph({' '.join(properties)}; vertices {' '.join(vertices) or '(none)'})"
        header += _extras_suffix(args, {"segments", "vectors", "isolated_points", "root"})
        return header + f"\n  edges ({len(edges)}): " + (", ".join(edges) if edges else "(none)")

    return render


_DEFAULT_BAR_OPTIONS: Dict[str, float] = {"bar_spacing": 0.2, "bar_width": 1, "x_start": 0, "y_base": 0}


def _render_bars_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    values = _as_list(args.get("values"))
    labels = _as_list(args.get("labels_below")) or [str(index) for index in range(len(values))]
    pairs = ", ".join(f"{label} {format_number(value)}" for label, value in zip(labels, values))
    options = [
        f"{key} {format_number(args[key])}"
        for key, default in _DEFAULT_BAR_OPTIONS.items()
        if _differs(args.get(key), default)
    ]
    if args.get("labels_above"):
        options.append("labels above " + "/".join(str(label) for label in _as_list(args["labels_above"])))
    if args.get("fill_color") not in (None, _DEFAULT_AREA_COLOR):
        options.append(f"fill {args['fill_color']}")
    if args.get("stroke_color"):
        options.append(f"stroke {args['stroke_color']}")
    line = f"{item.get('name', '?')} = BarChart({pairs})" + (("  " + " ".join(options)) if options else "")
    handled = {"plot_type", "values", "labels_below", "labels_above", "fill_color", "stroke_color", "fill_opacity"}
    line += _source_text(args)
    return line + _extras_suffix(args, handled | _SOURCE_KEYS | set(_DEFAULT_BAR_OPTIONS))


# Data plots list their data only when it is this short; longer data is summarized.
MAX_LISTED_DATA_VALUES = 24
MAX_LISTED_SCATTER_PAIRS = 12
MAX_LISTED_BIN_COUNTS = 50
MAX_LISTED_OUTLIERS = 10
_DATA_PLOT_HANDLED = {
    "plot_type",
    "data",
    "x_data",
    "y_data",
    "summary",
    "color",
    "fill_opacity",
    "bin_start",
    "bin_width",
    "bin_count",
    "normalize",
    "y_position",
    "box_height",
    "show_outliers",
}
_DATA_PLOT_BUCKETS = frozenset({"HistogramPlots", "BoxPlots", "ScatterPlots"})
# Sequence plots and cobwebs list this many terms or orbit values.
MAX_LISTED_SEQUENCE_VALUES = 12
_SEQUENCE_PLOT_HANDLED = {
    "plot_type",
    "expression",
    "start",
    "end",
    "initial_terms",
    "function",
    "x0",
    "steps",
    "summary",
    "color",
}
_SEQUENCE_PLOT_BUCKETS = frozenset({"SequencePlots", "CobwebPlots"})


def _summary(args: Mapping[str, Any]) -> Mapping[str, Any]:
    summary = args.get("summary")
    return summary if isinstance(summary, dict) else {}


def _numbers_text(values: Sequence[Any], limit: int, separator: str = ", ") -> str:
    shown = separator.join(format_number(value) for value in values[:limit])
    if len(values) > limit:
        shown += f"{separator}... ({len(values) - limit} more)"
    return shown


def _data_text(values: List[Any]) -> str:
    if len(values) <= MAX_LISTED_DATA_VALUES:
        return "; data " + ", ".join(format_number(value) for value in values)
    return f"; {len(values)} values, not listed"


_SOURCE_KEYS = {"source", "out_of_date"}


def _source_text(args: Mapping[str, Any], lead: str = "from") -> str:
    """'  from heights.weight where sex = F, out of date': the columns of a dataset it was made from."""
    source = args.get("source")
    if not isinstance(source, dict) or not source:
        return ""
    keys = [key for key in ("y_data", "values", "data", "x_data", "labels_below") if key in source]
    text = f"  {lead} " + " over ".join(str(source[key]) for key in keys)
    return text + (", out of date: the data have changed since" if args.get("out_of_date") else "")


def _data_plot_line(item: JsonDict, head: str, args: Mapping[str, Any]) -> str:
    line = f"{item.get('name', '?')} = {head})" + _source_text(args) + _color_suffix(args)
    return line + _extras_suffix(args, _DATA_PLOT_HANDLED | _SOURCE_KEYS)


def _render_histogram_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    data = _as_list(args.get("data"))
    counts = _as_list(_summary(args).get("counts"))
    head = (
        f"Histogram(n {len(data)}; {format_number(args.get('bin_count'))} "
        f"{'bin' if args.get('bin_count') == 1 else 'bins'} of width "
        f"{format_number(args.get('bin_width'))} from {format_number(args.get('bin_start'))}; "
        f"counts {_numbers_text(counts, MAX_LISTED_BIN_COUNTS, '/')}"
    )
    if args.get("normalize") == "density":
        head += "; density heights"
    excluded = _summary(args).get("excluded_count")
    if _is_number(excluded) and excluded:
        head += f"; {format_number(excluded)} values outside the bins"
    return _data_plot_line(item, head + _data_text(data), args)


def _render_box_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    summary = _summary(args)
    five = ", ".join(
        f"{label} {format_number(summary.get(key))}"
        for label, key in (("min", "min"), ("Q1", "q1"), ("median", "median"), ("Q3", "q3"), ("max", "max"))
    )
    head = f"BoxPlot(n {format_number(summary.get('n'))}; {five}"
    head += f"; whiskers {format_number(summary.get('whisker_low'))}..{format_number(summary.get('whisker_high'))}"
    if args.get("show_outliers", True):
        outliers = _as_list(summary.get("outliers"))
        head += "; outliers " + (_numbers_text(outliers, MAX_LISTED_OUTLIERS) if outliers else "none")
    else:
        head += "; outliers not marked"
    head += f"; at y {format_number(args.get('y_position'))}, height {format_number(args.get('box_height'))}"
    return _data_plot_line(item, head + _data_text(_as_list(args.get("data"))), args)


def _render_scatter_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    summary = _summary(args)
    xs, ys = _as_list(args.get("x_data")), _as_list(args.get("y_data"))
    head = (
        f"ScatterPlot(n {len(xs)}; x {format_number(summary.get('x_min'))}..{format_number(summary.get('x_max'))}, "
        f"y {format_number(summary.get('y_min'))}..{format_number(summary.get('y_max'))}"
    )
    r = summary.get("r")
    head += f"; r {format_number(r)}" if _is_number(r) else "; r undefined"
    if len(xs) <= MAX_LISTED_SCATTER_PAIRS:
        head += "; points " + ", ".join(f"({format_number(x)}, {format_number(y)})" for x, y in zip(xs, ys))
    else:
        head += f"; {len(xs)} pairs, not listed"
    return _data_plot_line(item, head, args)


def _sequence_plot_line(item: JsonDict, head: str, args: Mapping[str, Any]) -> str:
    line = f"{item.get('name', '?')} = {head})" + _color_suffix(args)
    return line + _extras_suffix(args, _SEQUENCE_PLOT_HANDLED)


def _initial_terms_text(args: Mapping[str, Any]) -> str:
    start: Any = args.get("start")
    initial = _as_list(args.get("initial_terms"))
    if not initial or not _is_number(start):
        return ""
    first = int(start)
    return "".join(
        f", u({format_number(first + offset)}) = {format_number(value)}" for offset, value in enumerate(initial)
    )


def _render_sequence_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    summary = _summary(args)
    terms = _as_list(summary.get("terms"))
    head = f"Sequence(u(n) = {args.get('expression', '?')}{_initial_terms_text(args)}; "
    head += f"n {format_number(args.get('start'))}..{format_number(args.get('end'))}; "
    head += f"terms {_numbers_text(terms, MAX_LISTED_SEQUENCE_VALUES)}" if terms else "no defined terms"
    if terms:
        head += f"; min {format_number(summary.get('min'))}, max {format_number(summary.get('max'))}"
        head += f"; {summary.get('trend')}"
    undefined = _as_list(summary.get("undefined_at"))
    if undefined:
        head += f"; undefined at n = {_numbers_text(undefined, MAX_LISTED_SEQUENCE_VALUES)}"
    if _is_number(summary.get("stopped_at")):
        head += f"; stops at n = {format_number(summary.get('stopped_at'))} (undefined)"
    return _sequence_plot_line(item, head, args)


def _stability_word(stable: Any, slope: Any = 0.0) -> str:
    """stable, unstable, neutral (|slope| about 1) or "stability unknown" (no slope)."""
    if stable is True:
        return "stable"
    if stable is False:
        return "unstable"
    return "stability unknown" if slope is None else "neutral"


def _orbit_behaviour_text(summary: Mapping[str, Any]) -> str:
    behaviour = summary.get("behaviour")
    after = f" after {format_number(summary.get('iterations'))} iterations"
    if behaviour == "fixed_point":
        slope = summary.get("slope")
        slope_text = "" if slope is None else f", slope {format_number(slope)}"
        return (
            f"fixed point {format_number(summary.get('fixed_point'))} "
            f"({_stability_word(summary.get('stable'), slope)}{slope_text})"
        )
    if behaviour == "cycle":
        cycle = _as_list(summary.get("cycle"))
        return (
            f"{format_number(summary.get('period'))}-cycle {_numbers_text(cycle, MAX_LISTED_SEQUENCE_VALUES)} "
            f"({_stability_word(summary.get('stable'), summary.get('multiplier'))})"
        )
    if behaviour == "escapes":
        return f"escapes at iteration {format_number(summary.get('escaped_at'))}"
    if behaviour == "undefined":
        return (
            f"undefined at iteration {format_number(summary.get('undefined_at'))} "
            f"(g undefined at x = {format_number(summary.get('undefined_input'))})"
        )
    if behaviour == "diverges":
        return "diverges" + after
    pattern = summary.get("pattern")
    if pattern == "shrinking" and summary.get("period"):
        return f"settling slowly into a {format_number(summary.get('period'))}-cycle" + after
    if pattern == "shrinking":
        return "no fixed point or cycle yet, changes still shrinking" + after
    if pattern == "monotone":
        return "no fixed point or cycle yet, still moving one way" + after
    return "no fixed point or cycle" + after


def _render_cobweb_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    summary = _summary(args)
    orbit = _as_list(summary.get("orbit"))
    head = (
        f"Cobweb(g(x) = {args.get('function', '?')}; x0 {format_number(args.get('x0'))}; "
        f"{format_number(max(len(orbit) - 1, 0))} steps; orbit {_numbers_text(orbit, MAX_LISTED_SEQUENCE_VALUES)}; "
        f"{_orbit_behaviour_text(summary)}"
    )
    return _sequence_plot_line(item, head, args)


# Distributions whose plots draw one bar per whole value k, over [k - 1/2, k + 1/2]
# (server_tests/test_plot_table_guards.py checks this against the distribution table).
DISCRETE_DISTRIBUTION_TYPES: FrozenSet[str] = frozenset({"binomial", "poisson", "geometric"})


def _distribution_head(args: Mapping[str, Any]) -> str:
    params = args.get("distribution_params") if isinstance(args.get("distribution_params"), dict) else {}
    parts = [str(args.get("distribution_type") or "distribution")]
    if params:
        parts.append(", ".join(f"{key} {format_number(value)}" for key, value in params.items()))
    bounds = args.get("bounds")
    if isinstance(bounds, dict) and (bounds.get("left") is not None or bounds.get("right") is not None):
        values = _discrete_values_text(args.get("distribution_type"), bounds)
        parts.append(values or f"on {_range_text(bounds.get('left'), bounds.get('right'))}")
    return "; ".join(parts)


def _discrete_values_text(distribution_type: Any, bounds: Mapping[str, Any]) -> Optional[str]:
    """ "values 0..10" for a discrete distribution's bars over [-0.5, 10.5], else None."""
    if distribution_type not in DISCRETE_DISTRIBUTION_TYPES:
        return None
    left, right = bounds.get("left"), bounds.get("right")
    if not (isinstance(left, (int, float)) and isinstance(right, (int, float))):
        return None
    return f"values {format_number(left + 0.5)}..{format_number(right - 0.5)}"


def _render_continuous_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = Distribution({_distribution_head(args)})"
    refs = []
    if args.get("function_name"):
        refs.append(f"curve {args['function_name']}")
    if args.get("fill_area_name"):
        refs.append(f"fill {args['fill_area_name']}")
    if refs:
        line += "  " + ", ".join(refs)
    handled = {"plot_type", "distribution_type", "distribution_params", "bounds", "function_name", "fill_area_name"}
    return line + _extras_suffix(args, handled | {"metadata"})


def _render_discrete_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = DiscreteDistribution({_distribution_head(args)})"
    if _is_number(args.get("bar_count")):
        line += f"  {format_number(args['bar_count'])} bars"
    if args.get("bar_labels"):
        line += " labelled " + "/".join(str(label) for label in _as_list(args["bar_labels"]))
    shade = args.get("shade_bounds")
    if isinstance(shade, dict):
        line += f"  shaded {_range_text(shade.get('left'), shade.get('right'))}"
    handled = {
        "shade_bounds",
        "plot_type",
        "distribution_type",
        "distribution_params",
        "bounds",
        "metadata",
        "bar_count",
        "bar_labels",
        "curve_color",
        "fill_color",
        "fill_opacity",
        "rectangle_names",
        "fill_area_names",
    }
    return line + _extras_suffix(args, handled)


def _render_plot(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = f"{item.get('name', '?')} = Plot({args.get('plot_type') or 'plot'}; {_distribution_head(args)})"
    return line + _extras_suffix(args, {"plot_type", "distribution_type", "distribution_params", "bounds", "metadata"})


def _render_bar(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    line = (
        f"{item.get('name', '?')} = Bar(x {_range_text(args.get('x_left'), args.get('x_right'))}, "
        f"y {_range_text(args.get('y_bottom'), args.get('y_top'))})"
    )
    texts = [str(args[key]) for key in ("label_text", "label_above_text", "label_below_text") if args.get(key)]
    if texts:
        line += "  labels " + "/".join(f'"{text}"' for text in texts)
    handled = {
        "x_left",
        "x_right",
        "y_bottom",
        "y_top",
        "label_text",
        "label_above_text",
        "label_below_text",
        "stroke_color",
        "fill_color",
        "fill_opacity",
    }
    return line + _extras_suffix(args, handled)


def _render_label(scene: _Scene, item: JsonDict) -> str:
    args = _args(item)
    position = _position(args)
    text = str(args.get("text", "")).replace("\n", "\\n")
    line = f'{item.get("name", "?")} = Text("{text}" at {_point_text(position.get("x"), position.get("y"))})'
    options = []
    if _differs(args.get("rotation_degrees"), 0.0):
        options.append(f"rotation {format_number(args['rotation_degrees'])} deg")
    if _differs(args.get("font_size"), _DEFAULT_LABEL_FONT_SIZE):
        options.append(f"font {format_number(args['font_size'])}")
    if args.get("visible") is False:
        options.append("hidden")
    render_mode = args.get("render_mode")
    if isinstance(render_mode, dict) and render_mode.get("kind") not in (None, "world"):
        options.append(f"render_mode {_compact_json(render_mode)}")
    line += (" " + " ".join(options)) if options else ""
    handled = {"position", "text", "color", "font_size", "rotation_degrees", "visible", "render_mode"}
    return line + _color_suffix(args) + _extras_suffix(args, handled)


def _generic_renderer(bucket: str) -> Renderer:
    kind = bucket[:-1] if bucket.endswith("s") else bucket

    def render(scene: _Scene, item: JsonDict) -> str:
        details = {key: value for key, value in item.items() if key != "name" and key not in _RENDER_ONLY_FIELDS}
        if isinstance(details.get("args"), dict):
            details["args"] = {k: v for k, v in details["args"].items() if k not in _RENDER_ONLY_FIELDS}
        return f"{item.get('name', '?')} = {kind}{_compact_json(details)}"

    return render


@dataclass(frozen=True)
class _BucketSpec:
    bucket: str
    group: str
    render: Renderer


# Output order: dependencies before the objects that reference them.
_BUCKET_SPECS: Tuple[_BucketSpec, ...] = (
    _BucketSpec("Datasets", "datasets", _render_dataset),
    _BucketSpec("Parameters", "parameters", _render_parameter),
    _BucketSpec("Points", "points", _render_point),
    _BucketSpec("Segments", "segments", _render_segment),
    _BucketSpec("Vectors", "vectors", _render_vector),
    _BucketSpec("Triangles", "polygons", _polygon_renderer("Triangle")),
    _BucketSpec("Rectangles", "polygons", _polygon_renderer("Rectangle", reorder=True)),
    _BucketSpec("Quadrilaterals", "polygons", _polygon_renderer("Quadrilateral")),
    _BucketSpec("Pentagons", "polygons", _polygon_renderer("Pentagon")),
    _BucketSpec("Hexagons", "polygons", _polygon_renderer("Hexagon")),
    _BucketSpec("Heptagons", "polygons", _polygon_renderer("Heptagon")),
    _BucketSpec("Octagons", "polygons", _polygon_renderer("Octagon")),
    _BucketSpec("Nonagons", "polygons", _polygon_renderer("Nonagon")),
    _BucketSpec("Decagons", "polygons", _polygon_renderer("Decagon")),
    _BucketSpec("GenericPolygons", "polygons", _polygon_renderer("Polygon")),
    _BucketSpec("Circles", "circles and arcs", _render_circle),
    _BucketSpec("Ellipses", "circles and arcs", _render_ellipse),
    _BucketSpec("CircleArcs", "circles and arcs", _render_arc),
    _BucketSpec("Angles", "angles", _render_angle),
    _BucketSpec("Constructions", "constructions", _render_construction),
    _BucketSpec("Functions", "functions", _render_function),
    _BucketSpec("PiecewiseFunctions", "functions", _render_piecewise),
    _BucketSpec("ParametricFunctions", "functions", _render_parametric),
    _BucketSpec("PolarFunctions", "functions", _render_polar),
    _BucketSpec("ImplicitCurves", "functions", _render_implicit),
    _BucketSpec("LocusCurves", "functions", _render_locus),
    _BucketSpec("FunctionsBoundedColoredAreas", "shaded areas", _render_functions_area),
    _BucketSpec("FunctionSegmentBoundedColoredAreas", "shaded areas", _render_function_segment_area),
    _BucketSpec("SegmentsBoundedColoredAreas", "shaded areas", _render_segments_area),
    _BucketSpec("ClosedShapeColoredAreas", "shaded areas", _render_closed_shape_area),
    _BucketSpec("InequalityColoredAreas", "shaded areas", _render_inequality_area),
    _BucketSpec("UndirectedGraphs", "graphs", _graph_renderer("UndirectedGraphs")),
    _BucketSpec("DirectedGraphs", "graphs", _graph_renderer("DirectedGraphs")),
    _BucketSpec("Trees", "graphs", _graph_renderer("Trees")),
    _BucketSpec("Graphs", "graphs", _graph_renderer("Graphs")),
    _BucketSpec("BarsPlots", "plots", _render_bars_plot),
    _BucketSpec("ContinuousPlots", "plots", _render_continuous_plot),
    _BucketSpec("DiscretePlots", "plots", _render_discrete_plot),
    _BucketSpec("HistogramPlots", "plots", _render_histogram_plot),
    _BucketSpec("BoxPlots", "plots", _render_box_plot),
    _BucketSpec("ScatterPlots", "plots", _render_scatter_plot),
    _BucketSpec("SequencePlots", "plots", _render_sequence_plot),
    _BucketSpec("CobwebPlots", "plots", _render_cobweb_plot),
    _BucketSpec("Plots", "plots", _render_plot),
    _BucketSpec("Bars", "plots", _render_bar),
    _BucketSpec("Labels", "text labels", _render_label),
)
_KNOWN_BUCKETS = frozenset(spec.bucket for spec in _BUCKET_SPECS)

# Budget degradation shrinks groups tier by tier; functions, graphs and polygons go last.
# Groups in one tier shrink together (same fraction kept) so no single kind vanishes first.
_TRUNCATION_TIERS: Tuple[Tuple[str, ...], ...] = (
    ("text labels", "computations", "other objects"),
    ("points", "segments", "vectors", "angles", "constructions"),
    ("shaded areas", "plots", "circles and arcs"),
    ("polygons", "functions", "graphs", "parameters", "datasets"),
)
# Steps of the kept-fraction search per tier.
_FRACTION_SEARCH_STEPS = 10


# --------------------------------------------------------------------------- object entries


@dataclass
class _Entry:
    key: Tuple[str, str]
    text: str


@dataclass
class _Group:
    name: str
    entries: List[_Entry] = field(default_factory=list)
    shown: Optional[int] = None  # None == all entries
    packed: bool = False

    def visible_entries(self) -> List[_Entry]:
        return self.entries if self.shown is None else self.entries[: self.shown]


def _entry_key(bucket: str, name: str, occurrence: int) -> Tuple[str, str]:
    return (bucket, name if occurrence == 0 else f"{name}#{occurrence + 1}")


def _bucket_entries(scene: _Scene, bucket: str, render: Renderer) -> List[_Entry]:
    entries: List[_Entry] = []
    occurrences: Dict[str, int] = {}
    for item in _items(scene.state, bucket):
        name = str(item.get("name", ""))
        occurrence = occurrences.get(name, 0)
        occurrences[name] = occurrence + 1
        text = render(scene, item)
        if text is not None and not _is_hidden(item) and scene.stands_on_hidden(_args(item)):
            text += "  (hidden now, since what it is built on is not defined)"
        if text is not None:
            entries.append(_Entry(_entry_key(bucket, name, occurrence), text))
    return entries


def _duplicate_warning(state: Mapping[str, Any]) -> Optional[str]:
    """One line naming duplicated object names (tools address objects by name)."""
    counts: List[str] = []
    for bucket, names in _duplicate_names(state).items():
        items = _items(state, bucket)
        for name in sorted(names):
            total = sum(1 for item in items if str(item.get("name", "")) == name)
            counts.append(f"{name} x{total} ({_kind_of((bucket, name))}s)")
    if not counts:
        return None
    return "! duplicate names, tools cannot tell these apart: " + ", ".join(counts)


def _computation_entries(state: Mapping[str, Any]) -> List[_Entry]:
    entries: List[_Entry] = []
    computations = state.get(_COMPUTATIONS_KEY)
    if not isinstance(computations, list):
        return entries
    for index, computation in enumerate(computations):
        if not isinstance(computation, dict):
            continue
        expression = str(computation.get("expression", ""))
        result = computation.get("result")
        result_text = (
            format_number(result)
            if _is_number(result)
            else (result if isinstance(result, str) else _compact_json(result))
        )
        if len(result_text) > _MAX_COMPUTATION_RESULT_CHARS:
            result_text = result_text[:_MAX_COMPUTATION_RESULT_CHARS] + "..."
        entries.append(_Entry((_COMPUTATIONS_KEY, expression or str(index)), f"calc {expression} = {result_text}"))
    return entries


def _collect_groups(state: Mapping[str, Any]) -> List[_Group]:
    """Render every object in the state, grouped, in output order."""
    scene = _Scene(state)
    groups: Dict[str, _Group] = {}
    for spec in _BUCKET_SPECS:
        entries = _bucket_entries(scene, spec.bucket, spec.render)
        if entries:
            groups.setdefault(spec.group, _Group(spec.group)).entries.extend(entries)
    for bucket, items in state.items():
        if bucket in _KNOWN_BUCKETS or bucket in _VIEW_KEYS or bucket == _COMPUTATIONS_KEY:
            continue
        if isinstance(items, list):
            entries = _bucket_entries(scene, bucket, _generic_renderer(bucket))
        elif not _is_empty(items):
            entries = [_Entry(("", bucket), f"{bucket}: {_compact_json(items)}")]
        else:
            entries = []
        if entries:
            groups.setdefault("other objects", _Group("other objects")).entries.extend(entries)
    computations = _computation_entries(state)
    if computations:
        groups["computations"] = _Group("computations", computations)
    return list(groups.values())


def _view_line(state: Mapping[str, Any]) -> Optional[str]:
    visibility = state.get("Cartesian_System_Visibility")
    if not isinstance(visibility, dict):
        return None
    x_range = _range_text_sig(visibility.get("left_bound"), visibility.get("right_bound"))
    y_range = _range_text_sig(visibility.get("bottom_bound"), visibility.get("top_bound"))
    parts = [f"view x {x_range} y {y_range}"]
    if _is_number(state.get("current_tick_spacing")):
        parts.append(f"grid {format_number(state['current_tick_spacing'])}")
    coordinate_system = state.get("coordinate_system")
    mode = coordinate_system.get("mode") if isinstance(coordinate_system, dict) else None
    if mode and mode != "cartesian":
        parts.append(f"{mode} coordinates")
    if state.get("visible") is False:
        parts.append("axes hidden")
    if mode == "polar" and isinstance(coordinate_system, dict) and coordinate_system.get("polar_grid_visible") is False:
        parts.append("polar grid hidden")
    return "; ".join(parts)


def _range_text_sig(low: Any, high: Any) -> str:
    return f"[{format_number(low, VIEW_SIGNIFICANT_DIGITS)}, {format_number(high, VIEW_SIGNIFICANT_DIGITS)}]"


# --------------------------------------------------------------------------- text format


def render_text(
    state: Mapping[str, Any],
    budget_tokens: Optional[int] = None,
    count_tokens: Callable[[str], int] = estimate_tokens_from_text,
    view_note: Optional[str] = None,
) -> str:
    """Render the state one object per line with engine-computed facts.

    Args:
        state: A ``get_canvas_state()`` dict (possibly filtered).
        budget_tokens: Optional token budget; larger scenes are packed and truncated.
        count_tokens: Token counter used for the budget (heuristic by default).
        view_note: Optional ``view_note`` line, placed under the view line; header
            lines are never trimmed, so it survives the budget.
    """
    state = _single_line_strings(state)
    return _render_text_groups(state, _collect_groups(state), budget_tokens, count_tokens, view_note)


def _render_text_groups(
    state: Mapping[str, Any],
    groups: List[_Group],
    budget_tokens: Optional[int],
    count_tokens: Callable[[str], int] = estimate_tokens_from_text,
    view_note: Optional[str] = None,
) -> str:
    """Assemble already-rendered groups of a single-line state, fitting the budget."""
    header = [line for line in (_view_line(state), view_note, _duplicate_warning(state)) if line]
    text = _assemble(header, groups)
    if budget_tokens is None or budget_tokens <= 0 or count_tokens(text) <= budget_tokens:
        return text
    return _fit_to_budget(header, groups, budget_tokens, count_tokens)


def _assemble(header: Sequence[str], groups: Sequence[_Group]) -> str:
    lines = list(header)
    for group in groups:
        entries = group.visible_entries()
        if group.packed:
            packed = [entry.text.replace(" = ", "=", 1) for entry in entries]
            lines.extend(
                "; ".join(packed[i : i + _POINTS_PER_PACKED_ROW]) for i in range(0, len(packed), _POINTS_PER_PACKED_ROW)
            )
        else:
            lines.extend(entry.text for entry in entries)
        omitted = len(group.entries) - len(entries)
        if omitted > 0:
            lines.append(f"... {omitted} more {group.name} omitted; {OMITTED_NOTE}")
    if not groups:
        lines.append("(empty canvas)")
    return "\n".join(lines)


def _fit_to_budget(
    header: Sequence[str],
    groups: List[_Group],
    budget_tokens: int,
    count_tokens: Callable[[str], int],
) -> str:
    """Pack points, then shrink groups tier by tier (least important first) until the text fits."""

    def fits() -> bool:
        return count_tokens(_assemble(header, groups)) <= budget_tokens

    for group in groups:
        if group.name == "points" and len(group.entries) > _PACK_POINTS_THRESHOLD:
            group.packed = True
    if fits():
        return _assemble(header, groups)

    for tier in _TRUNCATION_TIERS:
        members = [group for group in groups if group.name in tier]
        if not members:
            continue
        # Largest kept fraction that fits (fitting is monotone in the fraction).
        low, high = 0.0, 1.0
        for _ in range(_FRACTION_SEARCH_STEPS):
            middle = (low + high) / 2.0
            _keep_fraction(members, middle)
            if fits():
                low = middle
            else:
                high = middle
        _keep_fraction(members, low)
        if fits():
            break
    return _assemble(header, groups)


def _keep_fraction(groups: Sequence[_Group], fraction: float) -> None:
    for group in groups:
        group.shown = math.ceil(len(group.entries) * fraction)


# --------------------------------------------------------------------------- compact JSON format


def render_min_json(
    state: Mapping[str, Any],
    budget_tokens: Optional[int] = None,
    count_tokens: Callable[[str], int] = estimate_tokens_from_text,
    view_note: Optional[str] = None,
) -> str:
    """Return the state as minified JSON without render-only fields, defaults or float noise.

    Over ``budget_tokens``, every object list is cut to the same kept fraction and
    ``"omitted"`` (counts per bucket) plus ``"note"`` say how to get the rest.
    A ``view_note`` goes into a ``"view_note"`` key, which trimming never removes.
    """
    output = _min_json_output(state)
    if view_note:
        output["view_note"] = view_note
    text = _dump_min_json(output)
    if budget_tokens is None or budget_tokens <= 0 or count_tokens(text) <= budget_tokens:
        return text
    return _fit_min_json_to_budget(output, budget_tokens, count_tokens)


def _dump_min_json(output: Mapping[str, Any]) -> str:
    return json.dumps(round_numbers(output), separators=(",", ":"), ensure_ascii=False)


def _fit_min_json_to_budget(output: JsonDict, budget_tokens: int, count_tokens: Callable[[str], int]) -> str:
    lists = {key: value for key, value in output.items() if isinstance(value, list) and value and key != "view"}

    def build(fraction: float) -> str:
        trimmed = dict(output)
        omitted: Dict[str, int] = {}
        for key, items in lists.items():
            kept = math.ceil(len(items) * fraction)
            trimmed[key] = items[:kept]
            if kept < len(items):
                omitted[key] = len(items) - kept
        if omitted:
            trimmed["omitted"] = omitted
            trimmed["note"] = OMITTED_NOTE
        return _dump_min_json(trimmed)

    low, high = 0.0, 1.0
    for _ in range(_FRACTION_SEARCH_STEPS):
        middle = (low + high) / 2.0
        if count_tokens(build(middle)) <= budget_tokens:
            low = middle
        else:
            high = middle
    return build(low)


def _min_json_output(state: Mapping[str, Any]) -> JsonDict:
    output: JsonDict = {}
    visibility = state.get("Cartesian_System_Visibility")
    if isinstance(visibility, dict):
        output["view"] = [visibility.get(k) for k in ("left_bound", "right_bound", "bottom_bound", "top_bound")]
    if "current_tick_spacing" in state:
        output["grid"] = state["current_tick_spacing"]
    coordinate_system = state.get("coordinate_system")
    if isinstance(coordinate_system, dict) and coordinate_system.get("mode") not in (None, "cartesian"):
        output["coords"] = coordinate_system["mode"]
    if state.get("visible") is False:
        output["axes_hidden"] = True
    if (
        output.get("coords") == "polar"
        and isinstance(coordinate_system, dict)
        and coordinate_system.get("polar_grid_visible") is False
    ):
        output["polar_grid_hidden"] = True
    for bucket, items in state.items():
        if bucket in _VIEW_KEYS or _is_empty(items):
            continue
        if bucket == _COMPUTATIONS_KEY or not isinstance(items, list):
            output[bucket] = items
            continue
        output[bucket] = [_min_json_item(item, bucket) for item in items if isinstance(item, dict)]
    return output


def _min_json_item(item: Mapping[str, Any], bucket: str = "") -> JsonDict:
    args = {k: v for k, v in _args(item).items() if k not in _RENDER_ONLY_FIELDS and not _is_empty(v)}
    default_colors = _DEFAULT_ANGLE_COLORS if bucket == "Angles" else _DEFAULT_COLORS
    if isinstance(args.get("color"), str) and args["color"] in default_colors:
        args.pop("color", None)
    label = args.get("label")
    if isinstance(label, dict):
        if not label.get("text"):
            args.pop("label")
        elif label.get("visible", True):
            args["label"] = label["text"]
    if isinstance(args.get("position"), dict):
        args["position"] = [args["position"].get("x"), args["position"].get("y")]
    if args.get("font_size") == _DEFAULT_LABEL_FONT_SIZE:
        args.pop("font_size")
    if args.get("rotation_degrees") == 0:
        args.pop("rotation_degrees")
    if args.get("visible") is True:
        args.pop("visible")
    if isinstance(args.get("render_mode"), dict) and args["render_mode"].get("kind") == "world":
        args.pop("render_mode")
    if bucket in _DATA_PLOT_BUCKETS:
        _shorten_plot_data(args)
    if bucket in _SEQUENCE_PLOT_BUCKETS:
        _shorten_sequence_summary(args)
    entry: JsonDict = {"name": item.get("name")}
    entry.update(args)
    for key, value in item.items():
        if key not in ("name", "args", "type") and key not in _RENDER_ONLY_FIELDS and not _is_empty(value):
            entry[key] = value
    return entry


def _shorten_plot_data(args: JsonDict) -> None:
    """Replace a data plot's long data lists by their length (the summary stays)."""
    limit = MAX_LISTED_SCATTER_PAIRS if "x_data" in args else MAX_LISTED_DATA_VALUES
    for key in ("data", "x_data", "y_data"):
        values = args.get(key)
        if isinstance(values, list) and len(values) > limit:
            args[key] = f"{len(values)} values, not listed"


def _shorten_sequence_summary(args: JsonDict) -> None:
    """Replace a sequence's or cobweb's long term lists by their length (the rest stays)."""
    summary = args.get("summary")
    if not isinstance(summary, dict):
        return
    shortened = dict(summary)
    for key in ("terms", "n_values", "orbit"):
        values = shortened.get(key)
        if isinstance(values, list) and len(values) > MAX_LISTED_SEQUENCE_VALUES:
            shortened[key] = values[:MAX_LISTED_SEQUENCE_VALUES] + [f"... {len(values)} values in all"]
    args["summary"] = shortened


# --------------------------------------------------------------------------- deltas


def _object_lines(groups: Sequence[_Group]) -> Dict[Tuple[str, str], str]:
    lines: Dict[Tuple[str, str], str] = {}
    for group in groups:
        for entry in group.entries:
            lines[entry.key] = entry.text.replace("\n  ", "; ")
    return lines


def _kind_of(key: Tuple[str, str]) -> str:
    bucket = key[0]
    if bucket == _COMPUTATIONS_KEY:
        return "computation"
    kind = bucket[:-1] if bucket.endswith("s") else bucket
    return re.sub(r"(?<!^)(?=[A-Z])", " ", kind).lower() or "object"


def render_delta(previous: Mapping[str, Any], current: Mapping[str, Any]) -> str:
    """List what changed between two states, one line per object; empty when nothing changed.

    ``+`` added, ``~`` changed (old line, then the new definition), ``-`` removed.
    Objects are compared by their rendered line, so a moved point also reports
    the segments, polygons and angles whose lengths/areas/sizes changed with it.
    """
    previous, current = _single_line_strings(previous), _single_line_strings(current)
    return _delta_text(previous, current, _collect_groups(previous), _collect_groups(current))


def _delta_text(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    previous_groups: Sequence[_Group],
    current_groups: Sequence[_Group],
) -> str:
    before, after = _object_lines(previous_groups), _object_lines(current_groups)
    added = [f"+ {text}" for key, text in after.items() if key not in before]
    changed = [
        f"~ {before[key]}  ->  {text.split(' = ', 1)[-1]}"
        for key, text in after.items()
        if key in before and before[key] != text
    ]
    removed = [f"- {key[1]} ({_kind_of(key)}) removed" for key in before if key not in after]
    view_before, view_after = _view_line(previous), _view_line(current)
    if view_after and view_before != view_after:
        changed.append(f"~ {view_after}")
    return "\n".join(added + changed + removed)


# --------------------------------------------------------------------------- dispatch


def render_state(
    state: Mapping[str, Any],
    fmt: CanvasFormat,
    budget_tokens: Optional[int] = None,
    view_note: Optional[str] = None,
) -> str:
    """Render a state in the requested format (``json`` is the raw state, unchanged).

    ``view_note`` (server/canvas_view_note.py) becomes a line under the view in text and a
    ``"view_note"`` key in min_json (json is the raw state). Never raises: a state the renderers
    cannot handle is sent as compact JSON instead, so one malformed object cannot
    fail the whole request.
    """
    try:
        if fmt == "text":
            return render_text(state, budget_tokens=budget_tokens, view_note=view_note)
        if fmt == "min_json":
            return render_min_json(state, budget_tokens=budget_tokens, view_note=view_note)
        return json.dumps(state)
    except Exception:
        _logger.warning("Could not render the canvas state as %s; sending compact JSON", fmt, exc_info=True)
        return _fallback_json(state)


def _fallback_json(state: Any) -> str:
    try:
        return json.dumps(state, separators=(",", ":"), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(state)


CHANGES_HEADER = "[canvas changes]"
CURRENT_HEADER = "[canvas now]"


def render_update(
    previous: Optional[Mapping[str, Any]],
    current: Mapping[str, Any],
    fmt: CanvasFormat,
    budget_tokens: Optional[int] = None,
    view_note: Optional[str] = None,
) -> str:
    """Describe the canvas after a tool batch; empty string when nothing changed.

    Sends the delta when it is smaller than the full rendering, else the full
    state (e.g. after clear_canvas or when no previous state was shown). The
    delta is the text of ``render_delta`` in every format (for min_json too:
    one changed object per line reads better than a JSON diff); a ``view_note``
    is its last line. Never raises: if the states cannot be compared, the
    current state is sent as JSON.
    """
    try:
        return _render_update(previous, current, fmt, budget_tokens, view_note)
    except Exception:
        _logger.warning("Could not describe the canvas changes; sending the state as JSON", exc_info=True)
        return f"{CURRENT_HEADER}\n{_fallback_json(current)}"


def _render_update(
    previous: Optional[Mapping[str, Any]],
    current: Mapping[str, Any],
    fmt: CanvasFormat,
    budget_tokens: Optional[int],
    view_note: Optional[str] = None,
) -> str:
    if previous is None:
        return f"{CURRENT_HEADER}\n{render_state(current, fmt, budget_tokens, view_note)}"
    # Each state is rendered once; the current groups serve both the delta and the full text.
    previous, current = _single_line_strings(previous), _single_line_strings(current)
    current_groups = _collect_groups(current)
    delta = _delta_text(previous, current, _collect_groups(previous), current_groups)
    if not delta:
        return f"{CHANGES_HEADER}\n{view_note}" if view_note else ""
    if fmt == "text":
        full = _render_text_groups(current, current_groups, budget_tokens, view_note=view_note)
    else:
        full = render_state(current, fmt, budget_tokens, view_note)
    if view_note:
        delta = f"{delta}\n{view_note}"
    if estimate_tokens_from_text(delta) >= estimate_tokens_from_text(full):
        return f"{CURRENT_HEADER}\n{full}"
    return f"{CHANGES_HEADER}\n{delta}"


def parse_canvas_format(raw: Optional[str]) -> Optional[CanvasFormat]:
    """Return the canvas format named by ``raw`` (case-insensitive), or None if unknown."""
    value = (raw or "").strip().lower()
    for fmt in CANVAS_FORMATS:
        if value == fmt:
            return fmt
    return None
