"""Deleting objects from the canvas: delete_object, whatever the object."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_DELETE_WORDS = frozenset({"delete", "remove", "erase", "destroy", "rid"})
# "clear the circle", "wipe segment AB": they delete when an object is named
_CLEARING_WORDS = frozenset({"clear", "wipe"})
# "clear the graph" mostly means the canvas, so the clearing words leave clear_canvas ahead of these
_WHOLE_PICTURE_WORDS = frozenset({"graph", "graphs", "plot", "plots", "drawing", "diagram", "chart", "picture"})
_OBJECT_WORDS = _WHOLE_PICTURE_WORDS | frozenset(
    {"object", "objects", "shape", "shapes", "figure", "figures"}
    | {"point", "points", "midpoint", "segment", "segments", "line", "lines", "vector", "vectors"}
    | {"bisector", "altitude", "tangent", "tangents", "edge", "edges", "vertex", "vertices"}
    | {"polygon", "polygons", "triangle", "triangles", "rectangle", "rectangles", "square", "squares"}
    | {"quadrilateral", "pentagon", "hexagon", "angle", "angles", "label", "labels"}
    | {"circle", "circles", "arc", "arcs", "ellipse", "ellipses", "incircle", "circumcircle"}
    | {"function", "functions", "curve", "curves", "parabola", "hyperbola", "cardioid", "rose", "spiral"}
    | {"area", "areas", "region", "regions", "shading", "tree", "histogram", "sequence", "cobweb"}
    | {"parameter", "parameters", "slider", "sliders"}
)
# The object right after the verb, a few words of description apart: "remove the old red circle",
# "get rid of circle A(5)"; not "remove the outliers and draw a circle"
_NAMED_OBJECT_RE = re.compile(
    r"\b(?:delet(?:e|es|ing)|remov(?:e|es|ing)|eras(?:e|es|ing)|destroy(?:s|ing)?|clear(?:s|ing)?|wip(?:e|es|ing)"
    r"|drop(?:s|ping)?|rid\s+of)\s+(?:(?!and\b|then\b|from\b|of\b|in\b|on\b|to\b|for\b)[\w'-]+\s+){0,4}?"
    rf"(?:{'|'.join(sorted(_OBJECT_WORDS))})\b"
)
# "clear the canvas", "remove everything": clear_canvas
_WHOLE_CANVAS_RE = re.compile(
    r"\b(?:delete|remove|erase|clear|wipe|destroy|rid\s+of)\s+(?:(?:the|my|this|whole|entire|out|off|of)\s+)*"
    r"(?:canvas|board|screen|everything"
    r"|all(?:\s+(?:the\s+)?(?:objects|drawings|shapes|figures|things))?\s*(?:$|[.!?]|from\b|on\b|off\b))"
)
_EXCEPT_RE = re.compile(r"\b(?:except|but|besides|other\s+than|apart\s+from)\b")
# "delete the workspace", "undo deleting the circle": another tool's job
_OTHER_TOOL_WORDS = frozenset({"workspace", "workspaces", "undo", "redo"})
# Tools that make, change or show objects: a request to delete an object shares its words with
# them. A tool that leads for another reason (factor, set_grid_visible) stays first, unless the
# query names an object right after the verb.
_OBJECT_TOOL_PREFIXES = ("create_", "draw_", "update_", "construct_", "plot_", "generate_", "shade_", "fit_")
_OBJECT_TOOLS = frozenset({"set_parameter", "animate_parameter", "analyze_graph", "get_current_canvas_state"})
_MARGIN = 2.0


def boost_deletion(query: SearchQuery, scores: Scores) -> None:
    """delete_object, just above the tools whose words a request to delete an object shares."""
    clears = bool(query.words & _CLEARING_WORDS)
    if query.words & _OTHER_TOOL_WORDS or not (query.words & _DELETE_WORDS or clears):
        return
    if _WHOLE_CANVAS_RE.search(query.lower) and not _EXCEPT_RE.search(query.lower):
        scores["clear_canvas"] = max(scores["clear_canvas"], scores["delete_object"]) + _MARGIN
        return
    named = query.words & _OBJECT_WORDS
    if not query.words & _DELETE_WORDS and not named:
        return
    whole_picture = clears and named <= _WHOLE_PICTURE_WORDS
    leads_all = not whole_picture and _NAMED_OBJECT_RE.search(query.lower) is not None
    rivals = [score for name, score in scores.items() if leads_all or _handles_objects(name)]
    scores["delete_object"] = max(scores["delete_object"], max(rivals, default=0.0)) + _MARGIN


def _handles_objects(tool_name: str) -> bool:
    return tool_name.startswith(_OBJECT_TOOL_PREFIXES) or tool_name in _OBJECT_TOOLS
