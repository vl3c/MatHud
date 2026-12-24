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
# "clear the graph", not "clear graph G" or "clear the box plot"
_WHOLE_PICTURE_RE = re.compile(
    r"\b(?:clear|wip)\w*\s+(?:(?:the|my|this|whole|entire|out|off|up)\s+)*"
    r"(?:graphs?|plots?|drawing|diagram|chart|picture)\b(?!\s+[b-z]\d*\b(?!\s*=))"
)
_OBJECT_WORDS = _WHOLE_PICTURE_WORDS | frozenset(
    {"object", "objects", "shape", "shapes", "figure", "figures"}
    | {"point", "points", "midpoint", "segment", "segments", "line", "lines", "vector", "vectors"}
    | {"bisector", "altitude", "tangent", "tangents", "edge", "edges", "vertex", "vertices"}
    | {"polygon", "polygons", "triangle", "triangles", "rectangle", "rectangles", "square", "squares"}
    | {"quadrilateral", "pentagon", "hexagon", "angle", "angles", "label", "labels"}
    | {"circle", "circles", "arc", "arcs", "ellipse", "ellipses", "incircle", "circumcircle"}
    | {"function", "functions", "curve", "curves", "parabola", "hyperbola", "cardioid", "rose", "spiral"}
    | {"area", "areas", "region", "regions", "shading", "tree", "histogram", "sequence", "cobweb"}
    | {"parameter", "parameters", "slider", "sliders", "dataset", "datasets", "table", "tables"}
)
# The object right after the verb, a few words of description apart: "remove the old red circle",
# "get rid of circle A(5)"; not "remove the outliers and draw a circle"
_NAMED_OBJECT_RE = re.compile(
    r"\b(?:delet(?:e|es|ing)|remov(?:e|es|ing)|eras(?:e|es|ing)|destroy(?:s|ing)?|clear(?:s|ing)?|wip(?:e|es|ing)"
    r"|drop(?:s|ping)?|rid\s+of|take\s+away)\s+(?:(?!grid\b|and\b|then\b|from\b|of\b|in\b|on\b|to\b|for\b)[\w'-]+\s+){0,4}?"
    rf"(?:{'|'.join(sorted(_OBJECT_WORDS))})\b"
)
# "clear the canvas", "remove everything": clear_canvas
_WHOLE_CANVAS_RE = re.compile(
    r"\b(?:delete|remove|erase|clear|wipe|destroy|rid\s+of)\s+(?:(?:the|my|this|whole|entire|out|off|of)\s+)*"
    r"(?:canvas|board|screen"
    # not "everything inside the circle", "everything built on A"
    r"|everything\s*(?:$|[.,;!?]|(?:and|then|please|so|now|clean|(?:from|on|off)\s+(?:the|my|this)\s+"
    r"(?:canvas|board|screen|page|drawing|graph))\b)"
    r"|all(?:\s+(?:the\s+)?(?:objects|drawings|shapes|figures|things))?\s*(?:$|[.!?]|from\b|on\b|off\b))"
)
# "a clear graph", "make it clear", "is it clear that ...", "a ball clears the fence"
_CLEAR_IS_NO_VERB_RE = re.compile(
    r"\b(?:an?|the\s+most|more|very|not|is|it's|isn't|become)\s+(?:it\s+)?clear\b|\bmake\b[^.,;]*\bclear\b"
    r"|\bclear\s+(?:that|why|how|what|to|steps?|explanations?|instructions?|solutions?|proofs?)\b"
    r"|\bdoes\b[^.,;]*\bclear\b|\bclears\b"
)
# "the square with the circle removed", "a ball dropped from a tower" describe a figure; "I want the circle removed" asks
_DESCRIBED_AS_REMOVED_RE = re.compile(r"\b(?:removed|erased|deleted|dropped|destroyed)\b")
# "if we remove the edge BC", "the area after removing the circle"
_SUPPOSED_REMOVED_RE = re.compile(
    r"\bif\s+(?:we|i|you|one)\s+(?:remove|delete|erase|drop)\b|\bafter\s+(?:remov|delet|eras)ing\b"
)
_ASKS_TO_DELETE_RE = re.compile(
    r"\b(?:delet(?:e|es|ing)|remov(?:e|es|ing)|eras(?:e|es|ing)|destroy(?:s|ing)?|rid|drop(?:ping)?|want|need|like"
    r"|please|should|get)\b"
)
# "remove the outliers" from the data
_OUTLIERS_RE = re.compile(r"\b(?:remov|delet|eras|drop)\w*\s+(?:(?:the|any|all)\s+)*outliers?\b")
# "delete row 5", "drop the notes column": part of a table, not an object
_PART_OF_TABLE_RE = re.compile(
    r"\b(?:remov|delet|eras|drop)\w*\s+(?:[\w-]+\s+){0,3}?(?:rows?|columns?|cells?|entry|entries)\b(?!\s+(?:of|charts?|graphs?|plots?|diagrams?|vectors?)\b)"
)
_EXCEPT_RE = re.compile(r"\b(?:except|but|besides|other\s+than|apart\s+from)\b")
# "delete the workspace", "undo deleting the circle": another tool's job
_OTHER_TOOL_WORDS = frozenset({"workspace", "workspaces", "undo", "redo"})
# "remove the triangle from the workspace": here the workspace is the canvas
_ON_THE_WORKSPACE_RE = re.compile(
    r"\b(?:from|in|on|off)\s+(?:the|my|this)\s+(?:current\s+)?workspace\s*(?:$|[.,;!?]|and\b|then\b)"
)
# Tools that make, change or show objects: a request to delete an object shares its words with
# them. A tool that leads for another reason (factor, set_grid_visible) stays first, unless the
# query names an object right after the verb.
_OBJECT_TOOL_PREFIXES = ("create_", "draw_", "update_", "construct_", "plot_", "generate_", "shade_", "fit_")
_OBJECT_TOOLS = frozenset({"set_parameter", "animate_parameter", "analyze_graph", "get_current_canvas_state"})
_MARGIN = 2.0
# Enough for hybrid search to answer without asking a model (CONFIDENCE_THRESHOLD): "get rid of f"
_SURE = 7.0


def boost_deletion(query: SearchQuery, scores: Scores) -> None:
    """delete_object, just above the tools whose words a request to delete an object shares."""
    lower = query.lower
    clears = bool(query.words & _CLEARING_WORDS) and _CLEAR_IS_NO_VERB_RE.search(lower) is None
    if not clears and not _asks_to_delete(query):
        return
    lead = max(scores.values(), default=0.0)
    if _WHOLE_CANVAS_RE.search(lower) and not _EXCEPT_RE.search(lower):
        _lift_above(scores, "clear_canvas", scores["delete_object"])
        _keep_beside(scores, "clear_canvas", lead)
        return
    names_object = _NAMED_OBJECT_RE.search(lower) is not None
    if query.words & _OTHER_TOOL_WORDS and not _ON_THE_WORKSPACE_RE.search(lower):
        if names_object:
            _keep_beside(scores, "delete_object", lead)
        return
    named = query.words & _OBJECT_WORDS
    if not named and not _asks_to_delete(query):
        return
    whole_picture = clears and _WHOLE_PICTURE_RE.search(lower) is not None
    leads_all = not whole_picture and names_object
    rivals = [score for name, score in scores.items() if leads_all or _handles_objects(name)]
    _lift_above(scores, "delete_object", max(rivals, default=0.0))
    if whole_picture:
        _lift_above(scores, "clear_canvas", scores["delete_object"])
    elif scores["delete_object"] >= max(scores.values()):
        scores["delete_object"] = max(scores["delete_object"], _SURE)


def _asks_to_delete(query: SearchQuery) -> bool:
    if not query.words & _DELETE_WORDS or _PART_OF_TABLE_RE.search(query.lower):
        return False
    if _OUTLIERS_RE.search(query.lower) or _SUPPOSED_REMOVED_RE.search(query.lower):
        return False
    return not _DESCRIBED_AS_REMOVED_RE.search(query.lower) or bool(_ASKS_TO_DELETE_RE.search(query.lower))


def _keep_beside(scores: Scores, tool_name: str, lead: float) -> None:
    """Keep a tool just behind the leader: the other half of a request for two things."""
    scores[tool_name] = max(scores[tool_name], lead - 1.0)


def _lift_above(scores: Scores, tool_name: str, rival_score: float) -> None:
    """Put a tool just ahead of a rival. One already ahead keeps its score: the search drops tools
    far below the best score, so a higher one would hide the tools of the rest of the request
    ("clear the canvas and draw f(x) = x^2")."""
    scores[tool_name] = max(scores[tool_name], rival_score + _MARGIN)


def _handles_objects(tool_name: str) -> bool:
    return tool_name.startswith(_OBJECT_TOOL_PREFIXES) or tool_name in _OBJECT_TOOLS
