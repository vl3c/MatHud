"""Implicit curves F(x, y) = 0 and shaded inequality regions."""

from __future__ import annotations

import re
from typing import Optional

from server.tool_search.intents.polar_curves import POLAR_EDIT_WORDS, POLAR_UPDATE_VERBS
from server.tool_search.intents.relations_in_x_and_y import (
    GRAPH_VERBS,
    IMPLICIT_EXCLUDED_WORDS,
    IMPLICIT_MEASURE_WORDS,
    explicit_function,
    implicit_intent,
    implicit_measuring,
)
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores


# Words that bound a new area to shade
_NEW_AREA_BOUNDS = frozenset({"between", "under", "inside", "enclosed", "bounded", "outside", "within"})


def boost_implicit_tools(query: SearchQuery, scores: Scores) -> None:
    """Implicit curves and inequality regions: drawing them, and editing them by name.

    A relation in x and y (implicit_intent) puts draw_implicit_curve or shade_inequality
    first; "delete the implicit curve c1" and "make implicit curve c1 blue" go to its delete
    and update tools; deleting or recolouring a shaded region or area goes to the colored
    area tools, which edit shaded inequality regions too.
    """
    if "implicit" in query.words and query.words & {"differentiation", "differentiate", "derivative", "dy"}:
        # Implicit differentiation: derivatives of F(x, y), not a curve to draw
        scores["derive"] += 8.0
        for name in ("draw_implicit_curve", "update_implicit_curve", "delete_implicit_curve"):
            scores.pop(name, None)
        return
    edit_tool = _implicit_curve_edit_tool(query)
    if edit_tool is not None:
        scores[edit_tool] += 12.0
        return
    if _asks_for_implicit_curve(query):
        scores["draw_implicit_curve"] += 8.0
    intent = implicit_intent(query.lower)
    if intent is not None:
        _boost_relation(intent, query, scores)
        return
    if explicit_function(query.lower):
        _keep_function_tool_first(scores)
    area_tool = _colored_area_edit_tool(query)
    if area_tool is not None:
        # An existing area, so above the create tools that "region" and "shaded" boost
        scores[area_tool] = max(scores[area_tool], _leading_score(scores)) + 2.0


def _deletes(query: SearchQuery) -> bool:
    return bool(query.words & {"delete", "remove", "erase"})


def _edits(query: SearchQuery) -> bool:
    return bool(query.words & (POLAR_UPDATE_VERBS | POLAR_EDIT_WORDS | {"opacity", "transparency"}))


def _leading_score(scores: Scores) -> float:
    return max(scores.values(), default=0.0)


def _names_implicit_curve(query: SearchQuery) -> bool:
    return "implicit" in query.words and bool(query.words & {"curve", "curves", "plot", "graph"})


def _implicit_curve_edit_tool(query: SearchQuery) -> Optional[str]:
    """The tool that deletes or updates an implicit curve called one, if a query asks for that."""
    if not _names_implicit_curve(query):
        return None
    if _deletes(query):
        return "delete_implicit_curve"
    return "update_implicit_curve" if _edits(query) and not query.words & GRAPH_VERBS else None


def _asks_for_implicit_curve(query: SearchQuery) -> bool:
    """Whether a query asks to draw an "implicit curve", by that name."""
    return (
        _names_implicit_curve(query)
        and bool(query.words & GRAPH_VERBS)
        and not query.words & (IMPLICIT_EXCLUDED_WORDS | IMPLICIT_MEASURE_WORDS)
    )


def _keep_function_tool_first(scores: Scores) -> None:
    """ "draw y = a*sin(b*x)": the implicit tool's words must not put it above the function tool."""
    drawn_score = scores.get("draw_implicit_curve", 0.0)
    if drawn_score > 0 and drawn_score >= _leading_score(scores):
        scores["draw_function"] = max(scores["draw_function"], drawn_score + 0.5)


def _boost_relation(intent: str, query: SearchQuery, scores: Scores) -> None:
    """The tools for an equation ("curve") or an inequality ("region") in x and y."""
    if _deletes(query):
        scores["delete_implicit_curve" if intent == "curve" else "delete_colored_area"] += 12.0
        return
    drawn = "shade_inequality" if intent == "region" else "draw_implicit_curve"
    leading = _leading_score(scores)
    if intent == "curve" and "implicit" not in query.words and query.words & {"circle", "ellipse"}:
        # "graph the circle x^2 + y^2 = 4": the circle tool stays first, the implicit curve second
        shape_tool = "create_circle" if "circle" in query.words else "create_ellipse"
        scores[shape_tool] = max(scores[shape_tool], leading) + 1.0
        scores[drawn] = max(scores[drawn], leading)
        return
    if implicit_measuring(query.lower):
        _boost_measured_relation(drawn, leading, scores)
        return
    scores[drawn] = max(scores[drawn], leading) + 6.0
    if intent == "curve" and explicit_function(query.lower):
        # "draw y = x^2 and x^2 + y^2 = 4": the function tool too
        scores["draw_function"] = max(scores["draw_function"], scores[drawn] - 0.01)


def _boost_measured_relation(drawn: str, leading: float, scores: Scores) -> None:
    """ "plot x^2 + y^2 = 4 and find its perimeter": a measuring tool that leads stays first; the
    drawing tools that cannot draw the relation go below the one that can."""
    scores[drawn] = max(scores[drawn], leading - 0.01)
    for name in ("draw_function", "draw_piecewise_function", "create_colored_area", "create_region_colored_area"):
        if name in scores and scores[name] >= scores[drawn]:
            scores[name] = scores[drawn] - 0.005


def _colored_area_edit_tool(query: SearchQuery) -> Optional[str]:
    """The tool that deletes or updates a shaded region already drawn, if a query asks for that:
    "delete the shaded region R1", "make the region R1 red"."""
    if not _names_shaded_area(query) or _asks_for_new_area(query) or _deletes_another_object(query):
        return None
    if _deletes(query):
        return "delete_colored_area"
    # "change the opacity of the shaded region", "make the region R1 red"; not "color
    # the region enclosed by AB, BC" (a new area)
    names_object = re.search(r"\b[a-z]\w*\d+\b", query.lower) is not None
    if query.words & (POLAR_UPDATE_VERBS | {"set", "opacity", "transparency"}) or (_edits(query) and names_object):
        return "update_colored_area"
    return None


def _names_shaded_area(query: SearchQuery) -> bool:
    """Whether a query names a region, "the colored area" or "area A1"; not "its area is 10"."""
    if query.words & {"region", "shaded", "shading", "feasible"}:
        return True
    pattern = r"\b(?:colou?red|shaded|filled)\s+areas?\b|\bareas?\s+[a-z]\w*\d"
    return "area" in query.words and re.search(pattern, query.lower) is not None


def _asks_for_new_area(query: SearchQuery) -> bool:
    """ "fill the region inside circle c1", "the region enclosed by AB, BC"; not "shade region R2
    blue" or "fill region R1 with yellow", which name an existing area."""
    if query.words & _NEW_AREA_BOUNDS:
        return True
    names_area = re.search(r"\b(?:region|area)\s+[a-z]\w*\d", query.lower) is not None
    return not names_area and bool(query.words & {"create", "draw", "plot", "graph", "sketch", "fill", "shade"})


def _deletes_another_object(query: SearchQuery) -> bool:
    """ "delete point P in the shaded region": the point goes, not the region."""
    pattern = (
        r"\b(?:delete|remove|erase)\s+(?:the\s+)?(?:point|segment|vector|triangle|circle|ellipse|polygon"
        r"|rectangle|function|graph|label|angle|line|curve)s?\b"
    )
    return re.search(pattern, query.lower) is not None
