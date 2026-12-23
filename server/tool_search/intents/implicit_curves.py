"""Implicit curves F(x, y) = 0 and shaded inequality regions."""

from __future__ import annotations

import re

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
    first; "make implicit curve c1 blue" goes to its update tool; recolouring a shaded region
    or area goes to update_colored_area, which edits shaded inequality regions too. A query
    that deletes one of them is left to delete_object (boost_deletion).
    """
    if "implicit" in query.words and query.words & {"differentiation", "differentiate", "derivative", "dy"}:
        # Implicit differentiation: derivatives of F(x, y), not a curve to draw
        scores["derive"] += 8.0
        for name in ("draw_implicit_curve", "update_implicit_curve"):
            scores.pop(name, None)
        return
    if _deletes(query) and (_names_implicit_curve(query) or implicit_intent(query.lower) is not None):
        return
    if _updates_implicit_curve(query):
        scores["update_implicit_curve"] += 12.0
        return
    if _asks_for_implicit_curve(query):
        scores["draw_implicit_curve"] += 8.0
    intent = implicit_intent(query.lower)
    if intent is not None:
        _boost_relation(intent, query, scores)
        return
    if explicit_function(query.lower):
        _keep_function_tool_first(scores)
    if _updates_colored_area(query):
        # An existing area, so above the create tools that "region" and "shaded" boost
        scores["update_colored_area"] = max(scores["update_colored_area"], _leading_score(scores)) + 2.0


def _deletes(query: SearchQuery) -> bool:
    return bool(query.words & {"delete", "remove", "erase"})


def _edits(query: SearchQuery) -> bool:
    return bool(query.words & (POLAR_UPDATE_VERBS | POLAR_EDIT_WORDS | {"opacity", "transparency"}))


def _leading_score(scores: Scores) -> float:
    return max(scores.values(), default=0.0)


def _names_implicit_curve(query: SearchQuery) -> bool:
    return "implicit" in query.words and bool(query.words & {"curve", "curves", "plot", "graph"})


def _updates_implicit_curve(query: SearchQuery) -> bool:
    """Whether a query asks to change an implicit curve called one."""
    return _names_implicit_curve(query) and _edits(query) and not query.words & GRAPH_VERBS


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


def _updates_colored_area(query: SearchQuery) -> bool:
    """Whether a query asks to change a shaded region already drawn: "make the region R1 red"."""
    if not _names_shaded_area(query) or _asks_for_new_area(query) or _deletes(query):
        return False
    # "change the opacity of the shaded region", "make the region R1 red"; not "color
    # the region enclosed by AB, BC" (a new area)
    names_object = re.search(r"\b[a-z]\w*\d+\b", query.lower) is not None
    return bool(query.words & (POLAR_UPDATE_VERBS | {"set", "opacity", "transparency"})) or (
        _edits(query) and names_object
    )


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
