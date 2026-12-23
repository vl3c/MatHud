"""Plots of functions: explicit, piecewise and parametric."""

from __future__ import annotations

import re

from server.tool_search.intents.graph_theory import GRAPH_ANALYSIS_WORDS, describes_graph_structure
from server.tool_search.intents.vocabulary import (
    FUNCTION_DEFINITION_RE,
    FUNCTION_EQUATION_RE,
    FUNCTION_NAME_WORDS,
    PARAMETRIC_RE,
)
from server.tool_search.intents.equations import restricts_x, solves_inequality
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_PARAMETRIC_Y_RE = re.compile(r"\by\s*\(\s*t\s*\)|\by\s*=[^,;]*\bt\b")
# Shapes, charts and other drawables a query can "graph" with an equation or coordinates
# ("graph the circle x^2 + y^2 = 4", "graph the point A = (2, 3)"): not a function plot.
# "line" is left out: "graph the line y = 2x + 1" is a function.
_NOT_A_FUNCTION_WORDS = frozenset(
    {"point", "points", "vector", "vectors", "segment", "segments", "ray", "triangle", "triangles"}
    | {"polygon", "polygons", "rectangle", "square", "quadrilateral", "pentagon", "hexagon"}
    | {"circle", "circles", "ellipse", "ellipses", "arc", "arcs", "angle", "angles", "label", "labels"}
    | {"bar", "bars", "chart", "histogram", "distribution", "scatter", "data", "regression"}
    | {"scatterplot", "box", "boxplot", "whisker", "whiskers", "bins"}
    | {"parametric", "polar", "edge", "edges", "node", "nodes"}
    | {"sequence", "sequences", "cobweb", "cobwebs", "orbit", "orbits", "recursion", "recurrence", "recursive"}
)


def _may_be_function_plot(query: SearchQuery) -> bool:
    """False when the query names a shape, point or chart, unless it defines y or f(x)."""
    named = query.words & _NOT_A_FUNCTION_WORDS
    if not named:
        return True
    return named <= {"point", "points"} and FUNCTION_DEFINITION_RE.search(query.lower) is not None


def _gives_piecewise_rules(query: SearchQuery) -> bool:
    """Whether a query gives rules for ranges of x: "for x<..." or "when x>...". "for which x is
    x >= 2 and x^2 < 9" is an inequality to solve, not a piecewise rule."""
    return restricts_x(query) and not solves_inequality(query)


def boost_parametric_curves(query: SearchQuery, scores: Scores) -> None:
    """draw_parametric_function."""
    if query.words & {"parametric", "parametrically"}:
        scores["draw_parametric_function"] += 6.0
    # Detect parametric-like patterns: x=f(t), y=g(t)  or  x(t)=..., y(t)=...
    if (
        "x=" in query.lower
        and "y=" in query.lower
        and any(fn in query.lower for fn in ("cos(t)", "sin(t)", "t*", "(t)"))
    ):
        scores["draw_parametric_function"] += 8.0
    elif PARAMETRIC_RE.search(query.lower) and _PARAMETRIC_Y_RE.search(query.lower):
        # The same with spaces: "x(t) = 3*cos(t), y(t) = 2*sin(t)", "x = t^2, y = t"
        scores["draw_parametric_function"] += 8.0


def boost_piecewise_functions(query: SearchQuery, scores: Scores) -> None:
    """draw_piecewise_function."""
    if query.words & {"piecewise", "rules"}:
        scores["draw_piecewise_function"] += 6.0
    if _gives_piecewise_rules(query):
        scores["draw_piecewise_function"] += 6.0


def boost_function_graphs(query: SearchQuery, scores: Scores) -> None:
    """draw_function, for "graph" and "plot" that do not mean vertices and edges or a chart."""
    # "graph f(x)", "graph y = x^2", "graph sin(x)", "graph x squared" mean draw_function, not
    # graph theory. Notation is read from the raw query (the tokenizer drops "(", "=" and
    # one-letter words); piecewise definitions are left to draw_piecewise_function, and
    # shapes or charts given by an equation or coordinates to their own tools.
    if (
        "graph" in query.words
        and not (_gives_piecewise_rules(query) or query.words & {"piecewise", "rules"})
        and _may_be_function_plot(query)
        and (query.words & FUNCTION_NAME_WORDS or FUNCTION_EQUATION_RE.search(query.lower))
    ):
        scores["draw_function"] += 6.0
    # "graph f(x)=..." pattern: "graph" + words suggesting a function equation
    if "graph" in query.words and not (describes_graph_structure(query) or query.words & GRAPH_ANALYSIS_WORDS):
        # Boost function plotting when "graph" appears without graph-theory context
        scores["draw_function"] += 4.0
        scores["draw_piecewise_function"] += 2.0
        # Penalize graph-theory tools to avoid confusion
        scores["generate_graph"] -= 3.0
        scores["analyze_graph"] -= 3.0
        scores["delete_graph"] -= 3.0
    if query.words & {"curve", "plot"} and not (query.words & {"bar", "bars", "distribution"}):
        scores["draw_function"] += 3.0
