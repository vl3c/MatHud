"""Equations, systems and inequalities to solve."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import FUNCTION_DEFINITION_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_PIECEWISE_RE = re.compile(r"for\s+x\s*[<>]|when\s+x\s*[<>]|x\s*>=|x\s*<=")
# An inequality sign: <, >, <=, >=, ≤, ≥, but not the arrow of "x->2"
_INEQUALITY_SIGN_RE = re.compile(r"[<≤≥]|(?<!-)>")
# Words that ask for the solution set of an inequality, and words that ask for something else,
# which an inequality only qualifies: drawing it, or another operation on x in a range ("the
# area under x^2 for 0 < x < 2", "the derivative of f(x) = x^2 when x > 0")
_INEQUALITY_SOLVE_WORDS = frozenset({"solve", "find", "which", "when"})
_INEQUALITY_OTHER_WORDS = frozenset(
    {"shade", "shaded", "shading", "graph", "plot", "draw", "sketch", "region", "piecewise", "rules"}
    | {"area", "integral", "integrate", "integration", "derivative", "derive", "differentiate"}
    | {"maximum", "minimum", "max", "min", "extrema", "extremum", "limit", "probability", "probabilities"}
    | {"normal", "distribution", "distributions", "distance", "distances"}
    | {"mean", "median", "mode", "average", "deviation", "variance", "statistics", "regression"}
    | {"angle", "angles", "length", "lengths", "segment", "segments", "perimeter", "triangle", "triangles"}
    | {"point", "points", "polygon", "polygons"}
)
# "P(X > 2)": a probability, whose condition is not an inequality to solve
_PROBABILITY_CALL_RE = re.compile(r"(?<![a-z0-9_])p\s*\(")
# "AB > BC": a relation between two named objects (lengths), not an inequality in x
_NAMES_RELATION_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]*\s*(?:<=|>=|<|>|≤|≥)\s*[A-Z][A-Z0-9]*(?![A-Za-z0-9_])")
# "when x < 0 what is |x|": a value asked under a condition on x
_VALUE_QUESTION_WORDS = frozenset({"what", "whats"})
# "f(x) = x for x < 0 ...", "the function is -x when x < 0": a function defined by cases
_DEFINES_FUNCTION_WORDS = frozenset({"function", "define", "defined"})
# "find" next to these is a system, a numeric root or a graph search
_FIND_WITH_OTHER_TOOL_WORDS = frozenset(
    {"system", "simultaneous", "numeric", "numerical", "numerically", "approximate"}
    | {"shortest", "path", "bfs", "dfs"}
)


def restricts_x(query: SearchQuery) -> bool:
    """Whether a query gives a condition on x, as the rules of a piecewise function do ("for x < 0")."""
    return _PIECEWISE_RE.search(query.lower) is not None


def solves_inequality(query: SearchQuery) -> bool:
    """Whether a query asks for the solution set of an inequality, which solve gives:
    "Solve x^2 - 5x + 6 < 0", "for which x is |x - 1| >= 2?".

    Shading or plotting one is left to the drawing tools, an area, integral, derivative,
    extremum, ... over a range to their own tools, and a function defined by cases
    ("f(x) = x for x < 0 and x^2 when x >= 0") to draw_piecewise_function.
    """
    defines_function = bool(FUNCTION_DEFINITION_RE.search(query.lower) or query.words & _DEFINES_FUNCTION_WORDS)
    return (
        bool(_INEQUALITY_SIGN_RE.search(query.lower) or query.words & {"inequality", "inequalities"})
        and bool(query.words & _INEQUALITY_SOLVE_WORDS)
        and not query.words & _INEQUALITY_OTHER_WORDS
        and not _PROBABILITY_CALL_RE.search(query.lower)
        and not _NAMES_RELATION_RE.search(query.raw)
        and not (restricts_x(query) and (defines_function or query.words & _VALUE_QUESTION_WORDS))
    )


def boost_solving(query: SearchQuery, scores: Scores) -> None:
    """solve, for equations and inequalities."""
    if solves_inequality(query):
        scores["solve"] += 6.0
    if query.words & {"solve"}:
        scores["solve"] += 4.0
    if query.words & {"roots"}:
        scores["solve"] += 6.0
    # "find x" without system/numeric context -> solve
    if "find" in query.words and not query.words & _FIND_WITH_OTHER_TOOL_WORDS:
        scores["solve"] += 3.0


def boost_systems_of_equations(query: SearchQuery, scores: Scores) -> None:
    """solve_system_of_equations, for several equations at once."""
    if query.words & {"solve", "find"} and query.words & {"system", "simultaneous", "equations"}:
        scores["solve_system_of_equations"] += 8.0
    elif query.words & {"system", "simultaneous"}:
        scores["solve_system_of_equations"] += 6.0
    # Detect multiple equations: "... and ..." pattern with = signs
    equation_count = query.lower.count("=")
    if equation_count >= 2 and query.words & {"solve", "find"}:
        scores["solve_system_of_equations"] += 6.0
    elif equation_count >= 2 and " and " in query.lower:
        scores["solve_system_of_equations"] += 5.0


def boost_numeric_solving(query: SearchQuery, scores: Scores) -> None:
    """solve_numeric, for approximate roots."""
    if query.words & {"solve", "find"} and query.words & {"numeric", "numerical", "numerically", "approximate", "root"}:
        scores["solve_numeric"] += 6.0
    elif query.words & {"numeric", "numerical", "numerically", "approximate"}:
        scores["solve_numeric"] += 4.0


def boost_word_problems(query: SearchQuery, scores: Scores) -> None:
    """Problems told in words (cost, spent, buy, how many): equations to set up and solve."""
    if query.words & {"cost", "spent", "buy", "price", "total"} and query.words & {"how", "many", "each"}:
        scores["solve_system_of_equations"] += 8.0
        scores["solve"] += 6.0
    elif "how" in query.words and "many" in query.words:
        scores["solve"] += 4.0
        scores["solve_system_of_equations"] += 3.0
