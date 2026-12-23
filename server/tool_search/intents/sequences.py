"""Sequences u(n), and the cobweb diagrams of iterations."""

from __future__ import annotations

import re

from server.tool_search.destructive_tools import DESTRUCTIVE_QUERY_WORDS

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores, penalize

# Sequence and iteration words (boost_sequence_tools): terms of a sequence go to plot_sequence,
# an iteration's orbit to plot_cobweb.
SEQUENCE_WORDS = frozenset(
    {"sequence", "sequences", "recursive", "recursion", "recurrence", "recursively", "fibonacci", "recursions"}
)
_COBWEB_WORDS = frozenset({"cobweb", "cobwebs", "orbit", "orbits", "staircase"})
# "the orbit of a satellite", "an elliptical orbit": a curve, not an iteration's orbit
_PHYSICAL_ORBIT_WORDS = frozenset(
    {"satellite", "satellites", "planet", "planets", "moon", "elliptical", "circular", "parametric", "radius"}
)
_ITERATION_WORDS = frozenset({"iterate", "iterates", "iteration", "iterations", "iterating", "iterated"})
# "5 iterations of Newton's method": a root finder's iterations, not an orbit to draw
_ROOT_METHOD_WORDS = frozenset({"newton", "newtons", "raphson", "bisection", "secant"})
# "find the root of x^3 - 2x - 5 by iteration" names f, not an iteration g and a start: solve_numeric
_ROOT_WORDS = frozenset({"root", "roots", "zero", "zeros", "solution", "solutions"})
# "starting from zero"
_ZERO_START_RE = re.compile(r"\b(?:from|at)\s+zero\b")
# g(x) = ..., x = cos(x), x -> cos(x): the map to iterate is given; also
# "iterate cos(x) from 1 and find the solution" (the verb names the map first; "by iteration" does not),
# and x = 1 + 1/x (an x on both sides)
_ITERATION_MAP_RE = re.compile(
    r"\bg\s*\(\s*x\s*\)|\bx\s*=\s*[a-z]+\s*\(|\bx\s*->"
    r"|(?<![a-z])x\s*=[^=,;?]*?(?<![a-z])x(?![a-z])"
    r"|\b(?:iterat(?:e|es|ing)|iteration\s+(?:of|on))\s+(?:the\s+(?:map|function)\s+)?"
    r"(?!over\b|through\b|to\b|until\b|it\b|this\b|the\b|a\b|an\b)"
)
# x(t+1) = ...: a discrete-time iteration in t, not a parametric curve
_DISCRETE_TIME_RE = re.compile(r"\(\s*t\s*[-+]\s*1\s*\)")
# "for 20 steps": iterations of a recursion, not the steps of a derivation
_COUNTED_STEPS_RE = re.compile(r"\b\d+\s+steps\b")
# A sum or series of terms is a computation, not a plot of the terms (nor an orbit)
_SEQUENCE_SUM_WORDS = frozenset({"sum", "sums", "summation", "series", "sigma"})
# A limit or convergence test of a sequence is a computation; an iteration's convergence is a cobweb
_SEQUENCE_LIMIT_WORDS = frozenset(
    {"limit", "limits", "converge", "convergent", "converges", "diverge", "divergent", "diverges"}
    | {"test", "nth", "formula"}
)
_STABILITY_WORDS = frozenset({"stable", "unstable", "stability", "attracting", "repelling", "attract", "repel"})
# Geometric objects and transformations ("a sequence of circles", "rotate orbit by 45 degrees",
# where orbit names an ellipse)
_SEQUENCE_OBJECT_WORDS = frozenset(
    {"point", "points", "circle", "circles", "segment", "segments", "triangle", "triangles", "ellipse"}
    | {"polygon", "polygons", "square", "squares", "rectangle", "rectangles", "vector", "vectors", "angle"}
    | {"angles", "label", "labels", "arc", "arcs", "line", "lines", "ellipses", "named"}
    | {"rotate", "reflect", "translate", "rotations", "transformations", "transformation", "degrees"}
)
# Sequences of actions, steps, transformations or graph traversals are not number sequences
_NOT_NUMBER_SEQUENCE_WORDS = _SEQUENCE_OBJECT_WORDS | frozenset(
    {"undo", "redo", "actions", "action", "steps"}
    | {"traversal", "topological", "vertices", "vertex", "nodes", "edges", "bfs", "dfs", "path", "dag"}
)
_SEQUENCE_REQUEST_EXCLUDED_WORDS = frozenset(
    {"delete", "remove", "erase", "clear", "zoom", "save", "load", "workspace", "workspaces"}
)
# "the first 10 terms of 2^n": terms to list and plot
_FIRST_TERMS_RE = re.compile(r"\bfirst\s+\d+\s+terms\b")
# "the 10th term of the arithmetic sequence": a value to compute
_ORDINAL_TERM_RE = re.compile(r"\b\d+(?:st|nd|rd|th)\s+term")
# "iterate over the vertices": a graph traversal, not an iteration of a function
_NOT_ITERATION_WORDS = (
    (_SEQUENCE_OBJECT_WORDS - {"point", "points"})
    | _PHYSICAL_ORBIT_WORDS
    | {"vertices", "vertex", "nodes", "edges", "graph", "tree", "dag", "bfs", "dfs", "traversal", "list", "workspaces"}
)
# u(n), a(n), u(n-1), x(n+1), a_n, u_{n-1}: a term of a sequence
_SEQUENCE_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*(?:[-+]\s*\d\s*)?\)|\b[a-z]_\{?n\b")
# u(n-1), a(n-2): a previous term of a recursion
PREVIOUS_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*-\s*[12]\s*\)")
# x(n+1) = ..., x_{n+1}: a first-order iteration, drawn as a cobweb
_NEXT_TERM_RE = re.compile(r"(?<![a-z])[a-mo-z]\s*\(\s*n\s*\+\s*1\s*\)|\b[a-z]_[({]?n\s*\+\s*1")
_PLOT_NOUN_WORDS = frozenset({"diagram", "diagrams", "plot", "plots", "chart", "picture"})
# "plot the convergent sequence 1/n": a plot request, whatever else it asks about the sequence
_SEQUENCE_PLOT_VERBS = frozenset({"plot", "plots", "plotting", "graph", "draw", "sketch", "visualize", "visualise"})
_SEQUENCE_TOOLS = ("plot_sequence", "plot_cobweb")


def boost_sequence_tools(query: SearchQuery, scores: Scores) -> None:
    """plot_cobweb for an iteration's orbit, plot_sequence for the terms of a sequence.

    Sums, series, limits and convergence tests of sequences stay with evaluate_expression,
    simplify and limit (both tools are lowered, which also cancels the name match of
    "sequence"); sequences of actions, transformations, graph traversals or objects are not
    number sequences; deleting, zooming to or saving a plot is left to those tools.
    """
    if query.words & _SEQUENCE_REQUEST_EXCLUDED_WORDS:
        _boost_deleting_sequence_plot(query, scores)
        return
    web = _names_cobweb(query)
    if _asks_for_sum(query) and not web:
        penalize(scores, _SEQUENCE_TOOLS, 8.0)
    elif (web or _asks_for_iteration(query)) and not _is_no_iteration(query):
        # A named web or cobweb outranks the curve words it is drawn with ("a web plot for the logistic map")
        scores["plot_cobweb"] += 12.0 if web else 10.0
    else:
        _boost_terms(query, scores)


def _boost_deleting_sequence_plot(query: SearchQuery, scores: Scores) -> None:
    """ "remove the cobweb diagram", "delete the sequence": delete_plot, not a new plot."""
    if not query.words & DESTRUCTIVE_QUERY_WORDS:
        return
    penalize(scores, _SEQUENCE_TOOLS, 6.0)
    named = query.words & (SEQUENCE_WORDS | _COBWEB_WORDS)
    if named and not query.words & (_NOT_NUMBER_SEQUENCE_WORDS - {"named"}):
        scores["delete_plot"] += 8.0


def _names_cobweb(query: SearchQuery) -> bool:
    """Whether a query names a cobweb diagram: "cobweb", "staircase", "web plot"."""
    cobweb_words = query.words & _COBWEB_WORDS
    if cobweb_words == {"staircase"} and query.words & {"function", "floor", "ceil", "ceiling", "step"}:
        cobweb_words = frozenset()  # the staircase (floor) function
    return bool(cobweb_words) or ("web" in query.words and bool(query.words & _PLOT_NOUN_WORDS))


def _asks_for_sum(query: SearchQuery) -> bool:
    """Whether a query asks for a sum of terms, not for a plot of partial sums or a time series."""
    return bool(query.words & _SEQUENCE_SUM_WORDS) and not (
        "partial sum" in query.lower or "time series" in query.lower
    )


def _asks_for_iteration(query: SearchQuery) -> bool:
    """Whether a query iterates a map: x(n+1) = ..., "iterate cos(x)", or a fixed point's stability."""
    if _NEXT_TERM_RE.search(query.lower):
        return True
    fixed_point = "fixed point" in query.lower.replace("-", " ")
    if fixed_point and query.words & _STABILITY_WORDS:
        return True
    if not (query.words & _ITERATION_WORDS or "logistic map" in query.lower):
        return False
    return fixed_point or not _finds_root(query)


def _finds_root(query: SearchQuery) -> bool:
    """Whether an iteration is a root finder's: "Newton's method", "the root by iteration"."""
    roots = query.words & _ROOT_WORDS
    if roots == {"zero"} and _ZERO_START_RE.search(query.lower):
        roots = frozenset()  # "iterate x^2 - 1 starting from zero": a start, not a root
    names_map = _ITERATION_MAP_RE.search(query.lower) is not None
    return bool(query.words & _ROOT_METHOD_WORDS) or (bool(roots) and not names_map)


def _is_no_iteration(query: SearchQuery) -> bool:
    """Whether the words of an iteration mean something else, such as a satellite's orbit."""
    # "the orbit x(t) = 2cos(t), y(t) = sin(t)" is a curve; x(t+1) = 3.2 x(t)(1 - x(t)) is not
    parametric = "(t)" in query.lower.replace(" ", "") and not _DISCRETE_TIME_RE.search(query.lower)
    return parametric or bool(query.words & _NOT_ITERATION_WORDS)


def _boost_terms(query: SearchQuery, scores: Scores) -> None:
    """plot_sequence for the terms of a sequence, unless one term or the limit is asked for."""
    terms_named = bool(
        query.words & SEQUENCE_WORDS
        or _SEQUENCE_TERM_RE.search(query.lower)
        or _FIRST_TERMS_RE.search(query.lower)
        or "partial sum" in query.lower
    )
    plotted = bool(query.words & _SEQUENCE_PLOT_VERBS) and terms_named
    if (query.words & _SEQUENCE_LIMIT_WORDS or _ORDINAL_TERM_RE.search(query.lower)) and not plotted:
        penalize(scores, _SEQUENCE_TOOLS, 8.0)
        return
    not_numbers = query.words & _NOT_NUMBER_SEQUENCE_WORDS
    if not_numbers == {"steps"} and _COUNTED_STEPS_RE.search(query.lower):
        not_numbers = frozenset()
    if not_numbers:
        penalize(scores, ("plot_sequence",), 3.0)
    elif PREVIOUS_TERM_RE.search(query.lower):
        # u(n-1) only appears in a recursion; it outranks the "u(n) =" read as a function
        scores["plot_sequence"] += 14.0
    elif terms_named:
        scores["plot_sequence"] += 10.0
