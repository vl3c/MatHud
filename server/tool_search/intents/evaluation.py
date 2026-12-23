"""Values of expressions and functions, exact or decimal."""

from __future__ import annotations

import re

from server.tool_search.destructive_tools import DESTRUCTIVE_TOOL_PREFIXES
from server.tool_search.intents.curve_length import asks_for_curve_length
from server.tool_search.intents.sequences import PREVIOUS_TERM_RE, SEQUENCE_WORDS
from server.tool_search.intents.vocabulary import wants_exact_answer
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# A one-letter function, a defined one rather than sqrt(12), applied to a constant:
# numbers, operators, parentheses, pi, e and sqrt, e.g. "f(3)", "f(1/3)", "f(pi/4)",
# "f(sqrt(2))", but not "f(x)". Only read in exact queries: elsewhere "a(1/2)x" or
# "part b(1/2)" is rarely a function value. The bounded repeats keep a long query linear.
_NAMED_FUNCTION_AT_POINT_RE = re.compile(
    r"\b[a-z]\((?=[^)]{0,40}(?:\d|\bpi\b|\be\b))(?:[\d.+\-*/^\s()]|\bpi\b|\be\b|\bsqrt\b){1,40}\)"
)
# A function applied to a single number, e.g. "f(3)" or "g(-2.5)".
_FUNCTION_AT_POINT_RE = re.compile(r"\b[a-z]\w*\(\s*-?\d+(?:\.\d+)?\s*\)")
# Measurements a tool takes (calculate_area): an "exact" one still goes to that tool first.
# No tool measures a distance or a segment's length, and create_angle draws an angle in
# decimal degrees, so an exact distance, length or angle goes to simplify. A curve's length
# has arc_length.
_MEASUREMENT_WORDS = frozenset({"area"})


def _names_exact_function_value(query: SearchQuery) -> bool:
    """Whether a query wants a function's exact value at a point: "f(3) as a fraction"."""
    return wants_exact_answer(query) and _NAMED_FUNCTION_AT_POINT_RE.search(query.lower) is not None


def _keeps_its_own_tool_first(query: SearchQuery) -> bool:
    """Whether an exact answer is wanted of something with a tool of its own: a function's value at a
    point, a curve's length or an area ("the exact area of the triangle"). simplify comes behind it."""
    return wants_exact_answer(query) and (
        _names_exact_function_value(query) or asks_for_curve_length(query) or bool(query.words & _MEASUREMENT_WORDS)
    )


def boost_exact_answers(query: SearchQuery, scores: Scores) -> None:
    """simplify, which gives an exact fraction or radical (evaluate_expression gives decimals)."""
    if wants_exact_answer(query):
        scores["simplify"] += 3.0 if _keeps_its_own_tool_first(query) else 6.0


def boost_remainders(query: SearchQuery, scores: Scores) -> None:
    """evaluate_expression knows mod."""
    if query.words & {"mod", "modulo", "remainder"}:
        scores["evaluate_expression"] += 6.0


def boost_evaluation(query: SearchQuery, scores: Scores) -> None:
    """evaluate_expression, for computing in general and for values of a function at points: "f(3)",
    "value of f at 2", "table of values"; not an exact value ("the exact value of sqrt(12)")."""
    if query.words & {"compute", "calculate", "evaluate"} and not (
        query.words & {"area", "statistics", "descriptive", "stats", "mean", "median"}
    ):
        scores["evaluate_expression"] += 3.0
    if wants_exact_answer(query) and not _keeps_its_own_tool_first(query):
        return
    at_point = _names_exact_function_value(query) or _FUNCTION_AT_POINT_RE.search(query.lower) is not None
    # "u(1) = 1" in "the recurrence u(n) = n*u(n-1), u(1) = 1" is a first term, not a value to find
    if at_point and not (query.words & SEQUENCE_WORDS or PREVIOUS_TERM_RE.search(query.lower)):
        scores["evaluate_expression"] += 12.0
    elif query.words & {"value", "values", "table", "plug", "substitute"}:
        scores["evaluate_expression"] += 8.0


def raise_simplify_beside_leader(query: SearchQuery, scores: Scores) -> None:
    """simplify one point under the leading tool, when that tool gives the value and simplify makes it exact.

    Its +3 alone falls under RELATIVE_SCORE_CUTOFF of a function value's score and behind the
    other area tools. Runs last, since it reads every other tool's score.
    """
    if _keeps_its_own_tool_first(query):
        leading = max(score for name, score in scores.items() if not name.startswith(DESTRUCTIVE_TOOL_PREFIXES))
        scores["simplify"] = max(scores["simplify"], leading - 1.0)
