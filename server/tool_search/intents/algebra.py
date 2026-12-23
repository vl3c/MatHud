"""Algebra: matrices, simplifying, expanding and factoring."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# Partial fractions: "partial fractions of 2/(x^2-1)", "decompose 1/(x(x+1)) into fractions".
_PARTIAL_FRACTION_WORDS = frozenset({"partial", "decompose", "decomposition", "decomposing"})
# "write 2/(x^2-1) as a sum of simpler fractions"
_SIMPLER_FRACTIONS_RE = re.compile(r"\bsum of (?:simpler |partial )?fractions\b")


def boost_linear_algebra(query: SearchQuery, scores: Scores) -> None:
    """Matrices, determinants and eigenvalues."""
    if query.words & {"determinant", "eigenvalue", "matrix", "matrices"}:
        scores["evaluate_linear_algebra_expression"] += 6.0
    if "multiply" in query.words and query.words & {"matrix", "matrices"}:
        scores["evaluate_linear_algebra_expression"] += 6.0


def boost_simplify(query: SearchQuery, scores: Scores) -> None:
    """simplify, asked for by name."""
    if query.words & {"simplify", "reduce"}:
        scores["simplify"] += 6.0


def boost_expand_and_factor(query: SearchQuery, scores: Scores) -> None:
    """expand and factor, asked for by name."""
    if query.words & {"expand", "multiply"} and not (query.words & {"matrix", "matrices"}):
        scores["expand"] += 6.0
    if query.words & {"factor", "factorize", "factorise", "factored"}:
        scores["factor"] += 6.0


def boost_partial_fractions(query: SearchQuery, scores: Scores) -> None:
    """Partial fractions, which come from expand(expr, x), as on calculators; "fractions" alone
    still means an exact answer from simplify."""
    if (
        query.words & {"fraction", "fractions"} and query.words & _PARTIAL_FRACTION_WORDS
    ) or _SIMPLER_FRACTIONS_RE.search(query.lower) is not None:
        scores["expand"] += 10.0
        scores["simplify"] -= 6.0
