"""Derivatives, integrals, limits, Taylor polynomials and sums."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import NOT_STEP_WORDS
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# d/dx, d/dt (the tokens split it into d and dx)
_D_BY_D_RE = re.compile(r"\bd/d[a-z]\b")
# Taylor polynomials: "Taylor polynomial of e^x at 0", "Maclaurin series of sin(x)", "the
# power series of 1/(1-x)", "a polynomial approximation of cos(x) near 0"; "does the series
# of 1/n^2 converge?" is a convergence test.
_TAYLOR_WORDS = frozenset({"taylor", "maclaurin"})
_TAYLOR_PHRASE_RE = re.compile(
    r"\bpower series\b|\bseries expansion\b|\b(?:expand|write|express)\b.*\b(?:in|into|as) a series\b"
    r"|\bapproximating polynomial\b|\bpolynomial approximation\b|\b(?:quadratic|cubic) approximation\b"
    r"|\bapproximat\w*\b.*\b(?:with|by) a polynomial\b"
    r"|\blineari[sz](?:ation|e)\b|\blinear approximation\b.*\b(?:near|at|around)\b"
)
_CONVERGENCE_WORDS = frozenset({"converge", "converges", "convergent", "convergence", "diverge", "diverges"})
# Closed forms of sums come from simplify(summation(...)): "a closed form for the sum of k^2
# from 1 to n", "the sum of 1/k^2 from 1 to infinity", "does the series of 1/n^2 converge";
# not a sum of numbers ("add up 1 to 100", "the sum of the data") and not a bare "sigma",
# which is also a normal distribution's ("sigma 1, shade from 0 to infinity").
_SUM_WORDS = frozenset({"sum", "sums", "summation", "series"})
_SUM_PHRASE_RE = re.compile(
    r"\bclosed[- ]form\b|\bformula\b|\bto (?:n|infinity)\b|\binfinite\b|\bgeometric\b|\bsigma notation\b"
)
_NOT_SUM_WORDS = frozenset(
    {"data", "dataset", "values", "list", "mean", "average", "statistics", "taylor", "maclaurin"}
)


def boost_derivatives_and_integrals(query: SearchQuery, scores: Scores) -> None:
    """derive and the two integration tools."""
    if query.words & {"derivative", "differentiate", "diff"} or _D_BY_D_RE.search(query.lower) is not None:
        scores["derive"] += 6.0
    if query.words & {"integral", "integrate", "integration"}:
        scores["integrate"] += 6.0
        scores["numeric_integrate"] += 2.0


def boost_taylor_polynomials(query: SearchQuery, scores: Scores) -> None:
    """Taylor and Maclaurin polynomials; a series to test for convergence is not one."""
    if query.words & _TAYLOR_WORDS or (
        _TAYLOR_PHRASE_RE.search(query.lower) is not None and not query.words & _CONVERGENCE_WORDS
    ):
        scores["taylor_polynomial"] += 10.0
        scores["expand"] -= 20.0  # "Taylor expand ln(1+x) at 0", "expand e^x in a power series"


def boost_closed_form_sums(query: SearchQuery, scores: Scores) -> None:
    """The closed form of a sum, which simplify gives."""
    sum_named = bool(query.words & _SUM_WORDS) or "∑" in query.lower or "sigma notation" in query.lower
    if (
        sum_named
        and (_SUM_PHRASE_RE.search(query.lower) is not None or query.words & _CONVERGENCE_WORDS or "∞" in query.lower)
        and not query.words & (_NOT_SUM_WORDS | NOT_STEP_WORDS)  # "a series of circles"
    ):
        scores["simplify"] += 8.0


def boost_limits(query: SearchQuery, scores: Scores) -> None:
    """limit."""
    if query.words & {"limit", "lim"}:
        scores["limit"] += 6.0
