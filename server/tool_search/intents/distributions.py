"""Probability distributions, and the normal line that shares a name with one."""

from __future__ import annotations

import re

from server.tool_search.intents.vocabulary import FUNCTION_DEFINITION_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# Distribution words for compute_distribution and plot_distribution (boost_distribution_tools).
DISTRIBUTION_NAME_WORDS = frozenset(
    {"binomial", "poisson", "chi", "chisquared", "student", "students", "gaussian"}
    | {"normalcdf", "normalpdf", "invnorm", "binompdf", "binomcdf", "poissonpdf", "poissoncdf"}
    | {"tcdf", "tpdf", "invt", "chicdf", "chi2cdf", "fcdf", "geometpdf", "geometcdf", "invbinom"}
)
AMBIGUOUS_DISTRIBUTION_WORDS = frozenset({"normal", "exponential", "uniform", "geometric"})
_DISTRIBUTION_CONTEXT_WORDS = frozenset(
    {"distribution", "distributions", "distributed", "random", "variable", "probability", "probabilities"}
    | {"pdf", "cdf", "pmf", "density", "quantile", "quantiles", "freedom", "trials", "success", "successes"}
)
_PROBABILITY_WORDS = frozenset(
    {"probability", "probabilities", "pdf", "cdf", "pmf", "quantile", "quantiles", "critical", "invnorm"}
    | {"normalcdf", "normalpdf", "binompdf", "binomcdf", "poissonpdf", "poissoncdf", "tcdf", "tpdf", "invt"}
    | {"chicdf", "chi2cdf", "fcdf", "geometpdf", "geometcdf", "invbinom", "likely", "chance", "odds"}
)
PICTURE_WORDS = frozenset(
    {"plot", "draw", "graph", "sketch", "shade", "shaded", "shading", "show", "display", "visualize"}
    | {"visualise", "picture", "curve", "bars", "histogram", "create", "make", "put", "canvas"}
)
# "the normal to f at x = 2", "the normal of the parabola": a normal line, not a normal distribution.
_NORMAL_LINE_RE = re.compile(
    r"\bnormals?\s+(?:to\b|at\b|(?:of|for)\s+(?:[a-z]\b|the\s+(?:graph|curve|parabola|circle|ellipse|function)))"
)


def asks_for_normal_line(query: SearchQuery) -> bool:
    """Whether "normal" means a line: "the normal to f at x=2", "tangent and normal", "normal to
    y=x^2", unless distribution words say otherwise."""
    return "normal" in query.words and bool(
        query.words & {"line", "perpendicular"}
        or (
            not query.words & _DISTRIBUTION_CONTEXT_WORDS
            and (
                FUNCTION_DEFINITION_RE.search(query.lower)
                or _NORMAL_LINE_RE.search(query.lower)
                or "tangent" in query.words
            )
        )
    )


def boost_distribution_pictures(query: SearchQuery, scores: Scores) -> None:
    """plot_distribution, for the everyday names of the normal distribution."""
    if query.words & {"distribution", "gaussian", "bell"}:
        scores["plot_distribution"] += 6.0
    if query.words & {"normal", "normally"} and not asks_for_normal_line(query):
        scores["plot_distribution"] += 4.0


def boost_distribution_tools(query: SearchQuery, scores: Scores, compute: bool) -> None:
    """compute_distribution for probabilities and quantiles, plot_distribution for pictures.

    A distribution is named outright (binomial, poisson, chi, student, calculator names
    such as normalcdf), or by an everyday word (normal, exponential, uniform, geometric)
    next to a distribution word; exponential growth, geometric sequences and uniform
    scaling stay with their own tools. ``compute=False`` keeps only the picture boost.
    """
    named = bool(query.words & DISTRIBUTION_NAME_WORDS) or bool(
        query.words & AMBIGUOUS_DISTRIBUTION_WORDS and query.words & _DISTRIBUTION_CONTEXT_WORDS
    )
    if "normal" in query.words and not asks_for_normal_line(query):
        named = True
    asks_probability = bool(query.words & _PROBABILITY_WORDS)
    # "critical value of the t distribution": the one-letter name is lost, its context is not.
    named = named or (asks_probability and bool(query.words & _DISTRIBUTION_CONTEXT_WORDS - _PROBABILITY_WORDS))
    if not (named or asks_probability):
        return
    if query.words & PICTURE_WORDS:
        if named:
            scores["plot_distribution"] += 6.0
        return
    if not compute:
        return
    # Calculator names (invNorm, binomcdf) outrank evaluate_expression's call-syntax boost.
    scores["compute_distribution"] += (10.0 if query.words & DISTRIBUTION_NAME_WORDS else 8.0) if named else 3.0
