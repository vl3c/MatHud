"""Plots, fits and summaries of data."""

from __future__ import annotations

import re

from server.tool_search.intents.graph_theory import names_graph_theory
from server.tool_search.intents.inference import inference_intent
from server.tool_search.intents.vocabulary import FUNCTION_DEFINITION_RE, FUNCTION_EQUATION_RE, FUNCTION_NAME_WORDS
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

# Data-plot words: histograms, box plots and scatter plots; fit words send a scatter request
# to fit_regression.
_HISTOGRAM_WORDS = frozenset({"histogram", "histograms", "bin", "bins", "binned", "binning"})
_BOX_PLOT_WORDS = frozenset({"boxplot", "boxplots", "whisker", "whiskers"})
_SCATTER_WORDS = frozenset({"scatter", "scatterplot", "scatterplots"})
_FIT_WORDS = frozenset({"fit", "fitting", "fitted", "regression", "trend", "best"})
# A custom fit asked for without "fit" or "regression": "a*x^2 + b best fits the data", "fits the
# points", "use least squares to find a and b in y = a*e^(b*x)" (but not the least-squares
# solution of a linear system Ax = b, which is linear algebra).
_FIT_PHRASE_RE = re.compile(
    r"\bbest[- ]fits?\b|\bfits?\s+best\b|\bleast[- ]squares?\b"
    r"|\bfits?\s+(?:the\s+|these\s+|my\s+|our\s+|this\s+)?(?:data|points|measurements|observations|readings)\b"
)
_LEAST_SQUARES_ALGEBRA_RE = re.compile(
    r"\b[a-z]\s*\*?\s*x\s*=\s*b\b|\bsystem\b|\boverdetermined\b|\bnormal equations\b|\bmatri(?:x|ces)\b|\[\["
)
# "the data follows y = a*exp(b*x); find a and b", "model the data with y = a*sin(b*x)"
_DATA_WORDS = frozenset({"data", "measurements", "observations", "dataset", "readings"})
_DATA_MODEL_WORDS = frozenset({"model", "follows", "constants", "find", "estimate", "determine"})
# Words that ask for descriptive statistics ("the standard deviation of the data and a histogram").
_DESCRIPTIVE_STATISTICS_WORDS = frozenset(
    {"descriptive", "stats", "statistics", "mean", "median", "average", "stdev", "std", "sd", "deviation"}
    | {"quartile", "quartiles", "iqr", "interquartile"}
)


def _asks_for_histogram(query: SearchQuery) -> bool:
    """Whether a query asks for a histogram of data, not a bar chart of grouped values
    ("a histogram-like bar plot from these grouped values" is a bar chart)."""
    if not query.words & _HISTOGRAM_WORDS:
        return False
    return not (query.words & {"bar", "bars"} and query.words & {"grouped", "like", "categories", "category"})


def _asks_for_box_plot(query: SearchQuery) -> bool:
    """Whether a query asks for a box plot: "boxplot", whiskers, or "box" with plot or chart
    and no function words (a bare "box" is a rectangle)."""
    if query.words & _BOX_PLOT_WORDS:
        return True
    if "box" not in query.words or not query.words & {"plot", "plots", "chart", "diagram"}:
        return False
    # "plot the function inside the box": a function plot, not a box plot
    return not query.words & {"function", "functions", "curve", "graph", "equation"}


def _asks_for_custom_fit(query: SearchQuery) -> bool:
    """A fit of a model to data asked for without "fit" or "regression" (see _FIT_PHRASE_RE)."""
    if _FIT_PHRASE_RE.search(query.lower) and not _LEAST_SQUARES_ALGEBRA_RE.search(query.lower):
        return True
    return bool(
        query.words & _DATA_WORDS and query.words & _DATA_MODEL_WORDS and FUNCTION_DEFINITION_RE.search(query.lower)
    )


def boost_data_plots(query: SearchQuery, scores: Scores) -> None:
    """Bar charts, histograms, box plots and scatter plots."""
    if query.words & {"bar", "bars"}:
        scores["plot_bars"] += 6.0
    if _asks_for_histogram(query):
        # "a bar chart of the bin counts": the bar chart that was named wins
        scores["plot_histogram"] += 3.0 if query.words & {"bar", "bars"} else 8.0
    if _asks_for_box_plot(query):
        scores["plot_box"] += 10.0
    # A scatter plot asked for its fit or trend line is a regression ("best-fit line for this scatter data")
    if query.words & _SCATTER_WORDS and not query.words & _FIT_WORDS:
        scores["plot_scatter"] += 8.0
    # "plot y = 2x + 1 on the scatter plot": the function is drawn over the data
    if query.words & _SCATTER_WORDS and (FUNCTION_EQUATION_RE.search(query.lower) or query.words & FUNCTION_NAME_WORDS):
        scores["draw_function"] += 4.0


def boost_regression(query: SearchQuery, scores: Scores) -> None:
    """fit_regression."""
    if query.words & {"regression", "fit", "fitting", "trend"} or _asks_for_custom_fit(query):
        scores["fit_regression"] += 6.0


def boost_descriptive_statistics(query: SearchQuery, scores: Scores) -> None:
    """compute_descriptive_statistics, for summaries and correlations."""
    tests_data = bool(inference_intent(query) - {"compute_distribution"})
    # A test or interval of a mean is not a summary of the data.
    if query.words & _DESCRIPTIVE_STATISTICS_WORDS and not tests_data:
        scores["compute_descriptive_statistics"] += 7.0
    if {"five", "summary"} <= query.words and not _asks_for_box_plot(query):
        # "the five-number summary of 4, 8, 15": statistics, not an expression to evaluate
        scores["compute_descriptive_statistics"] += 8.0
    # A fit that is asked for its correlation belongs to fit_regression, whose linear fit reports r;
    # a covariance matrix is linear algebra, and correlating vertices, edges or paths is a graph
    # analysis. A lone "graph" or "tree" is a plot or data ("graph the correlation of x and y",
    # "correlation between tree age and height").
    if query.words & {"correlation", "correlate", "correlated", "covariance", "pearson"} and not (
        query.words & {"fit", "fitting", "regression", "matrix", "matrices"} or names_graph_theory(query)
    ):
        scores["compute_descriptive_statistics"] += 6.0
