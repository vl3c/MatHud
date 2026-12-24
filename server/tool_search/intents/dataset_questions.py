"""Questions about a table of data that name no tool: a plot, figures for groups, a test, a row."""

from __future__ import annotations

import re

from server.tool_search.intents.datasets import names_other_table
from server.tool_search.intents.vocabulary import FUNCTION_EQUATION_RE
from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_TABLE = r"\b(?:tables?|data\s*sets?|csv|spreadsheet|survey|columns?|rows?)\b"
_DATA_RE = re.compile(rf"{_TABLE}|\bdata\b")
_TABLE_RE = re.compile(_TABLE)
_DRAW_RE = re.compile(r"\b(?:plot|graph|draw|chart|visuali[sz]e)\b")
_NAMED_PLOT_RE = re.compile(
    r"\b(?:histograms?|box|boxplots?|bars?|scatter\w*|distribution|curve|line|function|fit|regression|trend|normal"
    r"|distributed|deviation|flow|vert(?:ex|ices)|edges?|tree|polygon|circle|triangle|segments?|sequence|terms)\b|\bcolumn\s+chart"
)
_GROUPS_RE = re.compile(r"\b(?:per|for\s+each|of\s+each|each|by|every)\s+[a-z]+")
_HOW_OFTEN_RE = re.compile(
    r"\bhow\s+(?:many|often)\b[^.;]*\b(?:of\s+)?each\b|\bcounts?\s+(?:of\s+)?(?:the\s+)?(?:values|each|how\s+many)\b"
)
_HOW_MANY_RE = re.compile(
    r"\bhow\s+many\b[^.;]*\b(?:in|of)\s+(?:the|my)\s+(?:tables?|data\s*sets?|csv|survey|spreadsheet)\b"
)
_FIGURE_RE = re.compile(r"\b(?:average|mean|median|total|sum|averages|means|totals|describe|summari[sz]e|summary)\b")
_GROUP_THE_RE = re.compile(r"^group\b[^.;]*\bby\b")
_DIFFERENCE_RE = re.compile(
    r"\b(?:is|are|was|were|did|do|does|test|check)\b[^.;]*\bsignificant(?:ly)?\b(?!\s+(?:figures?|digits?))"
    r"|\b(?:test|check)\s+(?:whether|if|that)\b[^.;]*\b(?:groups?|class(?:es)?|scores?|samples?|men|women|patients)\b"
    r"[^.;]*\bdiffer(?:s|ent)?\b"
)
_ASSOCIATION_RE = re.compile(
    r"\bindependent\b(?!\s+(?:variables?|events?))|\bassociat(?:ed|ion)\b|\bdepends?\s+on\b|\brelat(?:ed|ion|ionship)\s+(?:to|between)\b"
)
# Asked of two quantities rather than two groupings: a correlation or a fit answers it as well
_RELATIONSHIP_RE = re.compile(r"\bdepends?\s+on\b|\brelat(?:ed|ion|ionship)\s+(?:to|between)\b")
_SLOPE_RE = re.compile(r"\bslope\b|\bcoefficients?\b")
_FORMULA_RE = re.compile(r"\b[a-z]+\(\s*x\s*\)|\bx\s*\^")
_FAIR_RE = re.compile(r"\bfair\b[^.;]*\b(?:die|dice|coin)\b|\b(?:die|dice|coin|rolls)\b[^.;]*\bfair\b")
_ODDS_RE = re.compile(r"\bprobabilit\w+|\bchance|\bodds\b|\bexpected\b|\bsimulat\w+|\bdistribution\b")
_EXTREME_ROW_RE = re.compile(
    r"^top\s+\d+\s+rows\b|^(?:who|which|what|find|show|list|give|top|sort)\b[^.;]*\b(?:highest|lowest|largest|smallest|most|least|best|worst"
    r"|oldest|youngest|tallest|top|sort(?:ed)?)\b"
)
_SHOW_DATA_RE = re.compile(
    r"^(?:list|show|display|print|see|view)\s+(?:me\s+)?(?:all\s+)?(?:the\s+|my\s+)?(?:data|table)$"
)
_FOR_EACH_RE = re.compile(r"^(?:comput\w+|calculat\w+|add|work\s+out|find)\b[^.;]*\b(?:for|of)\s+(?:each|every)\b")


def boost_questions_about_data(query: SearchQuery, scores: Scores) -> None:
    """The statistics, plot and dataset tools, where the words of a table or of its groups say so."""
    lower = query.lower
    if _FAIR_RE.search(lower) and not _ODDS_RE.search(lower):
        scores["chi_squared_test"] += 12.0
    if _DIFFERENCE_RE.search(lower) and not FUNCTION_EQUATION_RE.search(lower):
        scores["hypothesis_test"] += 14.0
        if _SLOPE_RE.search(lower):
            scores["fit_regression"] += 14.0
    if not _DATA_RE.search(lower) or names_other_table(query):
        return
    is_table = _TABLE_RE.search(lower) is not None
    if _DRAW_RE.search(lower):
        _boost_plots(lower, scores)
        return
    if (
        is_table
        and _ASSOCIATION_RE.search(lower)
        and not query.words & {"linearly", "vectors", "matrix", "correlation"}
    ):
        scores["chi_squared_test"] += 12.0
        if _RELATIONSHIP_RE.search(lower):
            scores["fit_regression"] += 12.0
            scores["compute_descriptive_statistics"] += 12.0
    if _HOW_OFTEN_RE.search(lower):
        scores["compute_descriptive_statistics"] += 12.0
    elif _FIGURE_RE.search(lower) and (is_table or _GROUPS_RE.search(lower)):
        scores["compute_descriptive_statistics"] += 8.0
    elif is_table and _FOR_EACH_RE.search(lower):
        scores["compute_column"] += 10.0
    if _HOW_MANY_RE.search(lower):
        scores["compute_descriptive_statistics"] += 10.0
        scores["read_dataset"] += 12.0
    if is_table and _EXTREME_ROW_RE.search(lower) or _SHOW_DATA_RE.search(lower):
        scores["read_dataset"] += 10.0


def _boost_plots(lower: str, scores: Scores) -> None:
    """The plot of a table's columns when none is named: dots, or bars for how often values come."""
    if _HOW_OFTEN_RE.search(lower) or "how often" in lower:
        scores["plot_bars"] += 14.0
    elif not any(named.search(lower) for named in (_NAMED_PLOT_RE, FUNCTION_EQUATION_RE, _FORMULA_RE)):
        scores["plot_scatter"] += 12.0
        scores["plot_histogram"] += 6.0
        scores["plot_bars"] += 6.0
