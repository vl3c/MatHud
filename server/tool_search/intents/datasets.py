"""Datasets: named tables of data."""

from __future__ import annotations

import re

from server.tool_search.query import SearchQuery
from server.tool_search.scores import Scores

_TOOLS = ("create_dataset", "read_dataset", "update_dataset", "compute_column")
_DATASET_WORDS = frozenset({"dataset", "datasets", "csv", "spreadsheet"})
_TABLE_RE = re.compile(r"\b(?:tables?|tabular|data\s*sets?|csv|spreadsheet|worksheet)\b")
_PLACE_RE = re.compile(
    r"\b(?:rows?|columns?|cells?|entry|entries)\b|\bfor\s+(?:each|every)\s+(?:person|student|patient|item|country)\b"
)
_OUTLIERS_RE = re.compile(r"\b(?:delet|remov|drop|exclud)\w*\s+(?:\w+\s+){0,2}outliers?\b")
_DATA_RE = re.compile(rf"\bdata\b|{_OUTLIERS_RE.pattern}")
# "column 3 of the matrix", "a truth table", "a table of values of f", "6 people in a row", "round the table"
_OTHER_TABLE_RE = re.compile(
    r"\bmatri(?:x|ces)\b|\brref\b|\becheloned?\b|\b(?:row|column)\s+(?:space|reduc\w+|rank|vectors?|operations?)\b"
    r"|\b(?:truth|multiplication|times|sign|contingency|distribution|frequency|two-way|periodic|anova|t|z)[- ]tables?\b"
    r"|\bdeterminant\b|\btables?\s+of\s+(?:values|signs)\b|\blinear\s+system\b|\bpascal\b"
    r"|\bin\s+(?:a|each|every)\s+row\b|\brow\s+of\b|\bsequences?\b|\bseries\b|\b(?:round|rectangular|circular|square|pool)\s+table\b|\baround\s+a\b"
    r"|\bcolumn\s+(?:chart|graph|plot|diagram)s?\b|\bvolume\b|\bcylind\w*|\brow\s+\d+\s+by\b|\bto\s+row\s+\d+\b"
)
_STORE_RE = re.compile(
    r"\b(?:store|save|keep|put|enter|create|make|record|type|turn|import|add|name|call)\b[^.;]*?"
    r"\b(?:as|in|into|to|a|the|this|these|my|new)\s+(?:\w+\s+){0,3}(?:data\s*sets?|tables?|data|csv|spreadsheet)\b"
)
_READ_RE = re.compile(
    r"\b(?:show|list|read|display|look|which|what|how\s+many|count|see|print|find|filter|get|give|first|last)\b"
)
_CONDITION_RE = re.compile(r"\bdata\b[^.;]*\bwhere\b")
_EDIT_RE = re.compile(
    r"\b(?:change|correct|fix|edit|update|modify|rename|replace|delete|remove|drop|add|append|insert|set|wrong|typo)\b"
)
_COMPUTE_RE = re.compile(
    r"\b(?:comput\w+|calculat\w+|deriv\w+|new|add|create|make|convert\w*|multipl\w+|divid\w+|subtract\w*|transform\w*|round|normali[sz]e\w*|standardi[sz]e\w*|z-?scores?)\b"
    r"[^.;]*\b(?:columns?|for\s+(?:each|every)\s+(?:row|person|student|patient|item|country|entry))\b"
)
# "the average of the weight column" is a figure, "add a column with the average" a column
_FIGURE_OF_COLUMN_RE = re.compile(
    r"\b(?:mean|average|median|variance|sum|total|min(?:imum)?|max(?:imum)?|largest|smallest|range|stdev|std|deviation"
    r"|statistics|stats|summary|summari[sz]e|quartiles?|percentile)\b[^.;]*\bcolumns?\b"
)
_MAKES_COLUMN_RE = re.compile(r"\b(?:add|new|create|make)\b[^.;]*\bcolumns?\b|\bas\s+a\s+(?:new\s+)?column\b")
_PICTURE_RE = re.compile(r"\b(?:plots?|histograms?|charts?|boxplots?|scatter\w*|graph|fit|regression|trend)\b")


_KEEP_TABLE_RE = re.compile(
    r"\b(?:store|save|keep|create)\s+(?:\w+\s+){0,2}(?:tabular|tables?|data\s*sets?)\b|\btable\b.*\b(?:keep|save|store)\b"
)


def boost_dataset_tools(query: SearchQuery, scores: Scores) -> None:
    """create_dataset, read_dataset, update_dataset and compute_column, where a table of data is meant.

    Elsewhere they are left out: their descriptions hold words of every other domain.
    """
    lower = query.lower
    names_table = _TABLE_RE.search(lower) is not None
    names_place = _PLACE_RE.search(lower) is not None
    if names_other_table(query) or not (names_table or names_place or _DATA_RE.search(lower)):
        for name in _TOOLS:
            scores[name] = 0.0
        return
    if not names_place:
        scores["compute_column"] *= 0.5
    if _PICTURE_RE.search(lower) and not _EDIT_RE.search(lower):
        for name in _TOOLS:
            scores[name] *= 0.5
    if _OUTLIERS_RE.search(lower):
        scores["update_dataset"] += 9.0
    if _CONDITION_RE.search(lower):
        scores["read_dataset"] += 6.0
    if names_place:
        _boost_for_rows_and_columns(lower, scores)
    if names_table:
        if (_STORE_RE.search(lower) or _KEEP_TABLE_RE.search(lower)) and not _PICTURE_RE.search(lower):
            scores["create_dataset"] += 7.0
        if _EDIT_RE.search(lower):
            scores["update_dataset"] += 7.0
        if _READ_RE.search(lower):
            scores["read_dataset"] += 4.0


def names_other_table(query: SearchQuery) -> bool:
    """Whether the table, row or column is one of a matrix, a truth table and the like."""
    return _OTHER_TABLE_RE.search(query.lower) is not None and not query.words & _DATASET_WORDS


def _boost_for_rows_and_columns(lower: str, scores: Scores) -> None:
    if _FIGURE_OF_COLUMN_RE.search(lower) and not _MAKES_COLUMN_RE.search(lower):
        scores["compute_descriptive_statistics"] += 9.0
        scores["compute_column"] = 0.0
    elif _COMPUTE_RE.search(lower) and not _PICTURE_RE.search(lower):
        scores["compute_column"] += 8.0
    if _EDIT_RE.search(lower):
        scores["update_dataset"] += 10.0
    if _READ_RE.search(lower) and not _PICTURE_RE.search(lower):
        scores["read_dataset"] += 7.0
