"""Statistics, fit and plot tools that take a column of a dataset where they take a list.

``reading_datasets(canvas, tool_name, tool)`` wraps a tool: an argument such as
"heights.weight where sex = F" (utils/data/column_reference.py) becomes the numbers it names
before the tool runs, and the answer says which columns were read and how many rows were left
out for a missing value. A call that gives lists only runs as it did before.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from utils.data.column_reference import (
    SYNTAX,
    Reference,
    check_same_rows,
    complete_rows,
    counts_of,
    is_numeric,
    labels_of,
    numbers_of,
    read_reference,
)
from utils.data.column_values import LABELS, ColumnValues, read_columns
from utils.data.name_match import column_index, listed, match_name, match_value, unquoted
from utils.data.table import Table

if TYPE_CHECKING:
    from view.canvas import Canvas

Tables = Mapping[str, Table]
Arguments = Dict[str, Any]

MAX_BARS = 100
# Models found by a search over all rows: the rows it takes, and the custom model that is quicker
_SLOW_FITS = {"logistic": (400, "L/(1 + exp(-k*(x - x0)))"), "sinusoidal": (200, "a*sin(b*x + c) + d")}
MAX_GROUPS = 40
MAX_CATEGORIES = 60
MAX_LISTED_MODES = 10


def reading_datasets(canvas: "Canvas", tool_name: str, tool: Callable[..., Any]) -> Callable[..., Any]:
    """The tool, reading columns of the canvas's datasets."""
    read = _READERS[tool_name]

    def run(**given: Any) -> Any:
        tables = {dataset.name: dataset.table for dataset in canvas.drawable_manager.dataset_manager.datasets}
        return read(tool, _with_lists_read(given), tables)

    return run


def _with_lists_read(given: Arguments) -> Arguments:
    """The arguments with a list written as text read as the list, and an empty text as none."""
    return {key: _list_in(value) if key in _DATA_ARGUMENTS else value for key, value in given.items()}


def _list_in(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    if text.startswith("["):
        try:
            return json.loads(text)
        except Exception:  # Brython raises more than ValueError
            raise ValueError(f"'{text[:60]}' is not a list of values; {SYNTAX}") from None
    return text


# ----------------------------------------------------------------------
# Plots and fits
# ----------------------------------------------------------------------
def _drawing(*names: str) -> Callable[..., Any]:
    """A tool that draws from one column, or from columns whose rows belong together."""

    def _read(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
        references = {name: given[name] for name in names if isinstance(given.get(name), str)}
        if not references:
            return tool(**given)
        lists = [name for name in names if isinstance(given.get(name), list)]
        if lists:
            raise ValueError(
                f"{' and '.join(references)} names a column, but {' and '.join(lists)} is a list; "
                "their values belong together, so name a column of the same dataset for each"
            )
        columns = read_columns(references, tables)
        if len(columns.values) < len(names):
            missing = [name for name in names if name not in columns.values]
            raise ValueError(f"{missing[0]} is needed too: name a column of '{columns.source.dataset}' for it")
        if LABELS in names and len(columns.values[LABELS]) > MAX_BARS:
            raise ValueError(
                f"these would be {len(columns.values[LABELS])} bars, and at most {MAX_BARS} are drawn; "
                "choose rows with where, or draw a histogram"
            )
        _check_fit_is_quick(given, len(next(iter(columns.values.values()))))
        result = tool(**{**given, **columns.values, "source": columns.source})
        return _with_source(result, columns)

    return _read


def _check_fit_is_quick(given: Arguments, rows: int) -> None:
    """Refuse a fit whose search would keep the page busy for long, and name the way that is quick."""
    model = str(given.get("model_type") or "").strip().lower()
    if model not in _SLOW_FITS or rows <= _SLOW_FITS[model][0]:
        return
    most, custom = _SLOW_FITS[model]
    raise ValueError(
        f"a {model} fit takes at most {most} rows of a dataset, and these are {rows}; use model_type custom with "
        f"model {custom} (at most 1000 rows), or fewer rows with a condition such as where row <= {most}"
    )


def _with_source(result: Any, columns: ColumnValues) -> Any:
    if not isinstance(result, dict):
        return result
    return {**result, "source": _short(columns.source.references), **_left_out(columns.rows_left_out)}


def _short(references: Mapping[str, str]) -> Any:
    return dict(references) if len(references) > 1 else next(iter(references.values()))


def _left_out(count: int) -> Dict[str, Any]:
    return {"rows_left_out": f"{count} without a value"} if count else {}


# ----------------------------------------------------------------------
# compute_descriptive_statistics
# ----------------------------------------------------------------------
def _describing(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
    data, y_data, group_by = given.get("data"), given.get("y_data"), given.get("group_by")
    if not isinstance(data, str) and not isinstance(y_data, str):
        return tool(data=data, y_data=y_data, group_by=group_by)
    if not isinstance(data, str) or isinstance(y_data, list) and y_data:
        raise ValueError("data and y_data belong together, so name a column of the same dataset for each")
    references = [read_reference(text, tables) for text in (data, y_data) if isinstance(text, str)]
    names = _short({key: reference.text for key, reference in zip(("data", "y_data"), references)})
    if not group_by:
        rows = complete_rows(references)
        left_out = _left_out(len(references[0].rows) - len(rows))
        return {**_figures(tool, references, rows), "source": names, **left_out}
    group = _group_column(str(group_by), references[0], tables)
    check_same_rows([*references, group])
    rows = complete_rows([*references, group])
    groups = {
        name: _figures(tool, references, members, allow_failure=True) for name, members in _groups(group, rows).items()
    }
    left_out = _left_out(len(references[0].rows) - len(rows))
    return {"group_by": group.heading, "groups": groups, "source": names, **left_out}


def _group_column(text: str, data: Reference, tables: Tables) -> Reference:
    """The column of group_by, named alone or as a reference; the conditions of the data hold for it."""
    headings = data.table.headings
    if "." not in text or match_name(unquoted(text.strip()), headings) is not None:
        return data._replace(column=column_index(text, headings), is_count=False)
    named = read_reference(text, tables)
    return named if named.conditions else named._replace(rows=data.rows)


def _groups(group: Reference, rows: Sequence[int]) -> Dict[str, List[int]]:
    """The rows with each value of the column."""
    members: Dict[str, List[int]] = {name: [] for name in counts_of(group, rows)}
    if len(members) > MAX_GROUPS:
        raise ValueError(
            f"'{group.heading}' has {len(members)} different values; at most {MAX_GROUPS} groups are possible"
        )
    for row, label in zip(rows, labels_of(group, rows)):
        members[label].append(row)
    return members


def _figures(
    tool: Callable[..., Any], references: Sequence[Reference], rows: Sequence[int], allow_failure: bool = False
) -> Dict[str, Any]:
    """The statistics of some rows, or how often each text comes."""
    first = references[0]
    if len(references) == 1 and (first.is_count or not is_numeric(first) and _holds_text(first, rows)):
        counts = counts_of(first, rows)
        if len(counts) > MAX_CATEGORIES:
            raise ValueError(f"'{first.heading}' holds text, {len(counts)} different ones; numbers are needed here")
        return {"count": len(rows), "categories": counts}
    values = [numbers_of(reference, rows) for reference in references]
    try:
        result: Dict[str, Any] = tool(data=values[0], y_data=values[1] if len(values) > 1 else None)
    except ValueError as exc:
        if not allow_failure:
            raise
        return {"count": len(rows), "note": str(exc)}
    return _with_short_modes(result)


def _holds_text(reference: Reference, rows: Sequence[int]) -> bool:
    try:
        numbers_of(reference, rows)
    except ValueError:
        return True
    return False


def _with_short_modes(figures: Dict[str, Any]) -> Dict[str, Any]:
    """The figures with a long list of modes, as large measured data have, cut short."""
    short: Dict[str, Any] = {}
    for key, value in figures.items():
        if key == "mode" and isinstance(value, list) and len(value) > MAX_LISTED_MODES:
            short[key] = value[:MAX_LISTED_MODES]
            short["mode_note"] = f"{len(value)} values are equally frequent; the first {MAX_LISTED_MODES} are listed"
        else:
            short[key] = _with_short_modes(value) if isinstance(value, dict) else value
    return short


# ----------------------------------------------------------------------
# Tests and intervals
# ----------------------------------------------------------------------
def _sampling(type_key: str) -> Callable[..., Any]:
    """A tool with sample1 and sample2, whose data may each be a column."""

    def _read(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
        samples = {key: dict(given[key]) for key in ("sample1", "sample2") if isinstance(given.get(key), dict)}
        for sample in samples.values():
            sample["data"] = _list_in(sample.get("data"))
        named = {key: sample["data"] for key, sample in samples.items() if isinstance(sample["data"], str)}
        if not named:
            return tool(**{**given, **samples})
        if given.get(type_key) == "paired_t":
            if len(named) < 2:
                raise ValueError("paired_t compares two columns of one dataset: name one in each sample's data")
            read_together = [read_columns(named, tables)]
        else:
            read_together = [read_columns({key: text}, tables) for key, text in named.items()]
        sources: Dict[str, str] = {}
        for columns in read_together:
            sources.update(columns.source.references)
            for key, values in columns.values.items():
                samples[key]["data"] = values
        result = tool(**{**given, **samples})
        left_out = _left_out(sum(columns.rows_left_out for columns in read_together))
        return {**result, "source": _short(sources), **left_out}

    return _read


def _counting(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
    """chi_squared_test: counts of a column's values, or of the pairs of two columns."""
    observed, table = given.get("observed"), given.get("table")
    if isinstance(table, str):
        return _independence(tool, given, table, tables)
    if not isinstance(observed, str):
        if isinstance(given.get("expected"), str) or _names_categories(given.get("expected")):
            raise ValueError("expected may name categories only when observed counts a column, such as survey.color")
        return tool(**given)
    if given.get("test_type") == "independence":
        raise ValueError("independence takes table, written as two columns: survey.sex by survey.vote")
    reference = read_reference(observed, tables)
    if is_numeric(reference) and not reference.is_count:
        return _given_counts(tool, given, tables)
    rows = complete_rows([reference])
    counts = counts_of(reference, rows)
    expected = given.get("expected")
    if expected is not None:
        counts, expected = _with_expected(counts, expected)
    if len(counts) > MAX_CATEGORIES:
        raise ValueError(
            f"'{reference.heading}' has {len(counts)} different values; at most {MAX_CATEGORIES} are tested"
        )
    result = tool(**{**given, "observed": list(counts.values()), "expected": expected})
    left_out = _left_out(len(reference.rows) - len(rows))
    return {
        **result,
        "categories": list(counts),
        "observed": list(counts.values()),
        "source": reference.text,
        **left_out,
    }


def _given_counts(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
    """A column that already holds the counts, one row for each category; expected may be a column beside it."""
    names = {key: given[key] for key in ("observed", "expected") if isinstance(given.get(key), str)}
    if _names_categories(given.get("expected")):
        raise ValueError(f"'{names['observed']}' holds numbers; {_COUNT_HINT}, and expected may name them")
    columns = read_columns(names, tables)
    result = _with_source(tool(**{**given, **columns.values}), columns)
    note = f"the numbers in {names['observed']} were taken as the observed counts; {_COUNT_HINT}"
    return {**result, "observed": columns.values["observed"], "how_read": note}


_COUNT_HINT = "to count how often each number comes, write observed as count(dataset.column)"


def _names_categories(expected: Any) -> bool:
    return isinstance(expected, list) and any(isinstance(item, dict) for item in expected)


def _with_expected(counts: Dict[str, int], expected: Any) -> Tuple[Dict[str, int], List[Any]]:
    """The counts and the expected values in one order; a category that never came counts 0.

    Raises:
        ValueError: The expected values do not say which category they are for, or leave one out
    """
    names = list(counts)
    if not isinstance(expected, list) or not all(isinstance(item, dict) for item in expected):
        raise ValueError(
            "say which category each expected value is for: expected as "
            f'[{{"category": "{names[0]}", "value": 0.5}}, ...]; the categories are {listed(names, MAX_CATEGORIES)}'
        )
    ordered: Dict[str, int] = {}
    values: List[Any] = []
    for item in expected:
        wanted = str(item.get("category"))
        index = match_value(wanted, names)
        name = wanted if index is None else names[index]
        if name in ordered:
            raise ValueError(f"expected gives category '{name}' twice")
        ordered[name] = counts.get(name, 0)
        values.append(item.get("value"))
    forgotten = [name for name in names if name not in ordered]
    if forgotten:
        raise ValueError(f"expected has no value for {listed(forgotten)}; the categories are {listed(names)}")
    return ordered, values


def _independence(tool: Callable[..., Any], given: Arguments, text: str, tables: Tables) -> Any:
    """The table of how often each pair of values comes: survey.sex by survey.vote."""
    first, second = _crossed(text, tables)
    rows = complete_rows([first, second])
    groups = _groups(first, rows)
    columns = list(counts_of(second, rows))
    if len(columns) > MAX_GROUPS:
        raise ValueError(f"'{second.heading}' has {len(columns)} different values; at most {MAX_GROUPS} are tested")
    counted = [counts_of(second, members) for members in groups.values()]
    table = [[counts.get(name, 0) for name in columns] for counts in counted]
    result = tool(**{**given, "table": table})
    return {
        **result,
        "rows": list(groups),
        "columns": columns,
        "table": table,
        "source": f"{first._replace(conditions=()).text} by {second.text}",
        **_left_out(len(first.rows) - len(rows)),
    }


def _crossed(text: str, tables: Tables) -> Tuple[Reference, Reference]:
    """The two columns of "survey.sex by survey.vote where age >= 18"; the conditions hold for both."""
    parts = text.split(" by ")
    problem: Optional[ValueError] = None
    for split in range(1, len(parts)):
        left, right = " by ".join(parts[:split]).strip(), " by ".join(parts[split:]).strip()
        try:
            second = read_reference(right, tables)
            first = read_reference(left, tables)
        except ValueError as exc:
            problem = problem or exc
            continue
        if not first.conditions:
            first = first._replace(rows=second.rows)
        check_same_rows([first, second])
        return first, second
    raise problem or ValueError("table is written as two columns of a dataset, such as survey.sex by survey.vote")


_DATA_ARGUMENTS = frozenset(("data", "x_data", "y_data", "values", LABELS, "observed", "expected", "table"))

_READERS: Dict[str, Callable[..., Any]] = {
    "plot_histogram": _drawing("data"),
    "plot_box": _drawing("data"),
    "plot_scatter": _drawing("x_data", "y_data"),
    "plot_bars": _drawing("values", LABELS),
    "fit_regression": _drawing("x_data", "y_data"),
    "compute_descriptive_statistics": _describing,
    "hypothesis_test": _sampling("test_type"),
    "confidence_interval": _sampling("interval_type"),
    "chi_squared_test": _counting,
}
