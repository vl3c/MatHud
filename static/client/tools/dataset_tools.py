"""Statistics, fit and plot tools that take a column of a dataset where they take a list.

``reading_datasets(canvas, tool_name, tool)`` wraps a tool: an argument such as
"heights.weight where sex = F" (utils/data/column_reference.py) becomes the numbers it names
before the tool runs, and the answer says which columns were read and how many rows were left
out for a missing value. A call that gives lists only runs as it did before.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from utils.data.cell_numbers import given_number_text
from utils.data.column_reference import (
    SYNTAX,
    Reference,
    check_same_rows,
    complete,
    counts_of,
    is_numeric,
    labels_of,
    numbers_of,
    read_reference,
    why_some_text,
)
from utils.data.column_values import LABELS, ColumnValues, read_columns
from utils.data.name_match import column_index, listed, match_name, match_value, unquoted
from utils.data.table import Table, category_counts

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
# From so many different numbers on, both columns of a table of pairs look measured and not chosen
_MANY_NUMBERS = 6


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
        lists = [name for name in names if isinstance(given.get(name), list) and given[name]]  # [] is none given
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
        read = complete(references)
        left_out = _left_out(len(references[0].rows) - len(read[0].rows))
        return {**_figures(tool, read), "source": names, **left_out}
    group = _group_column(str(group_by), references[0], tables)
    *read, group = complete([*references, group])
    groups: Dict[str, Dict[str, Any]] = {}
    without_value = len(references[0].rows) - len(group.rows)
    for name, rows in _groups(group):
        try:  # n/a is a missing value in a group of numbers, though another group holds a text
            members = complete([reference._replace(rows=rows) for reference in read])
            without_value += len(rows) - len(members[0].rows)
            groups[name] = _figures(tool, members)
        except ValueError as exc:
            groups[name] = {"count": len(rows), "note": str(exc)}
    left_out = _left_out(without_value)
    return {"group_by": group.heading, "groups": groups, "source": names, **left_out}


def _group_column(text: str, data: Reference, tables: Tables) -> Reference:
    """The column of group_by, named alone or as a reference; the conditions of the data hold for it."""
    headings = data.table.headings
    if "." not in text or match_name(unquoted(text.strip()), headings) is not None:
        return data._replace(column=column_index(text, headings), is_count=False)
    named = read_reference(text, tables)
    return named if named.conditions else named._replace(rows=data.rows)


def _groups(group: Reference) -> List[Tuple[str, Tuple[int, ...]]]:
    """Each value of the column with its rows."""
    names = [name for name, _ in counts_of(group)]
    if len(names) > MAX_GROUPS:
        raise ValueError(
            f"'{group.heading}' has {len(names)} different values; at most {MAX_GROUPS} groups are possible"
        )
    members: Dict[str, List[int]] = {name: [] for name in names}
    for row, label in zip(group.rows, labels_of(group)):
        members[label].append(row)
    return [(name, tuple(members[name])) for name in names]


def _figures(tool: Callable[..., Any], references: Sequence[Reference]) -> Dict[str, Any]:
    """The statistics of the rows, or how often each text comes."""
    first = references[0]
    if len(references) == 1 and (first.is_count or not is_numeric(first)):
        counts = counts_of(first)
        note = "" if first.is_count else why_some_text(first)
        if len(counts) > MAX_CATEGORIES:
            many = f"'{first.heading}' holds text, {len(counts)} different ones"
            raise ValueError(f"{note or many}; numbers are needed here")
        figures = {"count": len(first.rows), "categories": dict(counts)}
        return {**figures, "note": f"{note}, so its values are counted"} if note else figures
    values = [numbers_of(reference) for reference in references]
    if len(values) > 1:
        result: Dict[str, Any] = tool(data=values[0], y_data=values[1])
    else:
        result = {**tool(data=values[0], y_data=None), "sum": math.fsum(values[0])}
    return _with_short_modes(result)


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
    (read,) = complete([reference])
    counts = counts_of(read)
    expected = given.get("expected") or None  # [] is none given
    if expected is not None:
        counts, expected = _with_expected(counts, expected)
    if len(counts) > MAX_CATEGORIES:
        raise ValueError(
            f"'{reference.heading}' has {len(counts)} different values; at most {MAX_CATEGORIES} are tested"
        )
    observed_counts = [count for _, count in counts]
    result = tool(**{**given, "observed": observed_counts, "expected": expected})
    left_out = _left_out(len(reference.rows) - len(read.rows))
    return {
        **result,
        "categories": [name for name, _ in counts],
        "observed": observed_counts,
        "source": reference.text,
        **left_out,
        **_how_counted([name for name, _ in counts], observed_counts, is_equal=expected is None),
    }


def _how_counted(names: Sequence[str], counts: Sequence[int], is_equal: bool) -> Dict[str, Any]:
    """What a person has to know who meant another test: values that never came, or a column of counts."""
    notes = []
    if is_equal:
        shares = f"equal shares were expected for the {len(names)} values that came ({listed(names, MAX_CATEGORIES)})"
        notes.append(f"{shares}; a value that was possible and never came counts when expected names every value")
    if _look_like_a_grid(counts):
        notes.append(_COUNTED_ROWS)
    return {"how_read": ". ".join(notes)} if notes else {}


def _look_like_a_grid(counts: Iterable[int]) -> bool:
    """Whether everything comes equally often, as where each row is a category and another column its count."""
    return len(set(counts)) == 1


_COUNTED_ROWS = (
    "each row was counted as one, and everything comes equally often; when another column holds the counts, "
    "write observed as that column, or table as lists of its numbers"
)


def _given_counts(tool: Callable[..., Any], given: Arguments, tables: Tables) -> Any:
    """A column that already holds the counts, one row for each category; expected may be a column beside it."""
    names = {key: given[key] for key in ("observed", "expected") if isinstance(given.get(key), str)}
    if _names_categories(given.get("expected")):
        raise ValueError(
            f"'{names['observed']}' was read as the counts themselves, so give expected as a list in the order of its "
            f"rows, or as a column beside it; {_COUNT_HINT}, and expected may name the numbers"
        )
    columns = read_columns(names, tables)
    result = _with_source(tool(**{**given, **columns.values}), columns)
    note = f"the numbers in {names['observed']} were taken as the observed counts; {_COUNT_HINT}"
    return {**result, "observed": columns.values["observed"], "how_read": note}


_COUNT_HINT = "to count how often each number comes, write observed as count(dataset.column)"


def _names_categories(expected: Any) -> bool:
    return isinstance(expected, list) and any(isinstance(item, dict) for item in expected)


def _with_expected(counts: List[Tuple[str, int]], expected: Any) -> Tuple[List[Tuple[str, int]], List[Any]]:
    """The counts in the order of the expected values, and these; a category that never came counts 0.

    Raises:
        ValueError: The expected values do not say which category they are for, or leave one out
    """
    names, count_of = [name for name, _ in counts], dict(counts)
    if not isinstance(expected, list) or not all(isinstance(item, dict) for item in expected):
        raise ValueError(
            "say which category each expected value is for: expected as "
            f'[{{"category": "{names[0]}", "value": 0.5}}, ...]; the categories are {listed(names, MAX_CATEGORIES)}'
        )
    ordered: List[str] = []
    values: List[Any] = []
    for item in expected:
        category = item.get("category")
        wanted = given_number_text(category) if isinstance(category, (int, float)) else str(category)
        index = match_value(wanted, names)
        name = wanted if index is None else names[index]
        if name in ordered:
            raise ValueError(f"expected gives category '{name}' twice")
        ordered.append(name)
        values.append(item.get("value"))
    forgotten = [name for name in names if name not in ordered]
    if forgotten:
        raise ValueError(f"expected has no value for {listed(forgotten)}; the categories are {listed(names)}")
    return [(name, count_of.get(name, 0)) for name in ordered], values


def _independence(tool: Callable[..., Any], given: Arguments, text: str, tables: Tables) -> Any:
    """The table of how often each pair of values comes: survey.sex by survey.vote."""
    first, second = _crossed(text, tables)
    read = complete([first, second])
    rows, columns = [[name for name, _ in counts_of(reference)] for reference in read]
    for reference, names in zip(read, (rows, columns)):
        if len(names) > MAX_GROUPS:
            raise ValueError(
                f"'{reference.heading}' has {len(names)} different values; at most {MAX_GROUPS} are tested"
            )
    pairs = category_counts(zip(labels_of(read[0]), labels_of(read[1])))
    table = [[pairs.get((row, column), 0) for column in columns] for row in rows]
    result = tool(**{**given, "table": table})
    is_grid = _look_like_a_grid(pairs.values())
    are_measured = all(map(is_numeric, read)) and min(len(rows), len(columns)) >= _MANY_NUMBERS
    return {
        **result,
        "rows": rows,
        "columns": columns,
        "table": table,
        "source": f"{first._replace(conditions=()).text} by {second.text}",
        **_left_out(len(first.rows) - len(read[0].rows)),
        **({"how_read": _MEASURED if are_measured else _COUNTED_ROWS} if are_measured or is_grid else {}),
    }


_MEASURED = (
    "both columns hold many different numbers, and each was taken as a category of its own; whether two measured "
    "quantities go together is told by r of compute_descriptive_statistics (data and y_data), or fit_regression"
)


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
