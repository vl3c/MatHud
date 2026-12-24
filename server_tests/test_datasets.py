"""Datasets on a canvas: the tools, undo, saving, and what the model is shown."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from chat.prompt_canvas_state import with_dataset_summaries
from drawables.dataset import free_dataset_name
from server.canvas_state_formatter import render_delta, render_min_json, render_text
from server.functions_definitions import FUNCTIONS
from server.tool_search.service import ToolSearchService
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from tools import delete_tool
from view.canvas import Canvas
from workspace.restore.canvas_restorer import CanvasRestorer

HEIGHTS = "name,sex,height,weight\nAnn,F,170,65\nBob,M,180,\nCid,M,175.5,81"


@pytest.fixture
def canvas() -> Canvas:
    canvas = Canvas(500, 500, draw_enabled=False)
    canvas.drawable_manager.dataset_manager.create_dataset("heights", HEIGHTS)
    return canvas


def _update(canvas: Canvas, **changes: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = canvas.drawable_manager.dataset_manager.update_dataset("heights", **changes)
    return result


def _table(canvas: Canvas, name: str = "heights") -> Any:
    return canvas.drawable_manager.dataset_manager.require_dataset(name).table


def _shown(canvas: Canvas) -> Dict[str, Any]:
    state: Dict[str, Any] = with_dataset_summaries(
        canvas.get_canvas_state(), canvas.drawable_manager.dataset_manager.datasets
    )
    return state


def test_create_answers_with_the_columns_and_how_it_was_read(canvas: Canvas) -> None:
    result = canvas.drawable_manager.dataset_manager.create_dataset("b", "a\tb\n1,250\tx\n2,500\ty")
    assert result["rows"] == 2
    assert result["columns"][0] == {"name": "a", "kind": "number", "min": 1250.0, "max": 2500.0, "mean": 1875.0}
    assert "1,250 was read as 1250" in result["read_as"]
    escaped = canvas.drawable_manager.dataset_manager.create_dataset("c", "a,b\\n1,2")
    assert escaped["rows"] == 1


@pytest.mark.parametrize("name", ["heights", "Heights", "", "2x", "a b", "a.b"])
def test_refuses_names(canvas: Canvas, name: str) -> None:
    with pytest.raises(ValueError):
        canvas.drawable_manager.dataset_manager.create_dataset(name, HEIGHTS)


def test_a_dataset_leaves_its_name_to_other_objects(canvas: Canvas) -> None:
    managers = canvas.drawable_manager
    managers.dataset_manager.create_dataset("a", HEIGHTS)
    managers.parameter_manager.set_parameter("a", 2)
    assert managers.parameter_manager.get_parameter("a").value == 2


def test_reads_rows(canvas: Canvas) -> None:
    read = canvas.drawable_manager.dataset_manager.read_dataset
    assert read("heights")["rows"][1] == [2, "Bob", "M", 180, None]
    some = read("HEIGHTS", columns=["weight", "name"], where="sex = M")
    assert some["columns"] == ["row", "weight", "name"]
    assert some["rows"] == [[2, None, "Bob"], [3, 81, "Cid"]]
    assert some["rows_that_fit"] == 2
    first = read("heights", row_count=1, start_row=2)
    assert [row[0] for row in first["rows"]] == [2]
    assert "start_row 3" in first["more"]
    with pytest.raises(ValueError, match="the datasets are 'heights'"):
        read("weights")


def test_long_tables_come_in_parts(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    manager.create_dataset("long", "\n".join(["x", *(str(i) for i in range(450))]))
    seen = []
    start = 1
    while True:
        part = manager.read_dataset("long", start_row=start)
        seen += [row[1] for row in part["rows"]]
        if "more" not in part:
            break
        start = int(part["more"].split("start_row ")[1])
    assert seen == list(range(450))


def test_rows_and_columns_mean_the_table_before_the_call(canvas: Canvas) -> None:
    result = _update(
        canvas,
        set_cells=[{"row": 3, "column": "weight", "value": 82.5}],
        add_rows=[["Dee", "F", 160, None]],
        delete_rows=[1],
        rename_columns=[{"column": "height", "new_name": "Height (cm)"}],
        delete_columns=["sex"],
    )
    assert _table(canvas).headings == ["name", "Height (cm)", "weight"]
    assert _table(canvas).rows() == [["Bob", "180", ""], ["Cid", "175.5", "82.5"], ["Dee", "160", ""]]
    assert result["changed_rows"] == [[2, "Cid", 175.5, 82.5], [3, "Dee", 160, None]]
    assert result["rows_deleted"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"set_cells": [{"row": 1, "column": "weight", "value": 1}, {"row": 9, "column": "weight", "value": 1}]},
        {"set_cells": [{"row": 0, "column": "weight", "value": 1}]},
        {"set_cells": [{"row": 1, "column": "weigth", "value": 1}]},
        {"add_rows": [["Dee", "F", 160]]},
        {"delete_rows": [4]},
        {"rename_columns": [{"column": "height", "new_name": "weight"}]},
        {"delete_columns": ["name", "sex", "height", "weight"]},
        {"delete_where": "sex = X"},
        {"new_name": "a b"},
        {"set_cells": [{"row": 1, "column": "weight", "value": 65}]},
        {},
    ],
)
def test_all_of_an_edit_or_nothing(canvas: Canvas, changes: Dict[str, Any]) -> None:
    before = canvas.get_canvas_state()
    steps = len(canvas.undo_redo_manager.undo_stack)
    with pytest.raises(ValueError):
        _update(canvas, **changes)
    assert canvas.get_canvas_state() == before
    assert len(canvas.undo_redo_manager.undo_stack) == steps


def test_renamed_columns_may_swap(canvas: Canvas) -> None:
    swap = [{"column": "height", "new_name": "weight"}, {"column": "weight", "new_name": "height"}]
    _update(canvas, rename_columns=swap)
    assert _table(canvas).headings == ["name", "sex", "weight", "height"]


def test_says_when_a_column_stops_being_numbers(canvas: Canvas) -> None:
    result = _update(canvas, set_cells=[{"row": 1, "column": "height", "value": "17o"}])
    assert "'17o' in row 1" in result["note"]


def test_numbers_are_written_with_the_decimal_mark_of_the_table(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    manager.create_dataset("eu", "x;y\n1,5;2\n2,5;3")
    manager.update_dataset("eu", set_cells=[{"row": 1, "column": "x", "value": 1.25}])
    manager.compute_column("eu", "z", "x/y")
    assert _table(canvas, "eu").rows()[0] == ["1,25", "2", "0,625"]


def test_compute_column_adds_or_replaces(canvas: Canvas) -> None:
    compute = canvas.drawable_manager.dataset_manager.compute_column
    result = compute("heights", "bmi", "weight/(height/100)^2")
    assert result["first_values"][1] is None
    assert result["rows_left_empty"] == "1 where a column it uses has no value"
    assert not result["replaced"]
    assert compute("heights", "bmi", "1")["replaced"]
    assert _table(canvas).headings == ["name", "sex", "height", "weight", "bmi"]


def test_undo_and_redo(canvas: Canvas) -> None:
    before = _table(canvas).to_text()
    _update(canvas, new_name="people", delete_rows=[1])
    canvas.undo()
    assert _table(canvas).to_text() == before
    canvas.redo()
    assert _table(canvas, "people").row_count == 2


def test_an_edited_dataset_keeps_its_place(canvas: Canvas) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset("second", HEIGHTS)
    _update(canvas, delete_rows=[1])
    assert [dataset.name for dataset in canvas.drawable_manager.dataset_manager.datasets] == ["heights", "second"]


def test_saved_and_restored(canvas: Canvas) -> None:
    _update(canvas, set_cells=[{"row": 1, "column": "name", "value": "Ana\tM\nB"}])
    canvas.drawable_manager.dataset_manager.create_dataset("eu", "x;y\n1,5;2")
    state = json.loads(json.dumps(canvas.get_canvas_state()))
    other = Canvas(500, 500, draw_enabled=False)
    assert CanvasRestorer(other).restore(state) == []
    assert other.get_canvas_state()["Datasets"] == state["Datasets"]


@pytest.mark.parametrize("args", [{}, {"table": 5}, {"table": "a\tb\n1"}, {"table": "a\ta\n1\t2"}])
def test_a_damaged_dataset_is_reported(args: Dict[str, Any]) -> None:
    canvas = Canvas(500, 500, draw_enabled=False)
    problems = CanvasRestorer(canvas).restore({"Datasets": [{"name": "d", "args": args}]})
    assert len(problems) == 1


def test_clearing_the_drawing_keeps_the_data(canvas: Canvas) -> None:
    canvas.create_point(1, 2)
    canvas.clear_drawing()
    assert [drawable.name for drawable in canvas.get_drawables()] == ["heights"]
    canvas.undo()
    assert len(canvas.get_drawables()) == 2
    canvas.clear()
    assert canvas.get_drawables() == []


def test_delete_object(canvas: Canvas) -> None:
    answer = delete_tool.delete_object_tool(canvas)("heights", "dataset")
    assert answer == "Deleted the dataset heights."
    assert canvas.drawable_manager.dataset_manager.datasets == []


# ----------------------------------------------------------------------
# What the model is shown
# ----------------------------------------------------------------------
def test_the_canvas_text_gives_figures(canvas: Canvas) -> None:
    text = render_text(_shown(canvas))
    assert (
        "heights = Dataset(3 rows; name text Ann 1, Bob 1, Cid 1; sex text F 1, M 2; height 170..180 mean 175.167; "
        "weight 65..81 mean 73, 1 missing)  rows: Ann, F, 170, 65 | Bob, M, 180, - | Cid, M, 175.5, 81"
    ) in text


def test_no_prompt_holds_the_rows_of_a_long_table(canvas: Canvas) -> None:
    rows = "\n".join(f"{i},cell{i}" for i in range(500))
    canvas.drawable_manager.dataset_manager.create_dataset("long", f"n,word\n{rows}")
    raw, shown = canvas.get_canvas_state(), _shown(canvas)
    for text in (json.dumps(shown), render_text(shown), render_min_json(shown), render_text(raw), render_min_json(raw)):
        assert "cell250" not in text
    assert "long = Dataset(500 rows; n 0..499 mean 249.5; word text, 500 different)" in render_text(shown)


def test_a_table_that_cannot_be_summed_up_is_left_out() -> None:
    state = {"Datasets": [{"name": "d", "args": {"table": "a\tb\nsecret"}}]}
    assert "secret" not in json.dumps(with_dataset_summaries(state, []))


def test_an_edit_shows_in_the_changes(canvas: Canvas) -> None:
    before = _shown(canvas)
    _update(canvas, set_cells=[{"row": 1, "column": "height", "value": 170.0000001}])
    assert "edit 1" in render_delta(before, _shown(canvas))


def test_a_wide_table_shows_only_its_names(canvas: Canvas) -> None:
    names = [f"c{i}" for i in range(30)]
    text = "\n".join(",".join(row) for row in (names, *[["1"] * 30] * 5))
    canvas.drawable_manager.dataset_manager.create_dataset("wide", text)
    assert "wide = Dataset(5 rows; 30 columns: c0, c1," in render_text(_shown(canvas))


def test_the_tools_take_what_their_schemas_say() -> None:
    from drawables.dataset import Dataset
    from managers.dataset_manager import DatasetManager

    import inspect

    assert Dataset.__doc__
    for tool in FUNCTIONS:
        function = tool["function"]
        if function["name"] in ("create_dataset", "read_dataset", "update_dataset", "compute_column"):
            method = inspect.signature(getattr(DatasetManager, function["name"]))
            assert list(function["parameters"]["properties"]) == list(method.parameters)[1:]


@pytest.mark.parametrize(
    ("query", "tool"),
    [
        ("save these numbers as a dataset", "create_dataset"),
        ("put this data in a table", "create_dataset"),
        ("show me the first 10 rows of the dataset", "read_dataset"),
        ("how many rows have age above 18", "read_dataset"),
        ("change row 3 weight to 72", "update_dataset"),
        ("delete row 5", "update_dataset"),
        ("remove the last column", "update_dataset"),
        ("rename the column wt to weight", "update_dataset"),
        ("add a BMI column", "compute_column"),
        ("make a new column speed = distance/time", "compute_column"),
        ("calculate the z-scores as a new column", "compute_column"),
        ("delete the dataset heights", "delete_object"),
        ("remove the table", "delete_object"),
        ("compute the average of the weight column", "compute_descriptive_statistics"),
        ("make a histogram of the weight column", "plot_histogram"),
        ("fit a line to the height and weight columns", "fit_regression"),
        ("find the mean of the data", "compute_descriptive_statistics"),
    ],
)
def test_tool_search_finds_the_tool(query: str, tool: str) -> None:
    assert _found(query)[0] == tool


@pytest.mark.parametrize(
    "query",
    [
        "reduce the matrix to row echelon form",
        "which column vectors are independent",
        "how many ways to arrange 6 people in a row",
        "make a table of values for f(x) = x^2",
        "set the entry a12 of the matrix to 5",
        "add a new point on the circle",
        "change the value of a to 5",
        "z table value for 1.96",
    ],
)
def test_other_tables_rows_and_columns_do_not_find_them(query: str) -> None:
    assert not set(_found(query)) & {"create_dataset", "read_dataset", "update_dataset", "compute_column"}


def _found(query: str) -> List[str]:
    return [tool["function"]["name"] for tool in ToolSearchService(client=None).search_tools_local(query, 10)]


def test_given_numbers_keep_their_digits(canvas: Canvas) -> None:
    _update(canvas, add_rows=[["Dan", "M", 2850101223344, 1234567890.123]])
    assert _table(canvas).rows(3) == [["Dan", "M", "2850101223344", "1234567890.123"]]


def test_the_rows_of_a_small_table_are_shown_unrounded(canvas: Canvas) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset("pay", "name,net\nAnn,12345.67\nBob,44.4267674\n-,")
    text = render_text(_shown(canvas))
    assert 'rows: Ann, 12345.67 | Bob, 44.4267674 | "-", -' in text
    assert "net 44.4267674..12345.67" in text
    assert "12345.67" in render_min_json(_shown(canvas))


def test_a_column_may_take_the_name_of_a_deleted_one(canvas: Canvas) -> None:
    _update(canvas, rename_columns=[{"column": "weight", "new_name": "height"}], delete_columns=["height"])
    assert _table(canvas).headings == ["name", "sex", "height"]
    with pytest.raises(ValueError, match="renamed twice"):
        _update(canvas, rename_columns=[{"column": "sex", "new_name": "a"}, {"column": "Sex", "new_name": "b"}])


def test_a_computed_column_may_be_named_in_quotes(canvas: Canvas) -> None:
    compute = canvas.drawable_manager.dataset_manager.compute_column
    assert compute("heights", '"h-2"', "height*2")["column"]["name"] == "h-2"
    result = compute("heights", '"h-2"', "height*3")
    assert result["replaced"] and result["first_values"][0] == 510
    assert _table(canvas).headings == ["name", "sex", "height", "weight", "h-2"]


def test_a_dataset_is_deleted_regardless_of_case(canvas: Canvas) -> None:
    assert "heights" in delete_tool.delete_object_tool(canvas)("Heights", "dataset")
    assert not canvas.drawable_manager.dataset_manager.datasets


def test_very_small_figures_are_shown(canvas: Canvas) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset("atoms", "r\n6e-11\n4.5e-10")
    assert "r 6e-11..4.5e-10 mean 2.55e-10" in render_text(_shown(canvas))


def test_an_edit_that_does_nothing_or_contradicts_itself_is_refused(canvas: Canvas) -> None:
    with pytest.raises(ValueError, match="no row fits"):
        _update(canvas, delete_where="height > 500")
    with pytest.raises(ValueError, match="both changed and deleted"):
        _update(canvas, set_cells=[{"row": 1, "column": "weight", "value": 1}], delete_rows=[1])


def test_an_edit_after_an_undo_has_a_number_of_its_own(canvas: Canvas) -> None:
    _update(canvas, set_cells=[{"row": 1, "column": "name", "value": "Ana"}])
    first = canvas.drawable_manager.dataset_manager.require_dataset("heights").revision
    canvas.undo()
    _update(canvas, set_cells=[{"row": 2, "column": "name", "value": "Bo"}])
    assert canvas.drawable_manager.dataset_manager.require_dataset("heights").revision != first


def test_point_decimals_from_the_model_in_a_comma_table(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    manager.create_dataset("eu", "a;x\nAnn;1,5\nBob;2,5")
    manager.update_dataset("eu", set_cells=[{"row": 1, "column": "x", "value": "1.755"}])
    assert _table(canvas, "eu").value(0, 1) == 1.755


def test_a_row_longer_than_the_headings_is_pointed_out(canvas: Canvas) -> None:
    result = canvas.drawable_manager.dataset_manager.create_dataset("sales", "month,sales\nJan,1,234\nFeb,2")
    assert "1 more cells than it" in result["read_as"]


def test_a_computed_column_never_replaces_one_with_another_case(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    manager.create_dataset("squares", "a\n1\n2")
    assert not manager.compute_column("squares", "A", "a^2")["replaced"]
    assert _table(canvas, "squares").rows() == [["1", "1"], ["2", "4"]]


def test_times_stay_as_given_in_a_comma_table(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    manager.create_dataset("temp", "Data;Ora;Temp\n31.12;8.30;-1,5\n01.01;14.15;2,5")
    manager.update_dataset("temp", add_rows=[["02.01", "9.30", 3.5]])
    assert _table(canvas, "temp").rows(2) == [["02.01", "9.30", "3,5"]]


def test_refuses_a_table_written_as_json(canvas: Canvas) -> None:
    for table in ('[["a", "b"], [1, 2]]', '[{"a": 1, "b": 2}]'):
        with pytest.raises(ValueError, match="JSON"):
            canvas.drawable_manager.dataset_manager.create_dataset("j", table)


def test_a_dataset_takes_the_place_of_another(canvas: Canvas) -> None:
    manager = canvas.drawable_manager.dataset_manager
    old = manager.require_dataset("heights")
    name = free_dataset_name("Heights", [dataset.name for dataset in manager.datasets])
    assert name == "Heights_2"
    manager.create_dataset(name, "a,b\n1,2")
    merged = manager.put_in_place_of(manager.require_dataset(name), old)
    assert [dataset.name for dataset in manager.datasets] == ["heights"]
    assert merged.revision > old.revision and _table(canvas).headings == ["a", "b"]
    canvas.undo()
    assert [dataset.name for dataset in manager.datasets] == ["heights", "Heights_2"]


def test_large_figures_are_short(canvas: Canvas) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset("stars", "name,mass\na,1.99e30\nb,6.39e23")
    assert "6.39e+23..1.99e+30" in render_text(_shown(canvas))


def test_a_computed_column_names_the_sliders_it_read(canvas: Canvas) -> None:
    manager = canvas.drawable_manager
    manager.dataset_manager.create_dataset("d", "height (cm),n\n170,1\n180,2")
    previous = manager.parameter_manager.claim_namespace()
    manager.parameter_manager.set_parameter("height", 3)
    try:
        assert manager.dataset_manager.compute_column("d", "k", "height * n")["sliders_used"] == {"height": 3.0}
        assert "sliders_used" not in manager.dataset_manager.compute_column("d", "k", "2 * n")
    finally:
        manager.parameter_manager.release_namespace(previous)
