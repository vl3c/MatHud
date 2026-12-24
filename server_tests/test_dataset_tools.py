"""Columns of a dataset in the statistics, fit and plot tools."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict
from unittest.mock import MagicMock

import pytest

from chat.prompt_canvas_state import with_dataset_summaries
from server.canvas_state_formatter import render_text
from server.tool_argument_validator import ToolArgumentValidator
from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from tools.function_registry import FunctionRegistry
from utils.data.column_reference import read_reference
from utils.data.table_text import read_table
from view.canvas import Canvas
from workspace.restore.canvas_restorer import CanvasRestorer

PEOPLE = """name,sex,Height (cm),weight,vote
Ann,F,160,55,yes
Bea,F,165,60,no
Cid,M,180,80,yes
Dan,M,175,,no
Eve,F,170,62,yes
Fay,F,155,50,yes
Gus,M,185,88,no
Hal,M,178,77,yes"""


@pytest.fixture
def canvas() -> Canvas:
    canvas = Canvas(500, 500, draw_enabled=False)
    canvas.drawable_manager.dataset_manager.create_dataset("people", PEOPLE)
    canvas.drawable_manager.dataset_manager.create_dataset("rolls", "face\n" + "\n".join("1 1 2 3 3 3 5 6".split()))
    return canvas


@pytest.fixture
def call(canvas: Canvas) -> Callable[..., Dict[str, Any]]:
    """Runs a tool as a model's call reaches it: validated, with omitted arguments as null."""
    functions = FunctionRegistry.get_available_functions(canvas, MagicMock())

    def run(tool: str, **arguments: Any) -> Dict[str, Any]:
        checked = ToolArgumentValidator.validate(tool, arguments)
        assert checked["valid"], checked["errors"]
        result: Dict[str, Any] = functions[tool](**checked["arguments"])
        json.dumps(result)
        return result

    return run


def _prompt(canvas: Canvas) -> str:
    datasets = canvas.drawable_manager.dataset_manager.datasets
    text: str = render_text(with_dataset_summaries(canvas.get_canvas_state(), datasets))
    return text


# ----------------------------------------------------------------------
# References
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "column", "rows"),
    [
        ("people.weight", "weight", 8),
        ("People.Weight", "weight", 8),
        ('"people.weight"', "weight", 8),
        ('people."Height (cm)"', "Height (cm)", 8),
        ("people.height_cm where sex = F", "Height (cm)", 4),
        ("people.weight where sex=F and weight >= 55", "weight", 3),
        ("people.weight where people.sex = F and people.weight > 55", "weight", 2),
        ("people.row where row <= 3", "row", 3),
        ("rolls", "face", 8),
        ("rolls where face > 2", "face", 5),
        ("count(people.vote where sex = F)", "vote", 4),
        ("count(people.vote) where sex = F", "vote", 4),
    ],
)
def test_reads_references(text: str, column: str, rows: int) -> None:
    tables = {
        "people": read_table(PEOPLE).table,
        "rolls": read_table("face\n1\n1\n2\n3\n3\n3\n5\n6").table,
    }
    reference = read_reference(text, tables)
    assert (reference.heading, len(reference.rows)) == (column, rows)
    again = read_reference(reference.text, tables)
    assert (again.heading, again.rows, again.is_count) == (reference.heading, reference.rows, reference.is_count)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("people", "several columns"),
        ("people.age", "no column 'age'"),
        ("friends.weight", "names no dataset"),
        ('people["weight"]', "names no dataset"),
        ("weight", "names no dataset"),
        ("55, 60, 62", "names no dataset"),
        ("people.weight where sex = X", "no cell of 'sex' is 'X'"),
        ("people.weight where weight > 500", "no row"),
        ("people.weight where sex = F or sex = M", "'or' is not possible"),
        ("people.name", "'name' holds text"),
    ],
)
def test_refuses_other_references(call: Callable[..., Any], text: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        call("plot_histogram", data=text)


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------
def test_describes_a_column_and_its_groups(call: Callable[..., Any]) -> None:
    whole = call("compute_descriptive_statistics", data="people.weight")
    assert (whole["count"], whole["rows_left_out"]) == (7, "1 without a value")
    groups = call("compute_descriptive_statistics", data="people.weight", group_by="sex")["groups"]
    assert {name: figures["count"] for name, figures in groups.items()} == {"F": 4, "M": 3}
    assert groups["F"]["mean"] == pytest.approx(56.75)
    filtered = call("compute_descriptive_statistics", data="people.weight where vote = yes", group_by="people.sex")
    assert [figures["count"] for figures in filtered["groups"].values()] == [3, 2]


def test_describes_pairs_and_text(call: Callable[..., Any]) -> None:
    pairs = call("compute_descriptive_statistics", data="people.height_cm", y_data="people.weight")
    assert pairs["r"] == pytest.approx(0.98, abs=0.02)
    assert call("compute_descriptive_statistics", data="people.vote")["categories"] == {"yes": 5, "no": 3}
    by_sex = call("compute_descriptive_statistics", data="people.vote", group_by="sex")["groups"]
    assert by_sex["F"]["categories"] == {"yes": 3, "no": 1}


def test_lists_work_as_before(call: Callable[..., Any]) -> None:
    assert call("compute_descriptive_statistics", data=[1, 2, 3])["mean"] == 2
    assert call("compute_descriptive_statistics", data="[1, 2, 3]", y_data="")["mean"] == 2
    with pytest.raises(ValueError, match="group_by needs data from a dataset"):
        call("compute_descriptive_statistics", data=[1, 2, 3], group_by="sex")


def test_an_expression_with_a_column_names_the_tool(call: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match="compute_descriptive_statistics with data people.column"):
        call("evaluate_expression", expression="mean(people.weight)")


def test_slow_fits_take_fewer_rows(canvas: Canvas, call: Callable[..., Any]) -> None:
    rows = "\n".join(f"{row},{row % 7}" for row in range(300))
    canvas.drawable_manager.dataset_manager.create_dataset("waves", f"x,y\n{rows}")
    with pytest.raises(ValueError, match="at most 200 rows"):
        call("fit_regression", x_data="waves.x", y_data="waves.y", model_type="sinusoidal")


def test_samples_from_columns(call: Callable[..., Any]) -> None:
    women, men = {"data": "people.weight where sex = F"}, {"data": "people.weight where sex = M"}
    test = call("hypothesis_test", test_type="two_sample_t", sample1=women, sample2=men)
    lists = {"data": [55, 60, 62, 50]}, {"data": [80, 88, 77]}
    same = call("hypothesis_test", test_type="two_sample_t", sample1=lists[0], sample2=lists[1])
    assert test["p_value"] == same["p_value"]
    assert test["source"] == {"sample1": "people.weight where sex = F", "sample2": "people.weight where sex = M"}
    interval = call("confidence_interval", interval_type="t", sample1={"data": "people.weight"})
    assert interval["source"] == "people.weight"


def test_paired_samples_keep_their_pairs(call: Callable[..., Any]) -> None:
    both = {"sample1": {"data": "people.height_cm"}, "sample2": {"data": "people.weight"}}
    assert call("hypothesis_test", test_type="paired_t", **both)["rows_left_out"] == "1 without a value"
    with pytest.raises(ValueError, match="different rows"):
        call(
            "hypothesis_test",
            test_type="paired_t",
            sample1={"data": "people.weight where sex = F"},
            sample2={"data": "people.weight where sex = M"},
        )
    with pytest.raises(ValueError, match="two columns"):
        call("hypothesis_test", test_type="paired_t", sample1={"data": "people.weight"}, sample2={"data": [1, 2]})


def test_goodness_of_fit_counts_a_column(call: Callable[..., Any]) -> None:
    fair = call("chi_squared_test", test_type="goodness_of_fit", observed="count(rolls.face)")
    assert (fair["categories"], fair["observed"]) == (["1", "2", "3", "5", "6"], [2, 1, 3, 1, 1])
    faces = [{"category": str(face), "value": 1 / 6} for face in (6, 5, 4, 3, 2, 1)]
    named = call("chi_squared_test", test_type="goodness_of_fit", observed="count(rolls.face)", expected=faces)
    assert (named["categories"], named["observed"], named["df"]) == (list("654321"), [1, 1, 0, 3, 1, 2], 5)
    votes = call("chi_squared_test", test_type="goodness_of_fit", observed="people.vote")
    assert votes["observed"] == [5, 3]
    with pytest.raises(ValueError, match="which category"):
        call("chi_squared_test", test_type="goodness_of_fit", observed="people.vote", expected=[0.5, 0.5])
    with pytest.raises(ValueError, match="no value for 'no'"):
        one = [{"category": "yes", "value": 1}]
        call("chi_squared_test", test_type="goodness_of_fit", observed="people.vote", expected=one)


def test_goodness_of_fit_takes_a_column_of_counts(canvas: Canvas, call: Callable[..., Any]) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset("dice", "face,frequency,fair\n1,20,30\n2,40,30\n3,30,30")
    result = call("chi_squared_test", test_type="goodness_of_fit", observed="dice.frequency", expected="dice.fair")
    assert (result["observed"], result["df"]) == ([20, 40, 30], 2)
    assert "count(dataset.column)" in result["how_read"]


def test_independence_counts_the_pairs(call: Callable[..., Any]) -> None:
    result = call("chi_squared_test", test_type="independence", table="people.sex by people.vote")
    assert (result["rows"], result["columns"], result["table"]) == (["F", "M"], ["yes", "no"], [[3, 1], [2, 2]])
    tall = call("chi_squared_test", test_type="independence", table="people.sex by people.vote where height_cm >= 165")
    assert tall["table"] == [[1, 1], [2, 2]]
    with pytest.raises(ValueError, match="independence takes table"):
        call("chi_squared_test", test_type="independence", observed="people.sex")


# ----------------------------------------------------------------------
# Plots and fits
# ----------------------------------------------------------------------
def test_a_fit_draws_one_scatter_plot(canvas: Canvas, call: Callable[..., Any]) -> None:
    scatter = call("plot_scatter", x_data="people.height_cm", y_data="people.weight")
    fit = call("fit_regression", x_data="people.height_cm", y_data="people.weight", model_type="linear")
    assert (fit["scatter_plot_name"], fit["rows_left_out"]) == (scatter["plot_name"], "1 without a value")
    assert not canvas.drawable_manager.drawables.Points
    women = "people.height_cm where sex = F", "people.weight where sex = F"
    second = call("fit_regression", x_data=women[0], y_data=women[1], model_type="linear", show_points=True)
    assert second["scatter_plot_name"] == "people_data"
    third = call("fit_regression", x_data="people.row", y_data="people.weight", model_type="linear", show_points=False)
    assert "scatter_plot_name" not in third
    canvas.undo()
    canvas.undo()
    assert len(canvas.get_drawables_by_class_name("ScatterPlot")) == 1


@pytest.mark.parametrize(
    ("other", "problem"),
    [
        ("people.weight where sex = F", "different rows"),
        ("rolls.face", "different datasets"),
        ([1, 2, 3], "is a list"),
        ("people.vote", "holds text"),
    ],
)
def test_pairs_come_from_the_same_rows(call: Callable[..., Any], other: Any, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        call("plot_scatter", x_data="people.height_cm", y_data=other)


def test_bars_from_columns(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_bars", values="people.weight", labels_below="people.name", name="w")
    bars = canvas.get_drawables_by_class_name("BarsPlot")[0]
    assert (bars.values[2:4], bars.labels_below[2:4]) == ([80, 62], ["Cid", "Eve"])
    call("plot_bars", values="count(people.vote)")
    assert canvas.get_drawables_by_class_name("BarsPlot")[1].labels_below == ["yes", "no"]
    with pytest.raises(ValueError, match="labels_below is needed"):
        call("plot_bars", values="people.weight")


# ----------------------------------------------------------------------
# Out of date
# ----------------------------------------------------------------------
def test_an_edit_names_what_is_out_of_date(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data="people.weight where sex = F", name="women")
    call("plot_box", data="people.height_cm", name="tall")
    call("fit_regression", x_data="people.height_cm", y_data="people.weight", model_type="linear", show_points=False)
    first = call("update_dataset", name="people", set_cells=[{"row": 3, "column": "weight", "value": 81}])
    assert first["plots_and_fits_out_of_date"] == ["linear_fit"]
    second = call("update_dataset", name="people", set_cells=[{"row": 1, "column": "weight", "value": 56}])
    assert second["plots_and_fits_out_of_date"] == ["linear_fit", "women"]
    prompt = _prompt(canvas)
    assert "from people.weight where sex = F, out of date" in prompt
    assert "from people.Height (cm)\n" in prompt + "\n"
    back = call("update_dataset", name="people", set_cells=[{"row": 1, "column": "weight", "value": 55}])
    assert back["plots_and_fits_out_of_date"] == ["linear_fit"]


def test_new_names_keep_the_source(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data='people.weight where sex = F and "Height (cm)" > 150', name="women")
    renames = [
        {"column": "weight", "new_name": "mass"},
        {"column": "sex", "new_name": "gender"},
        {"column": "Height (cm)", "new_name": "height"},
    ]
    answer = call("update_dataset", name="people", new_name="crew", rename_columns=renames)
    assert "plots_and_fits_out_of_date" not in answer
    assert "from crew.mass where gender = F and height > 150" in _prompt(canvas)
    canvas.undo()
    assert "from people.weight where sex = F and Height (cm) > 150" in _prompt(canvas)


def test_the_source_is_saved_and_copied(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data="people.weight", name="weights")
    call("plot_bars", values="count(people.vote)", name="votes")
    call("fit_regression", x_data="people.height_cm", y_data="people.weight", model_type="linear")
    state = json.loads(json.dumps(canvas.get_canvas_state()))
    other = Canvas(500, 500, draw_enabled=False)
    CanvasRestorer(other).restore(state)
    assert _prompt(other).split("\n")[1:] == _prompt(canvas).split("\n")[1:]  # all but the view
    other.drawable_manager.dataset_manager.update_dataset("people", delete_rows=[1])
    assert _prompt(other).count("out of date") == 4


def test_the_source_goes_with_the_dataset(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data="people.weight", name="weights")
    canvas.drawable_manager.dataset_manager.delete_dataset("people")
    assert "people" not in _prompt(canvas)
    assert canvas.get_drawables_by_class_name("HistogramPlot")


# ----------------------------------------------------------------------
# Found by review
# ----------------------------------------------------------------------
def _add(canvas: Canvas, name: str, table: str) -> None:
    canvas.drawable_manager.dataset_manager.create_dataset(name, table)


def test_categories_stand_in_the_order_of_their_numbers(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "stars", "stars\n4.5\n3\n10\n3.5\n3")
    call("plot_bars", values="count(stars.stars)", labels_below=[])
    (bars,) = canvas.drawable_manager.drawables.get_by_class_name("BarsPlot")
    assert (bars.labels_below, bars.values) == (["3", "3.5", "4.5", "10"], [2.0, 1.0, 1.0, 1.0])


def test_missing_words_beside_a_row_of_units(canvas: Canvas, call: Callable[..., Any]) -> None:
    rows = "cm,kg,\n160,55,F\nn/a,60,F\n170,n/a,F\n175,80,F\n180,90,M\n185,95,M"
    _add(canvas, "units", f"height,weight,sex\n{rows}")
    answer = call("compute_descriptive_statistics", data="units.height", y_data="units.weight", group_by="sex")
    assert answer["groups"]["F"]["count"] == 2
    assert answer["rows_left_out"] == "3 without a value"


def test_a_mistyped_cell_is_named_for_its_group(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "typo", "x,g\n1,a\n2,a\nn/a,a\n3,b\n12o,b\n5,b\n6,b")
    groups = call("compute_descriptive_statistics", data="typo.x", group_by="g")["groups"]
    assert groups["a"]["mean"] == 1.5
    assert "'12o' in row 5" in groups["b"]["note"]


def test_pairs_are_counted_with_one_way_of_writing_numbers(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "codes", "sex,ans\nF,05\nF,5.0\nM,5.0\nM,5.0\nM,7\nF,7")
    answer = call("chi_squared_test", test_type="independence", table="codes.sex by codes.ans")
    assert sum(map(sum, answer["table"])) == 6


def test_a_condition_that_leaves_numbers_makes_them_counts(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "freq", "face,freq\n1,20\n2,40\n3,30\ntotal,90 rolls")
    answer = call("chi_squared_test", test_type="goodness_of_fit", observed="freq.freq where face != total")
    assert answer["observed"] == [20, 40, 30]


@pytest.mark.parametrize("text", ["s.x^2", "s.x - 2", "s.x-2", "s.x*2 where x > 0"])
def test_arithmetic_is_no_column_name(canvas: Canvas, call: Callable[..., Any], text: str) -> None:
    _add(canvas, "s", "x,x2\n1,10\n2,20")
    with pytest.raises(ValueError, match="compute_column"):
        call("compute_descriptive_statistics", data=text)


def test_two_measured_columns_are_pointed_to_correlation(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "line", "x,y\n" + "\n".join(f"{x},{2 * x}" for x in range(8)))
    answer = call("chi_squared_test", test_type="independence", table="line.x by line.y")
    assert "fit_regression" in answer["how_read"]


def test_a_rename_with_another_edit_keeps_the_source(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data="people.weight where sex = M", name="men")
    rename = [{"column": "weight", "new_name": "weight_kg"}, {"column": "sex", "new_name": "group"}]
    answer = call("update_dataset", name="people", rename_columns=rename, delete_rows=[2], delete_columns=["name"])
    assert "plots_and_fits_out_of_date" not in answer
    (plot,) = canvas.drawable_manager.drawables.get_by_class_name("HistogramPlot")
    assert plot.source.references == {"data": "people.weight_kg where group = M"}


def test_a_curve_drawn_anew_or_moved_is_no_fit(canvas: Canvas, call: Callable[..., Any]) -> None:
    managers = canvas.drawable_manager
    for change in (
        lambda name: managers.function_manager.draw_function("sin(x)", name),
        lambda name: call("translate_object", name=name, x_offset=1, y_offset=0),
    ):
        name = call("fit_regression", x_data="people.Height (cm)", y_data="people.weight", model_type="linear")[
            "function_name"
        ]
        assert "fitted to" in _prompt(canvas)
        change(name)
        assert "fitted to" not in _prompt(canvas)
        canvas.drawable_manager.function_manager.delete_function(name)


@pytest.mark.parametrize(
    "before, after",
    [("12,5\n13,6", "31,5\n13,6"), ("ab,5\n13,6", "ca,5\n13,6"), ("a,1\nb,2\nc,3", "a,2\nb,0\nc,4")],
)
def test_small_changes_are_seen(canvas: Canvas, call: Callable[..., Any], before: str, after: str) -> None:
    _add(canvas, "d", f"label,value\n{before}")
    call("plot_bars", values="d.value", labels_below="d.label", name="bars")
    manager = canvas.drawable_manager.dataset_manager
    edited = manager.replace(manager.require_dataset("d"), read_table(f"label,value\n{after}").table)
    assert manager.out_of_date(edited) == ["bars"]


def test_a_dataset_put_in_place_of_another_keeps_its_plots(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "people_2", PEOPLE)
    call("plot_histogram", data="people_2.weight", name="h")
    manager = canvas.drawable_manager.dataset_manager
    manager.put_in_place_of(manager.require_dataset("people_2"), manager.require_dataset("people"))
    answer = call("update_dataset", name="people", delete_rows=[1])
    assert answer["plots_and_fits_out_of_date"] == ["h"]


def test_a_point_with_the_name_of_a_dataset_is_read(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "A", "x,z\n1,2\n3,4")
    with pytest.raises(ValueError, match="compute_descriptive_statistics"):
        call("evaluate_expression", expression="A.x + 1")
    canvas.drawable_manager.point_manager.create_point(4, 5, "A")
    call("evaluate_expression", expression="A.x + 1")
    with pytest.raises(ValueError, match="compute_descriptive_statistics"):
        call("evaluate_expression", expression="mean(A.z)")


def test_missing_words_in_conditions_on_numbers(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "dump", "x,y\n1,2\nnull,3\n5,7")
    for sign, word, rows in (("!=", "null", 2), ("=", "null", 1), ("!=", "n/a", 2)):
        assert call("read_dataset", name="dump", where=f"x {sign} {word}")["rows_that_fit"] == rows


def test_equal_shares_name_the_values_that_came(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "loaded", "face\n" + "\n".join(str(face) for face in (1, 2, 3, 4, 5) for _ in range(12)))
    answer = call("chi_squared_test", test_type="goodness_of_fit", observed="count(loaded.face)")
    assert "5 values that came" in answer["how_read"]
    expected = [{"category": face, "value": 10} for face in range(1, 7)]
    answer = call("chi_squared_test", test_type="goodness_of_fit", observed="count(loaded.face)", expected=expected)
    assert answer["statistic"] == pytest.approx(12)
    assert "equal shares" not in answer.get("how_read", "")


def test_a_table_that_holds_counts_already_is_noticed(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "long", "sex,vote,people\nF,yes,10\nF,no,20\nM,yes,30\nM,no,5")
    _add(canvas, "wide", "group,yes,no\nA,10,20\nB,30,5\nC,12,14")
    for table in ("long.sex by long.vote", "wide.yes by wide.no"):
        answer = call("chi_squared_test", test_type="independence", table=table)
        assert "holds the counts" in answer["how_read"]
    answer = call("chi_squared_test", test_type="goodness_of_fit", observed="wide.group")
    assert "holds the counts" in answer["how_read"]


def test_a_rename_is_followed_while_no_row_fits(canvas: Canvas, call: Callable[..., Any]) -> None:
    call("plot_histogram", data="people.weight where name = Ann", name="h")
    call("update_dataset", name="people", set_cells=[{"row": 1, "column": "name", "value": "Anna"}])
    call("update_dataset", name="people", new_name="crew")
    answer = call("update_dataset", name="crew", set_cells=[{"row": 1, "column": "name", "value": "Ann"}])
    assert "plots_and_fits_out_of_date" not in answer


def test_a_point_that_may_group_thousands_is_asked_about(canvas: Canvas, call: Callable[..., Any]) -> None:
    _add(canvas, "cities", "city;people;area\nA;286.598;1,5\nB;50.123;2,5\nC;9.500;3,25\nD;271.692;4,75")
    with pytest.raises(ValueError, match="50000 or 50,000"):
        call("compute_descriptive_statistics", data="cities.people where people > 50.000")
    assert call("compute_descriptive_statistics", data="cities.people where people > 50000")["count"] == 3


def test_a_grid_of_categories_with_a_column_of_counts_is_noticed(canvas: Canvas, call: Callable[..., Any]) -> None:
    rows = [f"{a},{b},{c},{n}" for n, (a, b, c) in enumerate(((a, b, c) for a in "123" for b in "FM" for c in "yn"), 5)]
    _add(canvas, "ship", "class,sex,survived,freq\n" + "\n".join(rows))
    answer = call("chi_squared_test", test_type="independence", table="ship.class by ship.survived")
    assert "holds the counts" in answer["how_read"]


def test_errors_name_the_way_on(canvas: Canvas, call: Callable[..., Any]) -> None:
    with pytest.raises(ValueError, match=r"count\(people.vote\).*people.row"):
        call("plot_scatter", x_data="people.vote", y_data="people.weight")
    call("plot_scatter", x_data="people.row", y_data="people.weight")
    with pytest.raises(ValueError, match="for plot_bars"):
        call("plot_histogram", data="count(people.vote)")
    expected = [{"category": "a", "value": 0.5}]
    with pytest.raises(ValueError, match="in the order of its rows"):
        call("chi_squared_test", test_type="goodness_of_fit", observed="people.weight", expected=expected)


def test_a_column_has_a_sum(call: Callable[..., Any]) -> None:
    groups = call("compute_descriptive_statistics", data="people.weight", group_by="sex")["groups"]
    assert (groups["F"]["sum"], groups["M"]["sum"]) == (227, 245)
