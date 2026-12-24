"""Datasets in the browser: what depends on Brython (texts, numbers, JSON) and on the app's own loading.

server_tests/test_data_tables.py and test_datasets.py cover the rules themselves.
"""

from __future__ import annotations

import json
import time
import unittest

from chat.prompt_canvas_state import with_dataset_summaries
from tools.function_registry import FunctionRegistry
from utils.data.column_reference import read_reference
from utils.data.table_text import read_table
from view.canvas import Canvas
from workspace.restore.canvas_restorer import CanvasRestorer
from workspace.workspace_manager import WorkspaceManager

PEOPLE = "name,sex,Height (cm),weight,vote\nAnn,F,160,55,yes\nBea,F,165,60.5,no\nCid,M,180,80,yes\nDan,M,175,,no"


class TestDatasetColumnsInTools(unittest.TestCase):
    """server_tests/test_dataset_tools.py covers the rules; here is what Brython could read differently."""

    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.tools = FunctionRegistry.get_available_functions(self.canvas, WorkspaceManager(self.canvas))
        self.tools["create_dataset"](name="people", table=PEOPLE)

    def test_references(self) -> None:
        tables = {"people": self.canvas.drawable_manager.dataset_manager.require_dataset("people").table}
        for text, rows in (
            ("people.weight", 4),
            ('"People.Weight"', 4),
            ("people.height_cm where sex = F", 2),
            ('people."Height (cm)" where people.sex = F and people.weight > 55', 1),
            ("count(people.Height (cm)) where row <= 3", 3),
            ("count(people.vote where sex = M)", 2),
        ):
            reference = read_reference(text, tables)
            self.assertEqual(len(reference.rows), rows, text)
            self.assertEqual(read_reference(reference.text, tables).rows, reference.rows, text)

    def test_statistics(self) -> None:
        groups = self.tools["compute_descriptive_statistics"](data="people.weight", y_data=None, group_by="sex")
        self.assertEqual([figures["count"] for figures in groups["groups"].values()], [2, 1])
        self.assertEqual(groups["rows_left_out"], "1 without a value")
        table = self.tools["chi_squared_test"](test_type="independence", table="people.sex by people.vote")
        self.assertEqual(table["table"], [[1, 1], [1, 1]])
        samples = {"sample1": {"data": "people.height_cm where sex = F"}, "sample2": {"data": [180, 175]}}
        self.assertIn("p_value", self.tools["hypothesis_test"](test_type="two_sample_t", **samples))

    def test_categories_that_are_numbers_keep_their_order(self) -> None:
        """Brython's dicts put the keys "4", "5", "6" first, in that order."""
        rolls = [face for face, count in ((6, 10), (5, 8), (4, 6), (3, 4), (2, 2), (1, 2)) for _ in range(count)]
        self.tools["create_dataset"](name="rolls", table="face\n" + "\n".join(map(str, rolls)))
        shares = {6: 0.3, 5: 0.25, 4: 0.2, 3: 0.1, 2: 0.1, 1: 0.05}
        expected = [{"category": str(face), "value": shares[face]} for face in (6, 5, 4, 3, 2, 1)]
        answer = self.tools["chi_squared_test"](
            test_type="goodness_of_fit", observed="count(rolls.face)", expected=expected
        )
        self.assertEqual(answer["observed"], [10, 8, 6, 4, 2, 2])
        self.assertEqual(answer["categories"], ["6", "5", "4", "3", "2", "1"])
        self.assertTrue(answer["p_value"] > 0.9)
        self.tools["create_dataset"](name="stars", table="stars\n4.5\n3\n10\n3.5\n3")
        self.tools["plot_bars"](name="ratings", values="count(stars.stars)", labels_below=None)
        (bars,) = self.canvas.drawable_manager.drawables.get_by_class_name("BarsPlot")
        self.assertEqual(bars.labels_below, ["3", "3.5", "4.5", "10"])

    def test_plots_and_fits_keep_their_source(self) -> None:
        columns = {"x_data": "people.height_cm", "y_data": "people.weight"}
        fit = self.tools["fit_regression"](model_type="linear", **columns)
        self.assertEqual(fit["scatter_plot_name"], "people_data")
        self.tools["plot_bars"](name="votes", values="count(people.vote)", labels_below=None)
        self.tools["plot_histogram"](data="people.weight where sex = F", name="women")
        state = json.loads(json.dumps(self.canvas.get_canvas_state()))
        other = Canvas(500, 500, draw_enabled=False)
        CanvasRestorer(other).restore(state)
        manager = other.drawable_manager.dataset_manager
        self.assertEqual(manager.out_of_date(manager.require_dataset("people")), [])
        cell = {"row": 1, "column": "weight", "value": 56}
        answer = manager.update_dataset("people", new_name="crew", set_cells=[cell])
        self.assertEqual(sorted(answer["plots_and_fits_out_of_date"]), ["linear_fit", "people_data", "women"])


class TestDatasets(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.workspaces = WorkspaceManager(self.canvas)
        self.tools = FunctionRegistry.get_available_functions(self.canvas, self.workspaces)
        self.tools["create_dataset"](name="heights", table="name,sex,height\nAnn,F,170\nBob,M,1.8e2\nCid,M,")

    def _rows(self) -> list:
        return list(self.canvas.drawable_manager.dataset_manager.require_dataset("heights").table.rows())

    def test_tools(self) -> None:
        read = self.tools["read_dataset"](name="heights", columns=None, where="sex = M", start_row=None, row_count=None)
        self.assertEqual(read["rows"], [[2, "Bob", "M", 180], [3, "Cid", "M", None]])
        computed = self.tools["compute_column"](dataset="heights", column="z", expression="height - mean(height)")
        self.assertEqual(computed["first_values"], [-5, 5, None])
        self.tools["update_dataset"](
            name="heights",
            new_name=None,
            set_cells=[{"row": 3, "column": "height", "value": 1.75}],
            add_rows=None,
            delete_rows=[1],
            delete_where=None,
            rename_columns=None,
            delete_columns=["z"],
        )
        self.assertEqual(self._rows(), [["Bob", "M", "1.8e2"], ["Cid", "M", "1.75"]])
        self.canvas.undo()
        self.canvas.undo()
        self.assertEqual(len(self._rows()), 3)

    def test_reads_numbers_as_python_does(self) -> None:
        text = "a;b\n1.234,5;12o\n\u22123;45%\n1e3;x"
        table = read_table(text).table
        self.assertEqual(table.columns[0].numbers(","), (1234.5, -3.0, 1000.0))
        self.assertIsNone(table.columns[1].numbers(","))
        quoted = read_table('a,b\n"x, ""y""",3\n"two\nlines",4').table
        self.assertEqual(quoted.rows(), [['x, "y"', "3"], ["two lines", "4"]])

    def test_reads_texts_that_begin_like_numbers(self) -> None:
        """Brython's float raises TypeError for them."""
        created = self.tools["create_dataset"](
            name="visits", table="day,phone,crp\n2024-01-05,555-1234,5.2\n2024-01-06,1.2.3,-\n2024-01-07,-,7.1"
        )
        self.assertEqual([column["kind"] for column in created["columns"]], ["text", "text", "number"])
        read = self.tools["read_dataset"](
            name="visits", columns=["crp"], where="day >= 2024-01-06", start_row=None, row_count=None
        )
        self.assertEqual(read["rows"], [[2, None], [3, 7.1]])

    def test_long_whole_numbers_keep_their_digits(self) -> None:
        self.tools["create_dataset"](name="ids", table="id\n1960523123456")
        self.tools["compute_column"](dataset="ids", column="next", expression="id + 1")
        table = self.canvas.drawable_manager.dataset_manager.require_dataset("ids").table
        self.assertEqual(table.rows(), [["1960523123456", "1960523123457"]])
        self.tools["compute_column"](dataset="ids", column="f", expression="factorial(row + 3)")
        self.assertEqual(self.canvas.drawable_manager.dataset_manager.require_dataset("ids").table.value(0, 2), 24)

    def test_clear_canvas_keeps_the_data_and_the_model_sees_figures(self) -> None:
        self.canvas.create_point(1, 2)
        self.tools["clear_canvas"]()
        self.assertEqual([drawable.name for drawable in self.canvas.get_drawables()], ["heights"])
        answer = self.tools["get_current_canvas_state"](drawable_types=["datasets"])
        dataset = json.loads(json.dumps(answer))["value"]["Datasets"][0]
        self.assertNotIn("table", dataset["args"])
        self.assertEqual(dataset["args"]["summary"]["columns"][2]["mean"], 175)

    def test_a_large_table_is_quick(self) -> None:
        """An edit and a prompt read one column again, not the whole table."""
        rows = "\n".join(",".join([str(row * column) for column in range(10)]) for row in range(3000))
        self.tools["create_dataset"](name="large", table=rows)
        manager = self.canvas.drawable_manager.dataset_manager
        with_dataset_summaries(self.canvas.get_canvas_state(), manager.datasets)
        start = time.time()
        edited = manager.require_dataset("large").table.with_cells({(5, 3): "1"})
        manager.replace(manager.require_dataset("large"), edited)
        with_dataset_summaries(self.canvas.get_canvas_state(), manager.datasets)
        self.assertLess(time.time() - start, 2.0)
