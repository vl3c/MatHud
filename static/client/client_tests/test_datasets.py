"""Datasets in the browser: what depends on Brython (texts, numbers, JSON) and on the app's own loading.

server_tests/test_data_tables.py and test_datasets.py cover the rules themselves.
"""

from __future__ import annotations

import json
import time
import unittest

from chat.prompt_canvas_state import with_dataset_summaries
from tools.function_registry import FunctionRegistry
from utils.data.table_text import read_table
from view.canvas import Canvas
from workspace.workspace_manager import WorkspaceManager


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
