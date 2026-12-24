"""The Data tab (table, edits, names) and how files and pasted tables become datasets.

The panel is built in an element of its own, so the tests never touch the page's own Data tab.
"""

from __future__ import annotations

import unittest
from typing import Any, Callable, Dict, List, Sequence, Tuple

from browser import document, html, window

from chat.data_intake import BUSY, DataIntake, decoded
from chat.image_attachment_manager import ImageAttachmentManager
from utils.data.column_values import read_columns
from utils.data.table_text import read_table
from view.canvas import Canvas
from view.data_grid import HEAD_HEIGHT, ROW_HEIGHT
from view.data_panel import LOCKED, DataPanel

PEOPLE = "name,sex,height\nAnn,F,170\nBob,M,180\nCid,M,175.5"


class _Event:
    """A DOM event as the handlers read it."""

    def __init__(self, target: Any = None, key: str = "", text: str = "", is_shifted: bool = False) -> None:
        self.target = target
        self.key = key
        self.shiftKey = is_shifted
        self.isComposing = False
        self.clipboardData = self
        self.was_prevented = False
        self._text = text

    def getData(self, _kind: str) -> str:
        return self._text

    def preventDefault(self) -> None:
        self.was_prevented = True

    def stopPropagation(self) -> None:
        pass


class _DataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.manager = self.canvas.drawable_manager.dataset_manager
        self.is_locked = False

    def _add(self, name: str = "people", text: str = PEOPLE) -> Any:
        return self.manager.add(name, read_table(text).table)

    def _rows(self, name: str = "people") -> List[List[str]]:
        return list(self.manager.require_dataset(name).table.rows())


class TestDataPanel(_DataTest):
    def setUp(self) -> None:
        super().setUp()
        self.element = html.DIV(
            style="position:fixed; left:0; top:0; width:400px; height:300px; display:flex; flex-direction:column"
        )
        document.body <= self.element
        self.counts: List[int] = []
        self.panel = DataPanel(self.manager, self.canvas, lambda: self.is_locked, self.element, self.counts.append)
        self.panel.attach()

    def tearDown(self) -> None:
        if self.panel.is_large:
            self.panel.toggle_large()  # it listens on the page for Escape
        self.element.remove()

    def _open(self, text: str = PEOPLE) -> None:
        self._add(text=text)
        self.panel.refresh()

    def _shown(self, selector: str) -> List[str]:
        return [str(found.text) for found in self.element.select(selector)]

    def _note(self) -> str:
        return self._shown(".data-note")[0]

    def _type(self, place: Tuple[int, int], text: str, key: str = "Enter") -> None:
        self.panel.grid.edit(place)
        self._type_on(text, key)

    def _type_on(self, text: str, key: str) -> None:
        self.element.select_one(".data-editor").value = text
        self.panel.grid._on_editor_key(_Event(key=key))

    def test_shows_the_datasets_and_follows_the_canvas(self) -> None:
        self.assertEqual(self.element.select_one(".data-empty").style.display, "block")
        self._open()
        self.assertEqual(self._shown(".data-heading-text"), ["name", "sex", "height"])
        self.assertIn("175.5", self._shown(".data-cell"))
        self._add("other", "a,b\n1,2")
        self.panel.refresh()
        self.assertEqual(self._shown(".data-name"), ["people", "other"])
        self.assertEqual(self._shown(".data-heading-text"), ["a", "b"], "one that has just come is shown")
        self.panel.choose("people")
        self.canvas.undo()
        self.panel.refresh()
        self.assertEqual(self._shown(".data-name"), ["people"])
        self.assertEqual(self.counts, [0, 1, 2, 1])
        self.canvas.clear()
        self.panel.refresh()
        self.assertEqual(self.element.select_one(".data-grid").style.display, "none")

    def test_shows_cells_as_text(self) -> None:
        self._open("a,b\n<img src=x onerror=alert(1)>,1\n<b>x</b>,2")
        self.assertEqual(len(self.element.select("img")) + len(self.element.select("b")), 0)
        self.assertIn("<b>x</b>", self._shown(".data-cell"))

    def test_builds_only_the_rows_in_sight(self) -> None:
        self._open("i,j\n" + "\n".join([f"{row},{row * row}" for row in range(3000)]))
        self.assertLess(len(self.element.select(".data-row")), 40)
        grid = self.element.select_one(".data-grid")
        grid.scrollTop = 2000 * ROW_HEIGHT
        self.panel.grid._fill_rows()
        row = self.element.select_one('.data-row[data-row="2003"]')
        self.assertEqual([cell.text for cell in row.select(".data-cell")], ["2003", str(2003 * 2003)])
        self.assertEqual(row.style.top, f"{HEAD_HEIGHT + 2003 * ROW_HEIGHT}px")
        self.panel.grid.edit((2999, 1))
        self.assertIsNotNone(self.element.select_one('.data-row[data-row="2999"]'))

    def test_typing_changes_a_cell_as_one_undo_step(self) -> None:
        self._open()
        self._type((0, 2), "171")
        self.assertEqual(self._rows()[0], ["Ann", "F", "171"])
        self.assertEqual(self.panel.grid._editing, (1, 2), "Enter goes down")
        self._type_on("182", "Tab")
        self.assertEqual(self.panel.grid._editing, (2, 0), "Tab goes on in the next row")
        self._type_on("Zed", "Escape")
        self.assertFalse(self.panel.grid.is_editing)
        self.assertEqual(self._rows()[1:], [["Bob", "M", "182"], ["Cid", "M", "175.5"]])
        self.panel.undo()
        self.panel.undo()
        self.assertEqual(self._rows()[0], ["Ann", "F", "170"])

    def test_leaving_the_field_keeps_what_was_typed(self) -> None:
        self._open()
        self.panel.grid.edit((0, 0))
        self.element.select_one(".data-editor").value = "Anna"
        self.panel.grid._on_editor_blur(_Event())  # another window came to the front
        self.assertTrue(self.panel.grid.is_editing)
        self.element.select_one(".data-editor").blur()
        self.panel.grid._on_editor_blur(_Event())  # a page in the background gets no blur event of its own
        self.assertEqual(self._rows()[0][0], "Anna")
        self.assertIsNone(self.element.select_one(".data-editor"))

    def test_the_empty_row_becomes_a_row_when_typed_into(self) -> None:
        self._open()
        self._type((3, 0), "")
        self.assertEqual(len(self._rows()), 3)
        self._type((3, 1), "F")
        self.assertEqual(self._rows()[3], ["", "F", ""])
        self.assertEqual(self.panel.grid._editing, (4, 1))

    def test_says_when_a_column_is_no_longer_numbers(self) -> None:
        self._open()
        self._type((0, 2), "17o")
        self.assertIn("'17o' in row 1", self._note())

    def test_columns(self) -> None:
        self._open()
        self._type((-1, 2), "height (cm)", "Tab")
        self._type((-1, 0), "sex")
        self.assertIn("Two columns cannot both be called 'sex'", self._note())
        self.assertTrue(self.panel.grid.is_editing, "the field stays open to be corrected")
        self.panel.grid.close_editor()
        self.assertTrue(self.panel.add_column())
        self.assertEqual(self._shown(".data-heading-text"), ["name", "sex", "height (cm)", "column_4"])
        self.panel.grid.edit((-1, 3))
        self.assertTrue(self.panel._delete_row.disabled)
        self.panel.delete_column()
        self.assertIn("Deleted column column_4", self._note())
        self.panel.grid.edit((0, 1))
        self.panel.delete_row()
        self.assertTrue(self.panel._delete_row.disabled, "no field is open")
        self.assertEqual(self._rows(), [["Bob", "M", "180"], ["Cid", "M", "175.5"]])

    def test_pastes_a_block_of_cells(self) -> None:
        self._open()
        self.panel.grid.edit((2, 1))
        event = _Event(text="F\t160\tx\r\nM\t190\ty\r\n")
        self.panel.grid._on_editor_paste(event)
        self.assertTrue(event.was_prevented)
        self.assertEqual(self._rows()[2:], [["Cid", "F", "160", "x"], ["", "M", "190", "y"]])
        self.panel.grid.edit((0, 0))
        single = _Event(text="Eve\n")
        self.panel.grid._on_editor_paste(single)
        self.assertFalse(single.was_prevented, "one cell goes into the field")

    def test_a_block_pasted_into_a_new_table_becomes_it(self) -> None:
        self.panel.add_empty()
        self.panel.grid._on_editor_paste(_Event(text="name\tage\theight\nAnn\t30\t170\nBob\t40\t180"))
        self.assertEqual(self._shown(".data-heading-text"), ["name", "age", "height"])
        self.assertEqual(self._rows("data"), [["Ann", "30", "170"], ["Bob", "40", "180"]])
        self.assertIn("the first line gave the column names", self._note())

    def test_a_typed_first_row_can_become_the_names(self) -> None:
        self.panel.add_empty()
        self._type_on("height", "Tab")
        self._type_on("weight", "Escape")
        self._type((0, 1), "weight")
        self.panel.grid.close_editor()
        self.panel.swap_first_row()
        self.assertEqual(self._shown(".data-heading-text"), ["height", "weight"])

    def test_a_new_table_writes_numbers_as_the_language_does(self) -> None:
        panel = DataPanel(self.manager, self.canvas, lambda: False, html.DIV(), comma_locale=True)
        panel.add_empty()
        self.assertTrue(panel.paste_text(0, 0, "1,234\t2,5\n2,345\t3,5"))
        self.assertEqual(self.manager.require_dataset("data").table.columns[0].numbers(","), (1.234, 2.345))

    def test_a_button_first_keeps_what_was_typed(self) -> None:
        self._open()
        self.panel.grid.edit((0, 0))
        self.element.select_one(".data-editor").value = "Anna"
        self.panel.set_decimal_comma(True)
        self.assertEqual(self._rows()[0][0], "Anna")
        self.panel.start_renaming()
        self.element.select_one(".data-name-field").value = "crowd"
        self.panel.grid.edit((1, 0))
        self.assertTrue(self.panel.grid.is_editing)
        self.assertEqual(self._shown(".data-name"), ["crowd"])
        self.element.select_one(".data-editor").value = "Bobby"
        self.panel.undo()
        self.assertEqual(self._rows("crowd")[1][0], "Bob", "undo takes back what is being typed")
        self.assertFalse(self.panel.grid.is_editing)

    def test_first_row_and_decimal_comma(self) -> None:
        self._open()
        self.panel.swap_first_row()
        self.assertEqual(self._rows()[0], ["name", "sex", "height"])
        self.panel.swap_first_row()
        self.assertEqual(self._shown(".data-heading-text"), ["name", "sex", "height"])
        self.assertEqual(len(self._rows()), 3)
        self.panel.set_decimal_comma(True)
        self.assertEqual(self.manager.require_dataset("people").table.decimal, ",")

    def test_new_table_rename_and_delete(self) -> None:
        self.panel.add_empty()
        self._type_on("1", "Tab")
        self._type_on("2", "Escape")
        self.assertEqual(self._rows("data"), [["1", ""]])
        self._open()
        self.panel.start_renaming()
        field = self.element.select_one(".data-name-field")
        field.value = "data"
        self.panel._on_name_key(_Event(key="Enter"))
        self.assertIn("already a dataset 'data'", self._note())
        field.value = "crowd"
        self.panel._on_name_key(_Event(key="Enter"))
        self.assertEqual(self._shown(".data-name"), ["data", "crowd"])
        self.assertEqual(self.panel.dataset.name, "crowd")
        self.panel.delete()
        self.assertEqual(self._shown(".data-name"), ["data"])
        self.panel.toggle_large()
        self.panel.delete()
        self.assertEqual(self._shown(".data-name"), [])
        self.assertEqual([self.panel._undo.style.display, self.panel._enlarge.style.display], ["", ""])
        self.panel.undo()
        self.assertEqual(self._shown(".data-name"), ["data"])

    def test_nothing_changes_while_the_ai_answers(self) -> None:
        self._open()
        self.panel.grid.edit((0, 0))
        self.is_locked = True
        self._type_on("Zed", "Enter")
        self.assertEqual(self._note(), LOCKED)
        self.panel.grid.close_editor()
        self.panel.grid.edit((0, 0))
        self.assertFalse(self.panel.grid.is_editing)
        for change in (self.panel.undo, self.panel.delete, self.panel.add_empty, self.panel.swap_first_row):
            change()
        self.panel.set_decimal_comma(True)
        self.assertEqual(self._rows()[0], ["Ann", "F", "170"])
        self.assertEqual(len(self.manager.datasets), 1)

    def test_an_edit_says_which_plots_are_out_of_date(self) -> None:
        self._open()
        references = {"data": "people.height"}
        columns = read_columns(references, {"people": self.panel.dataset.table})
        plots = self.canvas.drawable_manager.data_plot_manager
        plots.plot_histogram(**columns.values, name="heights", source=columns.source)
        self.panel.rename_column(2, "size")
        self.assertNotIn("still", self._note())
        self.panel.set_cell(0, 2, "177")
        self.panel.show_place((1, 0))
        self.panel.delete_row()
        self.assertIn("Deleted row 2", self._note())
        self.assertIn("heights still shows the data as they were", self._note())

    def test_clearing_the_drawing_leaves_the_tab_as_it_is(self) -> None:
        self._open()
        self._add("other", "a,b\n1,2")
        self.panel.refresh()
        self.panel.choose("people")
        self.canvas.draw_enabled = True
        try:
            self.canvas.clear_drawing()
        finally:
            self.canvas.draw_enabled = False
        self.assertEqual(self._shown(".data-name"), ["people", "other"])
        self.assertEqual(self.panel.dataset.name, "people")

    def test_a_table_pasted_on_a_heading_brings_its_names(self) -> None:
        self._open()
        self.panel.grid.edit((-1, 1))
        self.panel.grid._on_editor_paste(_Event(text="a\tb\tc\n1\t2\t3"))
        self.assertEqual(self._shown(".data-heading-text"), ["name", "a", "b", "c"])
        self.assertEqual(self._rows()[0], ["Ann", "1", "2", "3"])

    def test_undo_shows_the_table_it_changed(self) -> None:
        self._open()
        self._add("other", "a,b\n1,2")
        self.panel.refresh()
        self._type((0, 0), "5")
        self.panel.grid.close_editor()
        self.panel.choose("people")
        self.panel.undo()
        self.assertEqual(self.panel.dataset.name, "other")
        self.assertIn("other", self._note())

    def test_undo_says_when_it_undid_a_change_of_the_drawing(self) -> None:
        self._open()
        self.canvas.drawable_manager.point_manager.create_point(1, 2, name="A")
        self.panel.undo()
        self.assertIn("on the canvas", self._note())
        self.assertEqual(self._shown(".data-name"), ["people"])


class TestDataIntake(_DataTest):
    def setUp(self) -> None:
        super().setUp()
        self.box = html.INPUT(type="text")
        self.told: List[Tuple[str, Dict[str, Callable[[], None]]]] = []
        self.opened: List[str] = []
        self.is_data_shown = False
        self.intake = DataIntake(
            self.manager, self.box, lambda: self.is_locked, self._tell, self.opened.append, lambda: self.is_data_shown
        )

    def _tell(self, message: str, actions: Sequence[Tuple[str, Callable[[], None]]]) -> None:
        self.told.append((message, dict(actions)))

    def _paste(self, text: str) -> bool:
        event = _Event(target=self.box, text=text)
        self.intake._on_chat_paste(event)
        return event.was_prevented

    def _names(self) -> List[str]:
        return [dataset.name for dataset in self.manager.datasets]

    def test_a_pasted_table_becomes_a_dataset(self) -> None:
        self.assertTrue(self._paste(PEOPLE))
        self.assertEqual(self._names(), ["data"])
        message, actions = self.told[0]
        self.assertIn("3 rows, 3 columns", message)
        self.assertIn("the first line gave the column names", message)
        self.assertEqual(self.box.value, "")
        actions["Open table"]()
        self.assertEqual(self.opened, ["data"])

    def test_other_text_is_pasted_as_before(self) -> None:
        texts = ("170, 180", "a,b\n1,2", "Solve\n1. x+2=3\n2. y=4\n3. z=5", "a, b\nc, d\ne, f\ng, h", "", "x\n\n")
        for text in texts:
            self.assertFalse(self._paste(text), text)
        self.assertEqual(self._names(), [])

    def test_the_name_goes_where_the_cursor_is(self) -> None:
        document.body <= self.box
        try:
            self.box.value = "plot  please"
            self.box.setSelectionRange(5, 5)
            self._paste("1,2\n3,4\n5,6")
            self.assertEqual(self.box.value, "plot data please")
            self.told[0][1]["Keep as text"]()
            self.assertEqual(self.box.value, "plot 1,2 3,4 5,6 please")
            self.assertEqual(self._names(), [])
        finally:
            self.box.remove()

    def test_a_taken_name_can_be_replaced_in_one_step(self) -> None:
        self.intake.add_text(PEOPLE, "people", "people.csv")
        self.intake.add_text("name,sex\nEve,F", "people", "people.csv")
        self.assertEqual(self._names(), ["people", "people_2"])
        replace = self.told[1][1]["Replace people"]
        replace()
        self.assertEqual(self._names(), ["people"])
        self.assertEqual(self._rows(), [["Eve", "F"]])
        self.canvas.undo()
        self.assertEqual(self._names(), ["people", "people_2"])
        self.canvas.undo()
        replace()
        self.assertIn("changed or deleted", self.told[-1][0])
        self.assertEqual(self._names(), ["people"])

    def test_a_late_button_does_not_touch_another_dataset(self) -> None:
        self._paste(PEOPLE)
        self.manager.delete_dataset("data")
        self._add("data", "a,b\n1,2")
        self.told[0][1]["Keep as text"]()
        self.assertEqual(self._rows("data"), [["1", "2"]])
        self.manager.delete_dataset("data")
        self.told[0][1]["Open table"]()
        self.assertEqual(self.opened, [])

    def test_only_the_inserted_name_is_taken_back(self) -> None:
        self.box.value = "plot the data nicely"
        self._paste("1,2\n3,4\n5,6")
        self.told[0][1]["Keep as text"]()
        self.assertEqual(self.box.value, "plot the data nicely 1,2 3,4 5,6")

    def test_nothing_is_added_while_the_ai_answers(self) -> None:
        self.is_locked = True
        self.assertTrue(self._paste(PEOPLE))
        self.intake.add_text(PEOPLE, "people", "people.csv")
        self.assertEqual([message for message, _ in self.told], [BUSY, BUSY])
        self.assertEqual(self._names(), [])

    def test_the_data_tab_takes_any_table(self) -> None:
        event = _Event(target=document.body, text="a\tb\nc\td")
        self.intake._on_page_paste(event)
        self.assertEqual(self._names(), [])
        self.is_data_shown = True
        self.intake._on_page_paste(_Event(target=self.box, text="a\tb\nc\td"))
        self.assertEqual(self._names(), [], "a field takes its own paste")
        self.intake._on_page_paste(event)
        self.assertEqual(self._names(), ["data"])

    def test_says_why_a_file_is_not_taken(self) -> None:
        for name, size, reason in (
            ("a.xlsx", 9, "Save it as CSV"),
            ("a.pdf", 9, "not attached"),
            ("a.csv", 9**9, "large"),
        ):
            self.intake.add_files([_File(name, size)])
            self.assertIn(reason, self.told[-1][0])
        self.intake.add_text("", "empty", "empty.csv")
        self.assertIn("empty.csv was not added", self.told[-1][0])

    def test_encodings(self) -> None:
        def bytes_of(*numbers: int) -> Any:
            return window.Uint8Array.new(list(numbers))

        self.assertEqual(decoded(bytes_of(0xC8, 0x99, 0x61)), "șa")
        self.assertEqual(decoded(bytes_of(0xEF, 0xBB, 0xBF, 0x61)).lstrip("\ufeff"), "a")
        self.assertEqual(decoded(bytes_of(0xFF, 0xFE, 0x61, 0, 0x2C, 0)).lstrip("\ufeff"), "a,")
        self.assertEqual(decoded(bytes_of(0x61, 0, 0x2C, 0)), "a,")
        self.assertEqual(decoded(bytes_of(0x61, 0xE9)), "aé")
        self.assertEqual(decoded(bytes_of()), "")


class _File:
    def __init__(self, name: str, size: int = 9, kind: str = "") -> None:
        self.name = name
        self.size = size
        self.type = kind


class _Files(list):
    @property
    def length(self) -> int:
        return len(self)


class _FileInput:
    def __init__(self, *files: _File) -> None:
        self.files = _Files(files)
        self.value = "chosen"


class TestFilesOfBothKinds(unittest.TestCase):
    def test_tables_are_handed_on_before_images_are_counted(self) -> None:
        manager = ImageAttachmentManager()
        manager._images = ["data:image/png;base64,x"] * 5
        others: List[Any] = []
        manager.on_other_files = others.extend
        chosen = _FileInput(_File("a.png", kind="image/png"), _File("b.csv", kind="text/csv"), _File("c.tsv"))
        manager._on_files_selected(_Event(target=chosen))
        self.assertEqual([file.name for file in others], ["b.csv", "c.tsv"])
        self.assertEqual(chosen.value, "")
