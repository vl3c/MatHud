"""Explanation mode on real canvases: the canvas must be the same, pixel for pixel, whatever the mode does."""

from __future__ import annotations

import json
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple

from browser import document, html, window

from expressions import compiled_expression
from explanation.explanation import Explanation, Mark, Step
from explanation import stage as stage_module
from explanation.explanation_mode import DRAWING_CHANGED, ExplanationMode
from rendering.canvas2d_renderer import Canvas2DRenderer
from testing.scenario_hooks import explanation_status, run_explanation_command
from tools.function_registry import FunctionRegistry
from tools.process_function_calls import ProcessFunctionCalls
from view.canvas import Canvas
from view.parameter_panel import ParameterPanel
from workspace.workspace_manager import WorkspaceManager
from .test_saved_workspace_fixtures import FIXTURE_NAMES, _load_fixture

SIZE = 400
_TRIANGLE = {"vertices": [{"x": -4, "y": -2}, {"x": 5, "y": -2}, {"x": 1, "y": 5}], "name": "ABC"}
_PLACES = ("(3, 0)", "(0, 0)", "(0, 2)")
_DATA = [1, 2, 2, 3, 5, 8]

# What the saved workspaces do not hold: name -> tool calls
SCENES: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
    "locus": [
        ("create_circle", {"center_x": 0, "center_y": 0, "radius": 4, "name": "O"}),
        ("create_point_on_curve", {"curve_name": "O(4)", "parameter": 0.5, "name": "P"}),
        ("create_point", {"x": 7, "y": 1, "name": "Q"}),
        ("construct_midpoint", {"p1_name": "P", "p2_name": "Q", "name": "M"}),
        ("trace_locus", {"point_name": "M", "moving": "P"}),
    ],
    "implicit curves": [
        ("draw_implicit_curve", {"equation": "x^2/9 + y^2/4 = 1"}),
        ("draw_implicit_curve", {"equation": "y^2 = x^3 - 3*x + 1"}),
        ("shade_inequality", {"inequality": "x + y < 2"}),
    ],
    "data plots": [
        ("plot_histogram", {"data": _DATA, "bin_width": 1}),
        ("plot_box", {"data": _DATA, "y_position": -3}),
        ("plot_scatter", {"x_data": _DATA, "y_data": [3, 1, 4, 1, 5, 9]}),
        ("plot_bars", {"values": [3, 5, 2], "labels_below": ["a", "b", "c"], "x_start": -8}),
        ("plot_sequence", {"expression": "8/n", "start": 1, "end": 8}),
        ("plot_cobweb", {"function": "cos(x)", "x0": 1}),
        (
            "plot_distribution",
            {
                "representation": "discrete",
                "distribution_type": "binomial",
                "distribution_params": {"n": 6, "p": 0.4},
                "shade_bounds": {"left_bound": 2, "right_bound": 4},
            },
        ),
        (
            "plot_distribution",
            {"distribution_type": "normal", "distribution_params": {"mean": 0, "sigma": 1}},
        ),
    ],
    "sliders": [
        ("set_parameter", {"name": "a", "value": 1.5, "min": 0, "max": 4}),
        ("draw_function", {"function_string": "a*sin(x)", "name": "f"}),
        ("create_point", {"x": "a", "y": "a*sin(a)", "name": "P"}),
    ],
    "polar grid": [
        ("set_coordinate_system", {"mode": "polar"}),
        ("draw_polar_function", {"r_expression": "3*(1 + cos(theta))", "name": "r1"}),
    ],
}


class _ExplanationTestCase(unittest.TestCase):
    """A canvas that is really drawn, out of sight, and an explanation mode whose delayed checks the test runs."""

    def setUp(self) -> None:
        self.page = html.DIV()
        self.page.style.position = "fixed"
        self.page.style.left = "-2000px"
        self.page.style.width = self.page.style.height = f"{SIZE}px"
        document.body <= self.page
        renderer = Canvas2DRenderer("explanation-test-canvas", parent=self.page)
        self.canvas = Canvas(SIZE, SIZE, renderer=renderer)
        self.parameters = self.canvas.drawable_manager.parameter_manager
        self._previous_owner = self.parameters.claim_namespace()
        self.panel = ParameterPanel(self.parameters, self.canvas, element=html.DIV()).attach()
        self.workspace_manager = WorkspaceManager(self.canvas)
        self.functions = FunctionRegistry.get_available_functions(self.canvas, self.workspace_manager)
        self.due: List[Callable[[], None]] = []
        self.mode = ExplanationMode(
            self.canvas, self.panel, self.page, later=lambda callback, delay_ms: self.due.append(callback)
        )

    def tearDown(self) -> None:
        self.mode.close()
        self.parameters.release_namespace(self._previous_owner)
        self.page.remove()

    def run_tools(self, calls: List[Tuple[str, Dict[str, Any]]]) -> None:
        for name, args in calls:
            batch = [{"function_name": name, "arguments": dict(args)}]
            undoable = FunctionRegistry.get_undoable_functions()
            _, traced = ProcessFunctionCalls.get_results_traced(batch, self.functions, undoable, self.canvas)
            self.assertFalse(traced[0]["is_error"], f"{name}: {traced[0]['result']}")

    def run_due_checks(self) -> None:
        due, self.due = self.due, []
        for callback in due:
            callback()

    def pixels(self) -> str:
        return str(self.canvas.renderer.canvas_el.toDataURL())

    def everything(self) -> Dict[str, Any]:
        """All that an explanation must leave alone."""
        undo = self.canvas.undo_redo_manager
        mapper = self.canvas.coordinate_mapper
        names = self.canvas.drawable_manager.name_generator.point_generator.used_letters_from_names
        return {
            "state": json.dumps(self.canvas.get_canvas_state(), default=str),
            "undo and redo": (len(undo.undo_stack), len(undo.redo_stack)),
            "view": (mapper.scale_factor, mapper.offset.x, mapper.offset.y),
            "grid": self.canvas.coordinate_system_manager.get_state(),
            "names": json.dumps(names, default=str),
            "sliders": (self.slider_values(), compiled_expression.parameter_values()),
            "dependencies": self._dependencies(),
            "order": [id(drawable) for drawable in self.canvas.get_drawables()],
            "pixels": self.pixels(),
        }

    def _dependencies(self) -> Dict[int, List[int]]:
        children = self.canvas.drawable_manager.dependency_manager._children
        return {parent: sorted(those) for parent, those in children.items()}

    def assert_same(self, before: Dict[str, Any], when: str) -> None:
        after = self.everything()
        for key, value in before.items():
            self.assertTrue(value == after[key], f"{key} changed: {when}")

    def slider_values(self) -> Dict[str, float]:
        return {parameter.name: parameter.value for parameter in self.parameters.parameters}

    def names(self) -> List[str]:
        return [
            drawable.name
            for drawable in self.canvas.get_drawables()
            if drawable.name and drawable.get_class_name() not in ("Parameter", "Dataset", "Construction")
        ]

    def layer(self, which: str) -> Any:
        return self.page.querySelector(f"#explanation-{which}")

    def stage(self) -> Any:
        return self.page.querySelector("#explanation-stage")


class TestExplanationLeavesTheCanvasAlone(_ExplanationTestCase):
    def test_saved_workspaces(self) -> None:
        for name in FIXTURE_NAMES:
            fixture = _load_fixture(name)
            self.workspace_manager.restore_canvas_state(fixture["state"])
            self._explain_and_compare(name)

    def test_curves_plots_sliders_and_the_polar_grid(self) -> None:
        for name, calls in SCENES.items():
            self.mode.close()
            self.canvas.clear()
            self.run_tools(calls)
            self._explain_and_compare(name)

    def test_redo_is_still_there(self) -> None:
        self.run_tools([("create_polygon", _TRIANGLE), ("create_point", {"x": 3, "y": 3, "name": "D"})])
        self.canvas.undo()
        self._explain_and_compare("after undo")
        self.canvas.redo()
        self.assertIn("D", self.names())

    def test_zooming_right_after_closing(self) -> None:
        """While the wheel turns, a curve's last plot is stretched: it must be the canvas's, not the stage's."""
        self.run_tools(SCENES["implicit curves"] + [("create_point", {"x": 300, "y": 0, "name": "D"})])
        mapper = self.canvas.coordinate_mapper
        before = mapper.scale_factor
        curve = next(name for name in self.names() if name != "D")
        zoomed = []
        for is_explained in (False, True):
            self.canvas.draw(True)
            if is_explained:
                self.mode.open(Explanation("t", (Step(focus=(curve, "D")),)))
                self.assertNotEqual(self.mode._stage.mapper.offset.x, mapper.offset.x)
                self.mode.close()
            mapper.scale_factor, mapper.zoom_in_progress = before * 1.3, True
            self.canvas.draw(True)
            zoomed.append(self.pixels())
            mapper.scale_factor, mapper.zoom_in_progress = before, False
        self.assertTrue(zoomed[0] == zoomed[1], "the zoomed picture depends on the explanation before it")

    def _explain_and_compare(self, scene: str) -> None:
        self.canvas.draw()
        before = self.everything()
        names = self.names()
        chosen = names[:: max(1, len(names) // 4)]
        marks = (Mark("highlight", tuple(chosen), "these"), Mark("arrow", ("(1, 1)",)), Mark("angle", _PLACES))
        steps = [Step()] + [Step(focus=(name,)) for name in chosen] + [Step(hide=(names[-1],)), Step(marks=marks)]
        self.mode.open(Explanation(scene, tuple(steps)))
        self.assert_same(before, f"{scene}, opened")
        for _ in steps:
            self.mode.next()
        self.mode._stage.zoom_at(100, 100, 1.5)
        self.mode._stage.redraw(is_zooming=True)
        self.assert_same(before, f"{scene}, last step")
        self.mode.switch_off()
        self.assert_same(before, f"{scene}, switched off")
        self.assertTrue(self.mode.switch_on(), scene)
        self.mode.close()
        self.assert_same(before, f"{scene}, closed")
        self.canvas.draw()
        self.assert_same(before, f"{scene}, drawn again")


class TestExplanationMode(_ExplanationTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.run_tools(
            [
                ("create_polygon", _TRIANGLE),
                ("draw_function", {"function_string": "x^2/4 - 3", "name": "f"}),
            ]
        )

    def open(self, *steps: Step) -> None:
        self.mode.open(Explanation("t", steps or (Step(), Step(focus=("ABC",)), Step(focus=("f",), hide=("ABC",)))))

    def test_steps(self) -> None:
        self.open()
        self.assertEqual((self.mode.player.index, self.mode.is_on), (0, True))
        self.mode.back()
        self.assertEqual(self.mode.player.index, 0)
        self.mode.next()
        self.mode.next()
        self.mode.next()
        self.assertEqual(self.mode.player.index, 2)
        self.mode.go_to(1)
        self.assertEqual(self.mode.player.index, 1)

    def test_off_hides_the_stage_and_keeps_the_step(self) -> None:
        self.open()
        self.mode.next()
        shown = self.layer("front").toDataURL()
        self.mode.switch_off()
        self.assertEqual(self.stage().style.visibility, "hidden")
        self.mode.next()
        self.assertEqual(self.mode.player.index, 1)
        self.assertTrue(self.mode.switch_on())
        self.assertEqual(self.stage().style.visibility, "visible")
        self.assertTrue(shown == self.layer("front").toDataURL())

    def test_closing_removes_the_stage(self) -> None:
        self.open()
        self.mode.close()
        self.assertIsNone(self.stage())
        self.assertFalse(self.mode.switch_on())
        self.assertEqual(self.mode.closed_because, "")

    def test_another_explanation_takes_the_place_of_the_open_one(self) -> None:
        self.open()
        self.open(Step())
        self.assertEqual(self.page.querySelectorAll("#explanation-stage").length, 1)

    def test_focus_fades_the_rest_and_brings_the_parts(self) -> None:
        self.open()
        self.assertEqual(self.layer("back").style.opacity, "1")
        self.mode.next()
        self.assertEqual(self.layer("back").style.opacity, "0.2")
        self.assertTrue(self._is_drawn(self.layer("front"), 0.5, -2), "the side AB belongs to the triangle in focus")
        self.assertFalse(self._is_drawn(self.layer("back"), 3, 1.5), "the side BC is drawn once")
        self.mode.next()
        self.assertFalse(self._is_drawn(self.layer("front"), 3, 1.5), "a hidden triangle takes its sides along")
        self.assertFalse(self._is_drawn(self.layer("back"), 3, 1.5))

    def _is_drawn(self, layer: Any, x: float, y: float) -> bool:
        """Whether a layer has a dark pixel within 2 of a place."""
        px, py = self.mode._stage.mapper.math_to_screen(x, y)
        ratio = layer.width / SIZE
        side = round(4 * ratio) + 1
        found = layer.getContext("2d").getImageData(round((px - 2) * ratio), round((py - 2) * ratio), side, side).data
        return any(
            found[i + 3] > 60 and found[i] + found[i + 1] + found[i + 2] < 200 for i in range(0, found.length, 4)
        )

    def test_a_change_of_the_drawing_closes_it(self) -> None:
        self.open()
        self.run_tools([("create_point", {"x": 2, "y": 2, "name": "D"})])
        self.assertTrue(self.mode.is_on, "only looked at after the batch")
        self.run_due_checks()
        self.assertIsNone(self.mode.explanation)
        self.assertEqual(self.mode.closed_because, DRAWING_CHANGED)

    def test_undo_load_and_clear_close_it(self) -> None:
        for change in (self.canvas.undo, self.canvas.redo, self.canvas.clear):
            self.open(Step())
            change()
            self.run_due_checks()
            self.assertFalse(self.mode.is_on)
            self.assertIsNone(self.stage())

    def test_a_draw_without_a_change_keeps_it(self) -> None:
        self.open()
        self.canvas.draw()
        self.canvas.draw()
        self.assertEqual(len(self.due), 1, "many draws cost one comparison")
        self.run_due_checks()
        self.assertTrue(self.mode.is_on)

    def test_a_change_of_the_view_switches_it_off(self) -> None:
        self.open()
        self.canvas.coordinate_mapper.scale_factor *= 2
        self.canvas.draw(True)
        self.run_due_checks()
        self.assertFalse(self.mode.is_on)
        self.assertTrue(self.mode.switch_on(), "the drawing is the same")
        self.run_due_checks()
        self.assertTrue(self.mode.is_on)

    def test_a_dataset_changes_nothing_that_is_drawn(self) -> None:
        self.open()
        self.run_tools([("create_dataset", {"name": "people", "table": "a,b\n1,2\n3,4"})])
        self.run_due_checks()
        self.assertTrue(self.mode.is_on)

    def test_out_of_date_while_off_until_undone(self) -> None:
        self.open()
        self.mode.switch_off()
        self.run_tools([("create_point", {"x": 2, "y": 2, "name": "D"})])
        self.run_due_checks()
        self.assertIsNotNone(self.mode.explanation)
        self.assertTrue(self.mode.is_out_of_date())
        self.assertFalse(self.mode.switch_on())
        self.canvas.undo()
        self.assertTrue(self.mode.switch_on())

    def test_opening_ends_a_drag(self) -> None:
        self.canvas.dragging = True
        self.open()
        self.assertFalse(self.canvas.dragging)

    def test_the_stage_follows_a_resize_while_it_is_off(self) -> None:
        self.open()
        self.mode.switch_off()
        self.page.style.width = "300px"
        self.mode.resize(300, SIZE)
        self.mode.switch_on()
        layer = self.layer("back")
        self.assertEqual(layer.getBoundingClientRect().width, 300)
        self.assertEqual(self.mode._stage.mapper.canvas_width, 300)

    def test_it_zooms_only_when_something_is_out_of_sight(self) -> None:
        self.run_tools([("create_point", {"x": 40, "y": 0, "name": "D"})])
        canvas_view = self.everything()["view"]
        self.open(Step(focus=("ABC",)), Step(focus=("D",)), Step(focus=("ABC", "D")))
        mapper = self.mode._stage.mapper
        self.assertEqual((mapper.scale_factor, mapper.offset.x, mapper.offset.y), canvas_view)
        self.mode.next()
        self.assertEqual(mapper.scale_factor, canvas_view[0], "moving is enough for one point")
        self._assert_in_sight(40, 0)
        self.mode.next()
        self.assertLess(mapper.scale_factor, canvas_view[0])
        self._assert_in_sight(40, 0)
        self._assert_in_sight(-4, -2)
        self.assertEqual(self.everything()["view"], canvas_view)

    def test_a_step_looks_the_same_whatever_came_before(self) -> None:
        """The arc is drawn with a wider pen, which must not be in use when the next step begins."""
        arc = {"center_x": 0, "center_y": 0, "point1_x": 3, "point1_y": 0, "point2_x": 0, "point2_y": 3}
        self.run_tools(
            [
                ("create_segment", {"x1": 300, "y1": 0, "x2": 900, "y2": 150, "name": "DE"}),
                ("create_circle_arc", {**arc, "radius": 3}),
            ]
        )
        self.open(Step(), Step(focus=("DE",)), Step(focus=("ABC",)), Step())
        stage = self.mode._stage
        first = (self._view(), self.layer("back").toDataURL(), self.layer("front").toDataURL())
        self.mode.next()
        far = self._view()
        self.assertLess(far[0], first[0][0])
        pixels_between_lines = stage._cartesian.current_tick_spacing * stage.mapper.scale_factor
        self.assertTrue(20 < pixels_between_lines < 100, f"grid lines are {pixels_between_lines} pixels apart")
        self.mode.next()
        self.assertEqual(self._view(), first[0])
        self.mode.next()
        last = (self._view(), self.layer("back").toDataURL(), self.layer("front").toDataURL())
        self.assertTrue(first == last, "both steps show everything")
        self.mode.go_to(1)
        self.assertEqual(self._view(), far)

    def _view(self) -> Tuple[float, float, float]:
        mapper = self.mode._stage.mapper
        return mapper.scale_factor, mapper.offset.x, mapper.offset.y

    def _assert_in_sight(self, x: float, y: float) -> None:
        px, py = self.mode._stage.mapper.math_to_screen(x, y)
        self.assertTrue(0 < px < SIZE and 0 < py < SIZE, f"({x}, {y}) is at ({px}, {py})")

    def test_needs_steps_and_the_canvas_renderer(self) -> None:
        with self.assertRaises(ValueError):
            self.mode.open(Explanation("t", ()))
        self.canvas.renderer_mode = "svg"
        try:
            with self.assertRaises(ValueError):
                self.open()
        finally:
            self.canvas.renderer_mode = "canvas2d"
        self.assertIsNone(self.stage())
        self.assertIsNone(self.panel.element.getAttribute("inert"))

    def test_a_stage_that_cannot_be_built_does_not_stay(self) -> None:
        original = stage_module.PolarGrid
        stage_module.PolarGrid = _failing
        try:
            with self.assertRaises(ValueError):
                self.open()
        finally:
            stage_module.PolarGrid = original
        self.assertIsNone(self.stage())
        self.assertFalse(self.mode.is_on)

    def test_the_test_hook(self) -> None:
        steps = [{"focus": ["ABC"]}, {"hide": ["f"]}]
        run_explanation_command(self.mode, {"open": {"title": "t", "steps": steps}, "go_to": 1})
        self.assertEqual(self.mode.explanation.steps, (Step(focus=("ABC",)), Step(hide=("f",))))
        status = {"open": True, "on": True, "step": 1, "steps": 2, "closed_because": ""}
        self.assertEqual(explanation_status(self.mode), status)
        run_explanation_command(self.mode, {"switch": "off"})
        self.assertFalse(self.mode.is_on)
        run_explanation_command(self.mode, {"switch": "on"})
        self.assertTrue(self.mode.is_on)
        run_explanation_command(self.mode, {"close": True})
        self.assertFalse(explanation_status(self.mode)["open"])


def _failing(mapper: Any) -> Any:
    raise ValueError("no grid")


class TestExplanationAndSliders(_ExplanationTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.run_tools(SCENES["sliders"])

    def test_the_values_show_as_text_and_the_sliders_are_locked(self) -> None:
        self.mode.open(Explanation("t", (Step(),)))
        self.assertEqual(self._slider_text(), "a= 1.5")
        self.assertIsNotNone(self.panel.element.getAttribute("inert"))
        self.mode.switch_off()
        self.assertIsNone(self.panel.element.getAttribute("inert"))
        self.mode.switch_on()
        self.assertIsNotNone(self.panel.element.getAttribute("inert"))
        self.mode.close()
        self.assertIsNone(self.panel.element.getAttribute("inert"))

    def _slider_text(self) -> Optional[str]:
        panel = self.stage().querySelector(".explanation-sliders")
        return None if panel is None else " ".join(str(panel.textContent).split())

    def test_a_running_slider_does_not_close_it(self) -> None:
        self.parameters.animator = _RunningAnimator()
        self.mode.open(Explanation("t", (Step(), Step())))
        shown = self.layer("front").toDataURL()
        self.parameters.set_parameter("a", value=3)
        self.canvas.draw()
        self.run_due_checks()
        self.assertTrue(self.mode.is_on)
        self.mode.next()
        self.assertTrue(shown == self.layer("front").toDataURL(), "the explanation keeps the values it opened with")
        self.assertEqual(compiled_expression.parameter_values(), {"a": 3.0}, "read by the canvas")
        self.assertEqual(self.slider_values(), {"a": 3.0})

    def test_a_change_after_the_slider_stopped_counts_while_it_is_off(self) -> None:
        self.parameters.animator = _RunningAnimator()
        self.mode.open(Explanation("t", (Step(),)))
        self.mode.switch_off()
        self.parameters.animator.running = False
        self.canvas.draw()
        self.run_due_checks()
        self.assertFalse(self.mode.is_out_of_date())
        self.run_tools([("create_label", {"x": 3, "y": 3, "text": "a", "name": "L"})])
        self.assertTrue(self.mode.is_out_of_date())

    def test_a_slider_held_while_it_opens_stays_where_it_is(self) -> None:
        slider = self.panel.element.querySelector(".parameter-slider")
        self._drag(slider, "2.3")
        self.mode.open(Explanation("t", (Step(),)))
        depth = len(self.canvas.undo_redo_manager.undo_stack)
        self._drag(slider, "3.0")
        self.assertEqual(self.slider_values(), {"a": 2.3})
        self.assertEqual(slider.value, "2.3")
        self.assertEqual(len(self.canvas.undo_redo_manager.undo_stack), depth)
        self.mode.close()
        self._drag(slider, "3.0")
        self.assertEqual(self.slider_values(), {"a": 3.0})

    @staticmethod
    def _drag(slider: Any, value: str) -> None:
        slider.value = value
        slider.dispatchEvent(window.Event.new("input"))

    def test_a_moved_slider_closes_it(self) -> None:
        self.mode.open(Explanation("t", (Step(),)))
        self.parameters.set_parameter("a", value=3)
        self.canvas.draw()
        self.run_due_checks()
        self.assertFalse(self.mode.is_on)


class _RunningAnimator:
    """Says that a slider is animated, and draws nothing."""

    running = True

    def stop(self, name: str) -> bool:
        return False

    def stop_all(self) -> None:
        self.running = False
