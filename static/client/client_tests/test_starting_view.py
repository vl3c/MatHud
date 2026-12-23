"""The view the canvas starts with (about -10 to 10) and the view a saved workspace opens with."""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, Optional

from constants import point_label_font_size
from rendering.helpers.font_helpers import _compute_zoom_adjusted_font_size
from view.canvas import Canvas
from workspace.workspace_manager import WorkspaceManager


class _ViewTestCase(unittest.TestCase):
    def assert_bounds(self, canvas: Canvas, left: float, right: float, bottom: float, top: float) -> None:
        bounds = canvas.coordinate_mapper.get_visible_bounds()
        for key, expected in (("left", left), ("right", right), ("bottom", bottom), ("top", top)):
            self.assertAlmostEqual(bounds[key], expected, places=9, msg=key)


class TestStartingView(_ViewTestCase):
    def test_both_axes_show_at_least_minus_ten_to_ten(self) -> None:
        self.assert_bounds(Canvas(500, 500, draw_enabled=False), -10, 10, -10, 10)
        self.assert_bounds(Canvas(1200, 600, draw_enabled=False), -20, 20, -10, 10)
        self.assert_bounds(Canvas(400, 800, draw_enabled=False), -10, 10, -20, 20)

    def test_the_grids_fit_the_view(self) -> None:
        canvas = Canvas(1200, 600, draw_enabled=False)
        self.assertEqual(canvas.cartesian2axis.current_tick_spacing, 2)
        self.assertEqual(canvas.coordinate_system_manager.polar_grid.current_radial_spacing, 2)

    def test_reset_and_clear_return_to_it(self) -> None:
        canvas = Canvas(500, 500, draw_enabled=False)
        start = canvas.get_view_state()
        for back in (canvas.reset, canvas.clear):
            canvas.zoom(300, 20, 0.01, "x")
            back()
            self.assertEqual(canvas.get_view_state(), start)

    def test_a_canvas_without_a_size_does_not_break(self) -> None:
        canvas = Canvas(0, 0, draw_enabled=False)
        self.assertEqual(canvas.scale_factor, 1)

    def test_a_graph_has_the_same_layout_on_screen_at_any_zoom(self) -> None:
        layouts = []
        for half_range in (250, 10, 0.01):
            canvas = Canvas(500, 500, draw_enabled=False)
            canvas.zoom(0, 0, half_range, "x")
            self._force_layout_graph(canvas)
            mapper = canvas.coordinate_mapper
            layouts.append([mapper.math_to_screen(p.x, p.y) for p in canvas.drawable_manager.drawables.Points])
        self.assertEqual(len(layouts[0]), 5)
        for layout in layouts[1:]:
            for (x, y), (expected_x, expected_y) in zip(layout, layouts[0]):
                self.assertAlmostEqual(x, expected_x, places=3)
                self.assertAlmostEqual(y, expected_y, places=3)

    @staticmethod
    def _force_layout_graph(canvas: Canvas) -> None:
        canvas.drawable_manager.graph_manager.generate_graph(
            vertices=[{"name": name} for name in "ABCDE"],
            edges=[{"source": s, "target": t} for s, t in ((0, 1), (1, 2), (2, 0), (2, 3), (3, 4))],
            layout="force",
        )


class TestLabelSizeAcrossTheStartingView(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)

    def _font_after_zoom(self, label: Any, half_range: float) -> float:
        self.canvas.zoom(0, 0, half_range, "x")
        return float(_compute_zoom_adjusted_font_size(14.0, label, self.canvas.coordinate_mapper))

    def test_labels_keep_their_size_out_to_one_pixel_per_unit(self) -> None:
        near = self.canvas.create_label(5, -5, "near")
        far = self.canvas.create_label(200, 150, "far")
        for half_range in (20, 250):
            self.assertAlmostEqual(self._font_after_zoom(near, half_range), 14.0)
            self.assertAlmostEqual(self._font_after_zoom(far, half_range), 14.0)

    def test_labels_shrink_further_out(self) -> None:
        near = self.canvas.create_label(5, -5, "near")
        self.assertAlmostEqual(self._font_after_zoom(near, 500), 7.0)
        wide = self.canvas.create_label(5, -5, "made at half a pixel per unit")
        self.assertAlmostEqual(self._font_after_zoom(wide, 500), 14.0)
        self.assertAlmostEqual(self._font_after_zoom(wide, 1000), 7.0)

    def test_point_labels_keep_their_size(self) -> None:
        point = self.canvas.create_point(200, 150, "A")
        self.canvas.zoom(0, 0, 250, "x")
        size = _compute_zoom_adjusted_font_size(point_label_font_size, point.label, self.canvas.coordinate_mapper)
        self.assertEqual(size, point_label_font_size)


class TestSavedView(_ViewTestCase):
    def setUp(self) -> None:
        self.canvas = Canvas(500, 500, draw_enabled=False)
        self.canvas.create_point(1, 2, "A")

    def _saved(self) -> Dict[str, Any]:
        state = json.loads(json.dumps(WorkspaceManager(self.canvas).snapshot_canvas_state()))
        return dict(state)

    def _opened(self, state: Dict[str, Any], width: float = 500, height: float = 500) -> Canvas:
        canvas = Canvas(width, height, draw_enabled=False)
        canvas.zoom(70, 70, 3, "x")
        self.problems = WorkspaceManager(canvas).restore_canvas_state(state)
        self.assertIsNotNone(canvas.get_point_by_name("A"))
        return canvas

    def test_a_workspace_opens_with_the_view_it_was_saved_with(self) -> None:
        self.canvas.zoom(200, 150, 120, "x")
        canvas = self._opened(self._saved())
        opened, saved = canvas.get_view_state(), self.canvas.get_view_state()
        self.assertEqual((opened["scale_factor"], opened["offset"]), (saved["scale_factor"], saved["offset"]))
        self.assertEqual(opened["grid_spacing"], {"cartesian": 20.0, "polar": 50.0})
        self.assertEqual(self.problems, [])

    def test_a_canvas_of_another_size_still_shows_all_of_it(self) -> None:
        self.canvas.zoom(200, 150, 100, "x")
        self.assert_bounds(self._opened(self._saved(), 250, 250), 100, 300, 50, 250)
        self.assert_bounds(self._opened(self._saved(), 1000, 500), 0, 400, 50, 250)

    def test_an_older_save_opens_at_one_pixel_per_unit(self) -> None:
        state = self._saved()
        del state["view"]
        self._assert_older_view(self._opened(state))
        self.assertEqual(self.problems, [])

    def test_an_unusable_view_is_reported_and_the_objects_still_load(self) -> None:
        good = self._saved()["view"]
        bad: Optional[Any]
        for bad in (
            {},
            "x",
            dict(good, scale_factor=0),
            dict(good, scale_factor=1e-300),
            dict(good, scale_factor=1e308, canvas_size=[1e-5, 1e-5]),
            dict(good, offset=[1]),
            dict(good, canvas_size=[0, 5]),
        ):
            self._assert_older_view(self._opened(dict(self._saved(), view=bad)))
            self.assertEqual(len(self.problems), 1, bad)
            self.assertIn("zoom and pan", self.problems[0])

    def test_undoing_a_load_brings_the_earlier_view_back(self) -> None:
        state = self._saved()
        self.canvas.zoom(5, 5, 1, "x")
        before = self.canvas.get_view_state()
        WorkspaceManager(self.canvas).restore_canvas_state(state)
        self.canvas.undo()
        self.assertEqual(self.canvas.get_view_state(), before)

    def _assert_older_view(self, canvas: Canvas) -> None:
        self.assert_bounds(canvas, -250, 250, -250, 250)
        self.assertEqual(canvas.cartesian2axis.current_tick_spacing, 100)
        self.assertEqual(canvas.coordinate_system_manager.polar_grid.current_radial_spacing, 50)
