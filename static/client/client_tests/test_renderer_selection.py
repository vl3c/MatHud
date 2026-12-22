from __future__ import annotations

import unittest

from view.canvas import Canvas


class TestRendererSelection(unittest.TestCase):
    def test_a_canvas_uses_the_canvas2d_renderer(self) -> None:
        """The factory falls back to SVG when the Canvas2D module does not load, so nothing else would notice."""
        self.assertEqual(Canvas(500, 500, draw_enabled=False).get_renderer_mode(), "canvas2d")
