"""The two layers of the stage that draw a step's marks.

``Highlighter`` draws the objects a mark outlines once more, below the objects in focus, with a thick
pen of one color: every curve and figure gets an outline this way without code of its own.
``MarkPainter`` draws the rest above everything else.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

from explanation.mark_layout import RING_RADIUS, MarkDrawing, Pixel
from rendering.canvas2d_primitive_adapter import Canvas2DPrimitiveAdapter
from rendering.canvas2d_renderer import Canvas2DRenderer
from rendering.primitives import FillStyle, FontStyle, StrokeStyle, TextAlignment

_LINE_WIDTH = 2.5
_ARM_WIDTH = 1.25
_DOT_RADIUS = 4.0
_DASHES = (7, 6)
_AREA_OPACITY = 0.16
_ARC_OPACITY = 0.2
_FONT = FontStyle("Inter, sans-serif", 16, "600")
_MIDDLE = TextAlignment("center", "middle")
_HALO_WIDTH = 5
_HALO_COLOR = "#ffffff"


class HighlighterPen(Canvas2DPrimitiveAdapter):
    """Draws whatever it is given with one thick stroke, and texts as a tinted box."""

    WIDTH = 9
    FILL_OPACITY = 0.5

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._color = "#000000"

    def use_color(self, color: str) -> None:
        self._flush_batches()  # what waits was drawn with the color before
        self._color = color

    def _apply_stroke_style(self, stroke: StrokeStyle, *, include_width: bool = True) -> None:
        super()._apply_stroke_style(StrokeStyle(self._color, self.WIDTH, "round", "round"))

    def _apply_fill_style(self, fill: FillStyle) -> None:
        super()._apply_fill_style(FillStyle(self._color, self.FILL_OPACITY))

    def _batch_fill_polygon(
        self, points: Any, fill: Any, stroke: Optional[StrokeStyle], *, is_joined_area: bool = False
    ) -> None:
        """With an edge also where the drawing has none, as on the bars of a plot."""
        if not is_joined_area:
            stroke = stroke or StrokeStyle(self._color, self.WIDTH)
        super()._batch_fill_polygon(points, fill, stroke, is_joined_area=is_joined_area)

    def fill_circle(
        self,
        center: Pixel,
        radius: float,
        fill: FillStyle,
        stroke: Optional[StrokeStyle] = None,
        *,
        screen_space: bool = False,
    ) -> None:
        """Larger than the dots of a plot, which would hide it otherwise."""
        super().fill_circle(center, radius + self.WIDTH / 2, fill, stroke, screen_space=screen_space)

    def draw_text(
        self,
        text: str,
        position: Pixel,
        font: FontStyle,
        color: str,
        alignment: TextAlignment,
        style_overrides: Optional[Dict[str, Any]] = None,
        *,
        screen_space: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """A box behind the text of a label; the names of points and the sizes of angles stay as they are."""
        if not isinstance(metadata, dict) or "label" not in metadata:
            return
        self._flush_batches()
        ctx = self.ctx
        ctx.save()
        ctx.font = self._resolve_font_string(font)
        width, height = float(ctx.measureText(text).width), float(self._coerce_font_size_float(font.size) or 14)
        rotation = float(metadata["label"].get("rotation_degrees", 0.0) or 0.0)
        ctx.translate(position[0], position[1])
        ctx.rotate(-math.radians(rotation))
        ctx.globalAlpha = self.FILL_OPACITY
        ctx.fillStyle = self._color
        ctx.fillRect(-4, -height, width + 8, height * 1.35)
        ctx.restore()


class Highlighter(Canvas2DRenderer):
    """The layer of outlines."""

    def _create_primitives(self, target_canvas: Any) -> Canvas2DPrimitiveAdapter:
        return HighlighterPen(target_canvas, telemetry=self._telemetry)

    def outline(self, drawables: Iterable[Any], color: str, mapper: Any) -> None:
        pen = self._shared_primitives
        assert isinstance(pen, HighlighterPen)
        pen.use_color(color)
        for drawable in drawables:
            if drawable.get_class_name() != "Point":  # a point gets a ring
                self.render(drawable, mapper)


class MarkPainter(Canvas2DRenderer):
    """The layer of rings, lines, arrows, arcs, tinted areas and texts."""

    def measure(self, text: str) -> float:
        """The width of a text in pixels."""
        ctx = self._shared_primitives.ctx
        ctx.save()
        ctx.font = self._shared_primitives._resolve_font_string(_FONT)
        width = float(ctx.measureText(text).width)
        ctx.restore()
        return width

    def paint(self, drawings: List[MarkDrawing], texts: List[Tuple[MarkDrawing, Pixel]]) -> None:
        """Draw the marks: areas first, texts last, so that nothing covers a text."""
        self.begin_frame()
        self.clear()
        pen = self._shared_primitives
        for drawing in drawings:
            for corners in drawing.fills:
                pen.fill_polygon(corners, FillStyle(drawing.color, _AREA_OPACITY))
        for drawing in drawings:
            self._paint_strokes(drawing)
        pen.end_shape()
        for drawing, middle in texts:
            self._paint_text(drawing.text, middle, drawing.color)
        self.end_frame()

    def _paint_strokes(self, drawing: MarkDrawing) -> None:
        pen = self._shared_primitives
        stroke = StrokeStyle(drawing.color, _LINE_WIDTH, "round", "round")
        for corner_at, end_at in drawing.arms:
            pen.stroke_line(corner_at, end_at, StrokeStyle(drawing.color, _ARM_WIDTH, "round", "round"))
        for dot in drawing.dots:
            pen.fill_circle(dot, _DOT_RADIUS, FillStyle(drawing.color))
        for center, radius, start, end in drawing.arcs:
            self._tint_sector(center, radius, start, end, drawing.color)
            pen.stroke_arc(center, radius, start, end, True, stroke)
        for corner in drawing.corners:
            pen.stroke_polyline(corner, stroke)
        for ring in drawing.rings:
            pen.stroke_circle(ring, RING_RADIUS, stroke)
        for start_at, end_at, is_dashed in drawing.lines:
            if is_dashed:
                pen.ctx.setLineDash(list(_DASHES))
            pen.stroke_line(start_at, end_at, stroke)
            if is_dashed:
                pen.ctx.setLineDash([])
        for head in drawing.heads:
            pen.fill_polygon(head, FillStyle(drawing.color))

    def _tint_sector(self, center: Pixel, radius: float, start: float, end: float, color: str) -> None:
        ctx = self._shared_primitives.ctx
        ctx.save()
        ctx.globalAlpha = _ARC_OPACITY
        ctx.fillStyle = color
        ctx.beginPath()
        ctx.moveTo(center[0], center[1])
        ctx.arc(center[0], center[1], radius, start, end)
        ctx.closePath()
        ctx.fill()
        ctx.restore()

    def _paint_text(self, text: str, middle: Pixel, color: str) -> None:
        """The text on a white edge, so that it can be read over lines."""
        ctx = self._shared_primitives.ctx
        ctx.save()
        ctx.font = self._shared_primitives._resolve_font_string(_FONT)
        ctx.textAlign, ctx.textBaseline = _MIDDLE.horizontal, _MIDDLE.vertical
        ctx.lineJoin = "round"
        ctx.lineWidth = _HALO_WIDTH
        ctx.strokeStyle = _HALO_COLOR
        ctx.strokeText(text, middle[0], middle[1])
        ctx.fillStyle = color
        ctx.fillText(text, middle[0], middle[1])
        ctx.restore()
