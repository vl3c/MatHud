"""The stage: what an explanation is drawn on, over the canvas and the slider panel.

``div#explanation-stage`` in ``#math-container`` hides the canvas while it is shown, and stops the
pointer. Its layers, from the bottom:

- ``back``: the grid and the faded objects; the opacity of the whole layer fades them, so no object
  gets a style
- ``highlights``: thick outlines of the objects that marks point out
- ``front``: the objects in focus
- ``marks``: arrows, lines, angles and texts

The stage has its own coordinate mapper and grids, so its view moves without the canvas's, and it
draws the copies of a ``SceneCopy``. The names on all layers are placed together, and make way for the
texts of the marks. Switched off, it is
hidden with ``visibility``: the layers measure their parent, which has no size under ``display: none``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

from browser import document, html

from drawables.position import Position
from explanation.drawn_places import is_drawn_at, lines_from, places_of_relation
from explanation.mark_layout import MarkLayout, Pixel, place_texts, text_box
from explanation.mark_painter import Highlighter, MarkPainter
from explanation.mark_shapes import MarkShape
from explanation.scene_copy import SceneCopy, SplitScene
from explanation.view_fit import Needs, View, fitted_view, needs_of
from managers.trial_figure import as_namespace
from rendering.canvas2d_renderer import Canvas2DRenderer
from rendering.helpers.screen_offset_label_layout import compute_block_rect
from rendering.helpers.shared_label_layout import SharedLabelLayout
from view.cartesian_system_2axis import Cartesian2Axis
from view.coordinate_mapper import CoordinateMapper
from view.polar_grid import PolarGrid

if TYPE_CHECKING:
    from view.canvas import Canvas

STAGE_ID = "explanation-stage"
FADED_OPACITY = "0.2"
HIGHLIGHT_OPACITY = "0.45"
_STOPPED_EVENTS = (
    "mousedown",
    "mousemove",
    "mouseup",
    "touchstart",
    "touchmove",
    "touchend",
    "wheel",
    "pointerdown",
    "dblclick",
    "click",
)


class Stage:
    """Draws the steps of one explanation, from its first view on.

    Attributes:
        element: What covers the canvas; the bar is put into it too
        bottom_inset: Pixels at the bottom that the bar covers, where nothing needed may lie
    """

    def __init__(self, canvas: "Canvas", scene: SceneCopy, container: Optional[Any] = None) -> None:
        """Build the stage and show it, still empty, over the container (``#math-container`` by default)."""
        self._scene = scene
        self._split: Optional[SplitScene] = None
        self._shapes: Sequence[MarkShape] = ()
        self.bottom_inset = 0.0
        self._reported: List[str] = []
        self.element = html.DIV(id=STAGE_ID, Class="explanation-stage")
        parent = container if container is not None else document["math-container"]
        parent <= self.element
        try:
            for event in _STOPPED_EVENTS:
                self.element.bind(event, self._stop_event)
            self._layout = SharedLabelLayout()
            self._back = self._create_layer("explanation-back")
            self._highlights = Highlighter("explanation-highlights", parent=self.element, transparent=True)
            self._highlights.canvas_el.style.opacity = HIGHLIGHT_OPACITY
            self._front = self._create_layer("explanation-front")
            self._marks = MarkPainter("explanation-marks", parent=self.element, transparent=True)
            self._show_sliders()
            self._copy_view(canvas)
        except Exception:
            self.remove()  # half a stage would cover the canvas for good
            raise

    def show(self, split: SplitScene, shapes: Sequence[MarkShape] = ()) -> None:
        """Draw a step and its marks, in a view that shows what it is about."""
        self._split = split
        self._shapes = shapes
        self._fit_view(split, shapes)
        self._draw(split, shapes)

    def refit(self, bottom_inset: float) -> None:
        """Show the step again now that the bar covers more or less of the stage."""
        self.bottom_inset = bottom_inset
        if self._split is not None:
            self.show(self._split, self._shapes)

    def redraw(self, is_zooming: bool = False) -> None:
        """Draw the step again in the view as it is now.

        While the zoom goes on, a slow plot may be a scaled picture of the last one, as on the canvas.
        """
        if self._split is None:
            return
        self.mapper.zoom_in_progress = is_zooming
        try:
            self._draw(self._split, self._shapes)
        finally:
            self.mapper.zoom_in_progress = False

    def pan(self, dx: float, dy: float) -> None:
        """Move the view by pixels; the next steps start from there. Shows with the next draw."""
        self.mapper.apply_pan(dx, dy)
        self._keep_view()

    def zoom_at(self, x: float, y: float, factor: float) -> None:
        """Zoom around a place on the stage, like the mouse wheel over the canvas. Shows with the next draw."""
        if factor > 1.0 and self._is_cartesian and not self._cartesian.can_zoom_in_further():
            return
        math_x, math_y = self.mapper.screen_to_math(x, y)
        self.mapper.scale_factor = max(1e-9, self.mapper.scale_factor * factor)
        self.mapper.offset = Position(
            x - self.mapper.origin.x - math_x * self.mapper.scale_factor,
            y - self.mapper.origin.y + math_y * self.mapper.scale_factor,
        )
        for grid in (self._cartesian, self._polar):
            grid._invalidate_cache_on_zoom()
        self._keep_view()

    @property
    def is_removed(self) -> bool:
        return self.element.parentNode is None

    def set_visible(self, is_visible: bool) -> None:
        self.element.style.visibility = "visible" if is_visible else "hidden"

    def resize(self, width: float, height: float, bottom_inset: float = 0.0) -> None:
        """Follow the canvas to a new size, and draw the step again."""
        self.mapper.update_canvas_size(width, height)
        for grid in (self._cartesian, self._polar):
            grid.width, grid.height = width, height
        self.refit(bottom_inset)

    def remove(self) -> None:
        """Take the stage off the page; its layers are as large as the canvas, so nothing should keep them."""
        self.element.remove()

    # ------------------- Building -------------------

    @staticmethod
    def _stop_event(event: Any) -> None:
        event.stopPropagation()

    def _create_layer(self, canvas_id: str) -> Canvas2DRenderer:
        return Canvas2DRenderer(canvas_id, parent=self.element, transparent=True, label_layout=self._layout)

    def _show_sliders(self) -> None:
        """The slider values where the slider panel is, as text: they cannot change here."""
        if not self._scene.slider_texts:
            return
        panel = html.DIV(Class="parameter-panel explanation-sliders")
        for name, value in self._scene.slider_texts:
            row = html.DIV(Class="parameter-row")
            row <= html.SPAN(name, Class="parameter-name")
            row <= html.SPAN(f"= {value}", Class="parameter-value")
            panel <= row
        self.element <= panel

    def _copy_view(self, canvas: "Canvas") -> None:
        """Start with the canvas's view and grids."""
        shown = canvas.coordinate_mapper
        self.mapper = CoordinateMapper(shown.canvas_width, shown.canvas_height)
        self.mapper.scale_factor = shown.scale_factor
        self.mapper.offset = Position(shown.offset.x, shown.offset.y)
        grids = canvas.coordinate_system_manager
        self._is_cartesian = bool(grids.is_cartesian())
        self._start_view = (shown.scale_factor, shown.offset.x, shown.offset.y)
        self._cartesian = Cartesian2Axis(self.mapper)
        self._cartesian.visible = grids.cartesian_grid.visible
        self._polar = PolarGrid(self.mapper)
        self._polar.visible = grids.polar_grid.visible
        self._start_spacings = (grids.cartesian_grid.current_tick_spacing, grids.polar_grid.current_radial_spacing)
        self._set_view(self._start_view)

    # ------------------- Drawing -------------------

    def _keep_view(self) -> None:
        """Take the view the user chose as the one that every step starts from."""
        self._start_view = (self.mapper.scale_factor, self.mapper.offset.x, self.mapper.offset.y)
        self._start_spacings = (self._cartesian.current_tick_spacing, self._polar.current_radial_spacing)

    def _fit_view(self, split: SplitScene, shapes: Sequence[MarkShape]) -> None:
        """Start from the first view, so that a step looks the same whatever was shown before it."""
        self._set_view(self._start_view)
        with as_namespace(self._scene):
            needs = self._needs_of(split.named)
        needs.points += [(place.x, place.y) for shape in shapes for place in shape.places]
        view = fitted_view(needs, self.mapper, self.bottom_inset)
        if view is not None:
            self._set_view(view)

    def _needs_of(self, drawables: Sequence[Any]) -> Needs:
        return needs_of(drawables, self._scene.parts_of, self._bounds())

    def _bounds(self) -> Tuple[float, float, float, float]:
        visible = self.mapper.get_visible_bounds()
        return visible["left"], visible["right"], visible["bottom"], visible["top"]

    def _set_view(self, view: View) -> None:
        """Zoom and pan, with grid spacings that fit; those of the start view are the canvas's own."""
        is_zoomed = view[0] != self._start_view[0]
        self.mapper.scale_factor = view[0]
        self.mapper.offset = Position(view[1], view[2])
        self._cartesian.current_tick_spacing, self._polar.current_radial_spacing = self._start_spacings
        if is_zoomed:
            for grid in (self._cartesian, self._polar):
                grid.reset()  # one step from the default finds the spacing for a zoom of any size
                grid._invalidate_cache_on_zoom()

    def _draw(self, split: SplitScene, shapes: Sequence[MarkShape]) -> None:
        """Draw all layers. The expressions of the copies read the slider values of the copy."""
        with as_namespace(self._scene):
            self._layout.begin()
            for layer in (self._back, self._front):
                layer.begin_frame()
                layer.clear()
            self._draw_grid()
            for drawable, is_bright in split.objects:
                self._draw_object(self._front if is_bright else self._back, drawable)
            self._draw_highlights(split, shapes)
            self._draw_marks(split, shapes)
            for layer in (self._back, self._front):
                layer.end_frame()
        self._back.canvas_el.style.opacity = FADED_OPACITY if split.has_focus else "1"

    def _draw_highlights(self, split: SplitScene, shapes: Sequence[MarkShape]) -> None:
        self._highlights.begin_frame()
        self._highlights.clear()
        shown = {id(drawable) for drawable, _is_bright in split.objects}
        for shape in shapes:
            outline = [part for drawable in shape.objects for part in self._scene.outline_of(drawable)]
            self._highlights.outline([part for part in outline if id(part) in shown], shape.color, self.mapper)
        self._highlights.end_frame()

    def _draw_marks(self, split: SplitScene, shapes: Sequence[MarkShape]) -> None:
        """Draw the marks once the names are known, and before they are placed: they make way for the texts."""
        sight = (0.0, float(self.mapper.canvas_width), 0.0, float(self.mapper.canvas_height) - self.bottom_inset)
        measure = self._marks.measure
        to_screen = self.mapper.math_to_screen
        shown = [drawable for drawable, _is_bright in split.objects]
        bright = [drawable for drawable, is_bright in split.objects if is_bright]
        layout = MarkLayout(
            to_screen,
            sight,
            self._middle_of(split),
            measure,
            self._places_on,
            lambda x, y: is_drawn_at(shown, x, y, to_screen),
            lambda x, y: is_drawn_at(bright, x, y, to_screen),
            lambda x, y: lines_from(shown, x, y),
        )
        drawings = layout.lay_out_all(shapes)
        names = [compute_block_rect(call) for call in self._layout.calls if call.line_index == 0]
        texts = place_texts(drawings, names, sight, measure)
        self._layout.obstacles = [text_box(middle, measure(mark.text)) for mark, middle in texts]
        self._marks.paint(drawings, texts)

    def _places_on(self, curve: Any) -> List[Tuple[float, float]]:
        if curve.get_class_name() in ("ImplicitCurve", "InequalityColoredArea"):
            return list(places_of_relation(curve, self._bounds()))
        needs = self._needs_of([curve])
        return [*needs.points, *(place for places, _share in needs.curves for place in places)]

    def _middle_of(self, split: SplitScene) -> Pixel:
        """The middle of the points in focus, in pixels: texts of marks go on the outside of it."""
        points = [
            self.mapper.math_to_screen(drawable.x, drawable.y)
            for drawable, is_bright in split.objects
            if is_bright and drawable.get_class_name() == "Point"
        ]
        if not points:
            return self.mapper.canvas_width / 2, self.mapper.canvas_height / 2
        return sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points)

    def _draw_grid(self) -> None:
        if self._is_cartesian and self._cartesian.visible:
            self._back.render_cartesian(self._cartesian, self.mapper)
        elif not self._is_cartesian and self._polar.visible:
            self._back.render_polar(self._polar, self.mapper)

    def _draw_object(self, layer: Canvas2DRenderer, drawable: Any) -> None:
        try:
            layer.render(drawable, self.mapper)
        except Exception as exc:
            # Go on with the rest, as the canvas does, and say so once for each object
            name = f"{drawable.get_class_name()} '{drawable.name}'"
            if name not in self._reported:
                self._reported.append(name)
                print(f"[Explanation] Failed to draw {name}: {exc}")
