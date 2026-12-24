"""The stage: what an explanation is drawn on, over the canvas and the slider panel.

``div#explanation-stage`` in ``#math-container`` hides the canvas while it is shown, and stops the
pointer. Its layers, from the bottom:

- ``back``: the grid and the faded objects; the opacity of the whole layer fades them, so no object
  gets a style
- ``front``: the objects in focus

The stage has its own coordinate mapper and grids, so its view moves without the canvas's, and it
draws the copies of a ``SceneCopy``. The names on both layers are placed together. Switched off, it is
hidden with ``visibility``: the layers measure their parent, which has no size under ``display: none``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional

from browser import document, html

from drawables.position import Position
from explanation.scene_copy import SceneCopy, SplitScene
from explanation.view_fit import View, fitted_view, needs_of
from managers.trial_figure import as_namespace
from rendering.canvas2d_renderer import Canvas2DRenderer
from rendering.helpers.shared_label_layout import SharedLabelLayout
from view.cartesian_system_2axis import Cartesian2Axis
from view.coordinate_mapper import CoordinateMapper
from view.polar_grid import PolarGrid

if TYPE_CHECKING:
    from view.canvas import Canvas

STAGE_ID = "explanation-stage"
FADED_OPACITY = "0.2"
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
    """Draws the steps of one explanation, from its first view on."""

    def __init__(self, canvas: "Canvas", scene: SceneCopy, container: Optional[Any] = None) -> None:
        """Build the stage and show it, still empty, over the container (``#math-container`` by default)."""
        self._scene = scene
        self._split: Optional[SplitScene] = None
        self._reported: List[str] = []
        self.element = html.DIV(id=STAGE_ID, Class="explanation-stage")
        parent = container if container is not None else document["math-container"]
        parent <= self.element
        try:
            for event in _STOPPED_EVENTS:
                self.element.bind(event, self._stop_event)
            self._layout = SharedLabelLayout()
            self._back = self._create_layer("explanation-back")
            self._front = self._create_layer("explanation-front")
            self._show_sliders()
            self._copy_view(canvas)
        except Exception:
            self.remove()  # half a stage would cover the canvas for good
            raise

    def show(self, split: SplitScene) -> None:
        """Draw a step, in a view that shows what it is about."""
        self._split = split
        self._fit_view(split)
        self._draw(split)

    def set_visible(self, is_visible: bool) -> None:
        self.element.style.visibility = "visible" if is_visible else "hidden"

    def resize(self, width: float, height: float) -> None:
        """Follow the canvas to a new size, and draw the step again."""
        self.mapper.update_canvas_size(width, height)
        for grid in (self._cartesian, self._polar):
            grid.width, grid.height = width, height
        if self._split is not None:
            self.show(self._split)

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

    def _fit_view(self, split: SplitScene) -> None:
        """Start from the first view, so that a step looks the same whatever was shown before it."""
        self._set_view(self._start_view)
        visible = self.mapper.get_visible_bounds()
        bounds = (visible["left"], visible["right"], visible["bottom"], visible["top"])
        with as_namespace(self._scene):
            needs = needs_of(split.named, self._scene.parts_of, bounds)
        view = fitted_view(needs, self.mapper)
        if view is not None:
            self._set_view(view)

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

    def _draw(self, split: SplitScene) -> None:
        """Draw all layers. The expressions of the copies read the slider values of the copy."""
        with as_namespace(self._scene):
            self._layout.begin()
            for layer in (self._back, self._front):
                layer.begin_frame()
                layer.clear()
            self._draw_grid()
            for drawable, is_bright in split.objects:
                self._draw_object(self._front if is_bright else self._back, drawable)
            for layer in (self._back, self._front):
                layer.end_frame()
        self._back.canvas_el.style.opacity = FADED_OPACITY if split.has_focus else "1"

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
