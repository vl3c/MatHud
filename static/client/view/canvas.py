"""
MatHud Mathematical Canvas System

Core SVG-based canvas for interactive mathematical visualization and geometric construction.
Serves as the central coordinator for all drawable objects, coordinate systems, and user interactions.

Key Features:
    - SVG viewport management with zoom/pan capabilities
    - Geometric object creation (points, segments, vectors, shapes, functions)
    - Coordinate system with Cartesian grid visualization
    - Undo/redo state management for user actions
    - Mathematical computation history tracking
    - Colored area visualization between objects
    - Angle measurement and display
    - Object transformations (translate, rotate)

Architecture:
    - Canvas: Central coordinator and state manager
    - DrawableManager: Handles all geometric object lifecycle
    - UndoRedoManager: Provides state archiving and restoration
    - TransformationsManager: Manages object positioning and rotation
    - Cartesian2Axis: Coordinate system visualization

Dependencies:
    - browser.document: DOM manipulation for SVG rendering
    - geometry: Geometric object definitions (Point, Position, etc.)
    - cartesian_system_2axis: Coordinate grid system
    - coordinate_mapper: Coordinate transformation management
    - utils.*: Mathematical, styling, and geometry utilities
    - managers.*: Specialized management components
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union, cast

from constants import (
    default_area_fill_color,
    default_area_opacity,
    default_closed_shape_resolution,
)
from drawables.drawables_aggregator import Point, Position
from view.cartesian_system_2axis import Cartesian2Axis
from view.coordinate_mapper import CoordinateMapper
from utils.style_utils import StyleUtils
from utils.computation_utils import ComputationUtils
from managers.undo_redo_manager import UndoRedoManager
from managers.drawable_manager import DrawableManager
from managers.drawable_dependency_manager import DrawableDependencyManager
from managers.transformations_manager import TransformationsManager
from managers.coordinate_system_manager import CoordinateSystemManager
from managers.polygon_type import PolygonType
from managers.plot_kinds import PLOT_KINDS, derived_bar_prefix
from constants import DEFAULT_RENDERER_MODE
from rendering.factory import create_renderer
from rendering.interfaces import RendererProtocol

if TYPE_CHECKING:
    from drawables.drawable import Drawable

# A zoom whose scale and pan are within this relative tolerance of the current ones shows the same view.
VIEW_RELATIVE_TOLERANCE = 1e-9


class Canvas:
    """Central mathematical visualization canvas coordinating all drawable objects and interactions.

    Manages the SVG viewport, coordinate system, geometric objects, and user interactions.
    Provides the main interface for creating, manipulating, and visualizing mathematical content.

    Attributes:
        width (float): Canvas viewport width in pixels
        height (float): Canvas viewport height in pixels
        coordinate_mapper (CoordinateMapper): Centralized coordinate transformation service
        computations (list): History of mathematical computations performed
        cartesian2axis (Cartesian2Axis): Coordinate grid system
        drawable_manager (DrawableManager): Manages all geometric objects
        dependency_manager (DrawableDependencyManager): Tracks drawable relationships
        undo_redo_manager (UndoRedoManager): Handles state archiving/restoration
        transformations_manager (TransformationsManager): Manages object transformations

    Legacy Properties (delegated to coordinate_mapper):
        center (Position): Current viewport center point
        scale_factor (float): Current zoom level, in screen pixels per math unit
        offset (Position): Current pan offset
        zoom_point (Position): Center point for zoom operations
        zoom_direction (int): Current zoom direction (-1=in, 1=out, 0=none)
        zoom_step (float): Zoom increment per step
    """

    def __init__(
        self, width: float, height: float, draw_enabled: bool = True, renderer: Optional[RendererProtocol] = None
    ) -> None:
        """Initialize the mathematical canvas with specified dimensions.

        Sets up the coordinate system, managers, and initial state for mathematical visualization.

        Args:
            width (float): Canvas viewport width in pixels
            height (float): Canvas viewport height in pixels
            draw_enabled (bool): Whether to enable immediate drawing operations
        """
        self.computations: List[Dict[str, Any]] = []  # Store computation history
        self.width: float = width
        self.height: float = height

        # Initialize CoordinateMapper for coordinate transformation management
        self.coordinate_mapper: CoordinateMapper = CoordinateMapper(width, height)

        # Legacy properties for backward compatibility - delegate to coordinate_mapper
        self.dragging: bool = False
        self.draw_enabled: bool = draw_enabled
        # Called after every frame draw() renders (the browser-storage backup listens here).
        self._draw_listeners: List[Callable[[], None]] = []

        # Initialize coordinate system and managers
        self.cartesian2axis: Cartesian2Axis = Cartesian2Axis(self.coordinate_mapper)

        # Add managers
        self.undo_redo_manager: UndoRedoManager = UndoRedoManager(self)
        self.drawable_manager: DrawableManager = DrawableManager(self)
        self.dependency_manager: DrawableDependencyManager = self.drawable_manager.dependency_manager
        self.transformations_manager: TransformationsManager = TransformationsManager(self)
        self.coordinate_system_manager: CoordinateSystemManager = CoordinateSystemManager(self)
        self._show_starting_view()

        self.renderer = self._initialize_renderer(renderer)
        self.renderer_mode: str = self._resolve_renderer_mode(self.renderer)
        self._render_initial_cartesian_if_enabled()

    def add_drawable(self, drawable: "Drawable") -> None:
        self.drawable_manager.drawables.add(drawable)

    def _initialize_renderer(self, renderer: Optional[RendererProtocol]) -> Optional[RendererProtocol]:
        """Initialize renderer lazily to avoid hard dependency in non-browser tests."""
        if renderer is not None:
            return renderer
        return cast(Optional[RendererProtocol], create_renderer(DEFAULT_RENDERER_MODE))

    def _render_initial_cartesian_if_enabled(self) -> None:
        if self.draw_enabled and self.renderer is not None:
            try:
                self.renderer.render_cartesian(self.cartesian2axis, self.coordinate_mapper)
            except Exception:
                pass

    def draw(self, apply_zoom: bool = False) -> None:
        if not self.draw_enabled:
            return
        self._sync_parameter_namespace()
        renderer = self.renderer
        renderer_end = self._begin_renderer_frame(renderer)

        try:
            self._clear_renderer_surface(renderer)
            self._render_coordinate_system(renderer, apply_zoom)
            self._render_drawables(renderer, apply_zoom)
        finally:
            self._end_renderer_frame(renderer_end)
        self._notify_draw_listeners()

    def _sync_parameter_namespace(self) -> None:
        """Guard: expressions read the parameters this canvas holds (cheap when they already do)."""
        manager = getattr(getattr(self, "drawable_manager", None), "parameter_manager", None)
        if manager is not None:
            try:
                manager.sync_namespace()
            except Exception as exc:
                print(f"Warning: could not sync parameters: {exc}")

    def add_draw_listener(self, listener: Callable[[], None]) -> None:
        """Call ``listener`` after every frame ``draw()`` renders; every visible change redraws."""
        self._draw_listeners.append(listener)

    def _notify_draw_listeners(self) -> None:
        for listener in self._draw_listeners:
            try:
                listener()
            except Exception as exc:
                print(f"Warning: canvas draw listener failed: {exc}")

    def _begin_renderer_frame(self, renderer: Optional[RendererProtocol]) -> Optional[Any]:
        """Best-effort frame begin hook for renderers that support batching."""
        renderer_begin = getattr(renderer, "begin_frame", None) if renderer is not None else None
        if callable(renderer_begin):
            try:
                renderer_begin()
            except Exception:
                pass
        return getattr(renderer, "end_frame", None) if renderer is not None else None

    def _end_renderer_frame(self, renderer_end: Optional[Any]) -> None:
        """Best-effort frame end hook matching _begin_renderer_frame."""
        if callable(renderer_end):
            try:
                renderer_end()
            except Exception:
                pass

    def _clear_renderer_surface(self, renderer: Optional[RendererProtocol]) -> None:
        """Clear renderer surface unless backend explicitly skips automatic clears."""
        if renderer is None:
            return
        skip_clear = bool(getattr(renderer, "SKIP_AUTO_CLEAR", False))
        if skip_clear:
            return
        try:
            renderer.clear()
        except Exception:
            pass

    def _render_coordinate_system(self, renderer: Optional[RendererProtocol], apply_zoom: bool) -> None:
        """Render either cartesian or polar coordinate system based on current mode."""
        if renderer is None:
            return
        try:
            self._invalidate_coordinate_system_cache_on_zoom_if_needed(apply_zoom)
            if self.coordinate_system_manager.is_cartesian():
                self._render_cartesian_if_visible(renderer)
            else:
                self._render_polar_if_visible(renderer)
        except Exception:
            pass

    def _invalidate_coordinate_system_cache_on_zoom_if_needed(self, apply_zoom: bool) -> None:
        if apply_zoom:
            self.coordinate_system_manager.invalidate_cache_on_zoom()

    def _render_cartesian_if_visible(self, renderer: RendererProtocol) -> None:
        if self.cartesian2axis.visible:
            renderer.render_cartesian(self.cartesian2axis, self.coordinate_mapper)

    def _render_polar_if_visible(self, renderer: RendererProtocol) -> None:
        if self.coordinate_system_manager.polar_grid.visible:
            renderer.render_polar(self.coordinate_system_manager.polar_grid, self.coordinate_mapper)

    def _render_drawables(self, renderer: Optional[RendererProtocol], apply_zoom: bool) -> None:
        """Render all drawable objects with optional zoom cache invalidation."""
        for drawable in self.drawable_manager.get_renderable_drawables():
            self._invalidate_drawable_zoom_cache(drawable, apply_zoom)
            self._render_drawable_with_renderer(renderer, drawable)

    def _invalidate_drawable_zoom_cache(self, drawable: Any, apply_zoom: bool) -> None:
        if apply_zoom and hasattr(drawable, "_invalidate_cache_on_zoom"):
            drawable._invalidate_cache_on_zoom()

    def _render_drawable_with_renderer(self, renderer: Optional[RendererProtocol], drawable: Any) -> None:
        if renderer is not None:
            try:
                renderer.render(drawable, self.coordinate_mapper)
            except Exception as exc:
                # Keep drawing the rest of the scene, but surface the failure once per drawable.
                self._report_render_failure(drawable, exc)

    def _report_render_failure(self, drawable: Any, exc: Exception) -> None:
        try:
            class_name = drawable.get_class_name()
        except Exception:
            class_name = drawable.__class__.__name__
        key = (class_name, str(getattr(drawable, "name", "") or id(drawable)))
        reported: Optional[Set[Tuple[str, str]]] = getattr(self, "_reported_render_failures", None)
        if reported is None:
            reported = set()
            self._reported_render_failures = reported
        if key in reported:
            return
        reported.add(key)
        self._emit_render_warning(f"[Canvas] Failed to render {key[0]} '{key[1]}': {type(exc).__name__}: {exc}")

    def _emit_render_warning(self, message: str) -> None:
        try:
            from browser import console

            console.warn(message)
        except Exception:
            print(message)

    def clear(self) -> None:
        """Clear all drawables"""
        self.archive()
        self._clear_drawables_collection()
        self._reset_name_generator_state()
        self.reset()

    def clear_drawing(self) -> None:
        """Clear everything drawn and the sliders, and keep the datasets: what clear_canvas and /clear do."""
        datasets = list(self.drawable_manager.drawables.Datasets)
        was_drawing, self.draw_enabled = self.draw_enabled, False  # never drawn, and shown, without the datasets
        self.begin_undo_batch()
        try:
            self.clear()
            for dataset in datasets:
                self.drawable_manager.drawables.add(dataset)
        finally:
            self.end_undo_batch()
            self.draw_enabled = was_drawing
        if self.draw_enabled:
            self.draw()

    def _clear_drawables_collection(self) -> None:
        self.drawable_manager.drawables.clear()
        manager = getattr(self.drawable_manager, "parameter_manager", None)
        if manager is not None:
            manager.on_state_restored()

    def _reset_name_generator_state(self) -> None:
        if hasattr(self.drawable_manager, "name_generator") and hasattr(
            self.drawable_manager.name_generator, "reset_state"
        ):
            self.drawable_manager.name_generator.reset_state()

    def reset(self) -> None:
        """Reset the canvas to its initial state"""
        self._show_starting_view()
        self._reset_canvas_state()
        self._reset_drawables_state()
        self.draw()

    def _show_starting_view(self) -> None:
        """Zoom and pan to the starting view (about -10 to 10), with grid spacings that fit it."""
        self.coordinate_mapper.show_starting_view()
        self.cartesian2axis.reset()
        self.coordinate_system_manager.polar_grid.reset()
        if self.width > 0 and self.height > 0:
            self.coordinate_system_manager.invalidate_cache_on_zoom()

    def _reset_canvas_state(self) -> None:
        # Reset other canvas state
        self.dragging = False

    def _reset_drawables_state(self) -> None:
        for drawable in self.get_drawables():
            drawable.reset()

    def archive(self) -> None:
        """Archive the current state for undo functionality"""
        self.undo_redo_manager.archive()

    def begin_undo_batch(self) -> None:
        """Group every change until end_undo_batch() into one undo step."""
        self.undo_redo_manager.begin_batch()

    def end_undo_batch(self) -> None:
        """Close the undo batch opened by begin_undo_batch()."""
        self.undo_redo_manager.end_batch()

    def is_undo_batch_changed(self) -> bool:
        """Return True when the open undo batch has recorded a change."""
        return bool(self.undo_redo_manager.is_batch_changed())

    def set_undo_batch_changed(self, changed: bool) -> None:
        """Overwrite the open undo batch's change mark."""
        self.undo_redo_manager.set_batch_changed(changed)

    def state_differs_from_undo_batch_baseline(self) -> bool:
        """Return True when the canvas no longer matches the state the open undo batch started from."""
        return bool(self.undo_redo_manager.state_differs_from_batch_baseline())

    def undo(self) -> bool:
        """Restores the last archived state from the undo stack"""
        return bool(self.undo_redo_manager.undo())

    def redo(self) -> bool:
        """Restores the last undone state from the redo stack"""
        return bool(self.undo_redo_manager.redo())

    def get_drawables(self) -> List["Drawable"]:
        """Get all drawables as a flat list"""
        return cast(List["Drawable"], self.drawable_manager.get_drawables())

    def get_drawables_state(self) -> Dict[str, Any]:
        return cast(Dict[str, Any], self.drawable_manager.drawables.get_state())

    def get_drawables_by_class_name(self, class_name: str) -> List["Drawable"]:
        """Get drawables of a specific class name"""
        return cast(List["Drawable"], self.drawable_manager.drawables.get_by_class_name(class_name))

    def create_polygon(
        self,
        vertices: Sequence[Any],
        *,
        polygon_type: Optional[Union[str, PolygonType]] = None,
        name: str = "",
        color: Optional[str] = None,
        subtype: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> "Drawable":
        """Create a polygon with ordered vertices."""
        return self.drawable_manager.polygon_manager.create_polygon(
            vertices,
            polygon_type=polygon_type,
            name=name,
            color=color,
            subtype=subtype,
            extra_graphics=extra_graphics,
        )

    def get_polygon_by_name(
        self,
        polygon_name: str,
        polygon_type: Optional[Union[str, PolygonType]] = None,
    ) -> Optional["Drawable"]:
        """Retrieve a polygon by name."""
        return cast(
            Optional["Drawable"],
            self.drawable_manager.polygon_manager.get_polygon_by_name(polygon_name, polygon_type),
        )

    def get_cartesian2axis_state(self) -> Dict[str, Any]:
        return cast(Dict[str, Any], self.cartesian2axis.get_state())

    def set_coordinate_system(self, mode: str) -> bool:
        """Set the coordinate system mode.

        Args:
            mode: The mode to set ("cartesian" or "polar")

        Returns:
            True if mode was set successfully
        """
        try:
            self.coordinate_system_manager.set_mode(mode)
            return True
        except ValueError:
            return False

    def get_coordinate_system(self) -> str:
        """Get the current coordinate system mode.

        Returns:
            The current mode ("cartesian" or "polar")
        """
        return str(self.coordinate_system_manager.mode)

    def set_grid_visible(self, visible: bool) -> bool:
        """Set the visibility of the active coordinate grid.

        Args:
            visible: Whether the grid should be visible

        Returns:
            True if visibility was set successfully
        """
        self.coordinate_system_manager.set_grid_visible(visible)
        return True

    def is_grid_visible(self) -> bool:
        """Check if the active coordinate grid is visible.

        Returns:
            True if the active grid is visible, False otherwise
        """
        return bool(self.coordinate_system_manager.is_grid_visible())

    def get_view_state(self) -> Dict[str, Any]:
        """The view as undo captures it: zoom, pan, coordinate mode, grid visibility and grid spacing.

        The canvas size and screen origin are left out, so a view restored after a resize
        stays centered on the same math point. ``grid_spacing`` follows from the zoom level.
        """
        mapper = self.coordinate_mapper
        manager = self.coordinate_system_manager
        return {
            "scale_factor": float(mapper.scale_factor),
            "offset": [float(mapper.offset.x), float(mapper.offset.y)],
            "coordinate_mode": str(manager.mode),
            "cartesian_grid_visible": bool(manager.cartesian_grid.visible),
            "polar_grid_visible": bool(manager.polar_grid.visible),
            "grid_spacing": {
                "cartesian": float(manager.cartesian_grid.current_tick_spacing),
                "polar": float(manager.polar_grid.current_radial_spacing),
            },
        }

    def restore_view_state(self, view: Dict[str, Any]) -> bool:
        """Apply a view from get_view_state(), or any subset of its keys, without redrawing.

        Keys left out keep their current values; ``scale_factor`` and ``offset`` go together.

        Returns:
            True when the zoom level changed, so the caller redraws with ``apply_zoom``
        """
        mapper = self.coordinate_mapper
        previous_scale = float(mapper.scale_factor)
        if "scale_factor" in view and "offset" in view:
            offset_x, offset_y = view["offset"]
            mapper.scale_factor = float(view["scale_factor"])
            mapper.offset = Position(float(offset_x), float(offset_y))
            mapper.zoom_point = Position(0, 0)
            mapper.zoom_direction = 0
        manager = self.coordinate_system_manager
        if "coordinate_mode" in view:
            manager.set_mode(str(view["coordinate_mode"]), redraw=False)
        if "cartesian_grid_visible" in view:
            manager.cartesian_grid.visible = bool(view["cartesian_grid_visible"])
        if "polar_grid_visible" in view:
            manager.polar_grid.visible = bool(view["polar_grid_visible"])
        spacing = view.get("grid_spacing") or {}
        if "cartesian" in spacing:
            manager.cartesian_grid.current_tick_spacing = float(spacing["cartesian"])
        if "polar" in spacing:
            manager.polar_grid.current_radial_spacing = float(spacing["polar"])
        return float(mapper.scale_factor) != previous_scale

    def get_canvas_state(self) -> Dict[str, Any]:
        state = self.get_drawables_state()
        self._prune_plot_derived_bars_from_state(state)
        return self._assemble_canvas_state(state, include_computations=True)

    def get_canvas_state_filtered(
        self,
        drawable_types: Optional[List[str]] = None,
        object_names: Optional[List[str]] = None,
        include_computations: Optional[bool] = True,
    ) -> Dict[str, Any]:
        """
        Return current canvas state with optional drawable/name filtering.

        Empty or missing filters preserve full-state behavior.
        """
        state = self.get_drawables_state()
        self._prune_plot_derived_bars_from_state(state)

        normalized_types = self._normalize_string_list_filter(drawable_types)
        if normalized_types:
            state = self._filter_state_by_drawable_types(state, normalized_types)

        normalized_names = self._normalize_string_list_filter(object_names)
        if normalized_names:
            state = self._filter_state_by_object_names(state, normalized_names)

        return self._assemble_canvas_state(
            state,
            include_computations=(include_computations is not False),
        )

    def _assemble_canvas_state(
        self,
        state: Dict[str, Any],
        include_computations: bool,
    ) -> Dict[str, Any]:
        """Attach shared non-drawable state to a drawable bucket snapshot."""
        cartesian_state = self.get_cartesian2axis_state()
        if cartesian_state is not None:
            state.update(cartesian_state)

        coord_system_state = self.coordinate_system_manager.get_state()
        if coord_system_state:
            state["coordinate_system"] = coord_system_state

        if include_computations and self.computations:
            state["computations"] = self.computations

        return state

    def _normalize_string_list_filter(self, values: Optional[List[str]]) -> List[str]:
        if not isinstance(values, list):
            return []
        normalized: List[str] = []
        for value in values:
            if isinstance(value, str):
                trimmed = value.strip()
                if trimmed:
                    normalized.append(trimmed)
        return normalized

    def _filter_state_by_drawable_types(
        self,
        state: Dict[str, Any],
        requested_types: List[str],
    ) -> Dict[str, Any]:
        allowed_keys = self._resolve_drawable_collection_keys(state, requested_types)
        if not allowed_keys:
            return {}

        filtered: Dict[str, Any] = {}
        for key, value in state.items():
            if key in allowed_keys:
                filtered[key] = value
        return filtered

    def _resolve_drawable_collection_keys(
        self,
        state: Dict[str, Any],
        requested_types: List[str],
    ) -> Set[str]:
        alias_to_key: Dict[str, str] = {}
        for key, value in state.items():
            if not isinstance(value, list):
                continue
            aliases = self._build_collection_aliases(key)
            for alias in aliases:
                alias_to_key[alias] = key

        resolved: Set[str] = set()
        for requested in requested_types:
            requested_alias = self._canonical_filter_token(requested)
            matched_key = alias_to_key.get(requested_alias)
            if matched_key is not None:
                resolved.add(matched_key)
        return resolved

    def _build_collection_aliases(self, collection_key: str) -> Set[str]:
        aliases: Set[str] = set()
        canonical = self._canonical_filter_token(collection_key)
        if canonical:
            aliases.add(canonical)
            if canonical.endswith("ies") and len(canonical) > 3:
                aliases.add(canonical[:-3] + "y")
            if canonical.endswith("s") and len(canonical) > 1:
                aliases.add(canonical[:-1])
        return aliases

    def _canonical_filter_token(self, token: str) -> str:
        return "".join(ch for ch in token.lower() if ch.isalnum())

    def _filter_state_by_object_names(
        self,
        state: Dict[str, Any],
        object_names: List[str],
    ) -> Dict[str, Any]:
        # This method intentionally filters drawable buckets only. Non-drawable
        # metadata (cartesian visibility, coordinate_system, computations) is
        # attached later in _assemble_canvas_state().
        exact_names: Set[str] = set(object_names)
        lower_names: Set[str] = {name.lower() for name in object_names}

        filtered: Dict[str, Any] = {}
        for key, value in state.items():
            if not isinstance(value, list):
                continue
            matched_items: List[Any] = []
            for item in value:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str):
                    continue
                if name in exact_names or name.lower() in lower_names or self._places_any(item, exact_names):
                    matched_items.append(item)
            if matched_items:
                filtered[key] = matched_items
        return filtered

    @staticmethod
    def _places_any(item: Dict[str, Any], names: Set[str]) -> bool:
        """Whether a saved construction record says how one of the named objects was constructed."""
        outputs = item.get("args", {}).get("outputs") if "op" in item.get("args", {}) else None
        return any(reference is not None and reference[1] in names for reference in outputs or [])

    def _prune_plot_derived_bars_from_state(self, state: Dict[str, Any]) -> None:
        """
        Remove derived Bar drawables that can be rebuilt from plot composites.

        Plot tools like plot_distribution (discrete) and plot_bars create many Bar
        drawables for rendering, but those are derived from DiscretePlot/BarsPlot
        parameters and make serialized canvas state extremely verbose.
        """
        try:
            if not isinstance(state, dict):
                return

            bars_state = state.get("Bars")
            if not isinstance(bars_state, list) or not bars_state:
                return

            prefixes = self._collect_plot_derived_bar_prefixes(state)

            if not prefixes:
                return

            kept = self._filter_bars_excluding_prefixes(bars_state, prefixes)

            if kept:
                state["Bars"] = kept
            else:
                state.pop("Bars", None)
        except Exception:
            # Best-effort pruning only; never break callers.
            return

    def _collect_plot_derived_bar_prefixes(self, state: Dict[str, Any]) -> List[str]:
        prefixes: List[str] = []
        for kind in PLOT_KINDS:
            if kind.derived_bars:
                self._append_plot_prefixes(state.get(kind.bucket), prefixes)
        return prefixes

    def _append_plot_prefixes(self, plots_state: Any, prefixes: List[str]) -> None:
        if not isinstance(plots_state, list):
            return
        for item in plots_state:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if isinstance(name, str) and name:
                prefixes.append(derived_bar_prefix(name))

    def _filter_bars_excluding_prefixes(self, bars_state: List[Any], prefixes: List[str]) -> List[Any]:
        kept: List[Any] = []
        for item in bars_state:
            if not isinstance(item, dict):
                kept.append(item)
                continue
            bar_name = item.get("name")
            if not isinstance(bar_name, str):
                kept.append(item)
                continue
            if any(bar_name.startswith(prefix) for prefix in prefixes):
                continue
            kept.append(item)
        return kept

    def get_point(self, x: float, y: float) -> Optional[Point]:
        """Get a point at the specified coordinates"""
        return self.drawable_manager.point_manager.get_point(x, y)

    def get_point_by_name(self, name: str) -> Optional[Point]:
        """Get a point by its name"""
        return self.drawable_manager.point_manager.get_point_by_name(name)

    def get_label_by_name(self, name: str) -> Optional["Drawable"]:
        """Get a label by its name."""
        return cast(Optional["Drawable"], self.drawable_manager.label_manager.get_label_by_name(name))

    def create_point(
        self,
        x: float,
        y: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> Point:
        """Create a point at the specified coordinates"""
        return self.drawable_manager.point_manager.create_point(
            x,
            y,
            name,
            color=color,
            extra_graphics=extra_graphics,
        )

    def create_label(
        self,
        x: float,
        y: float,
        text: str,
        *,
        name: str = "",
        color: Optional[str] = None,
        font_size: Optional[float] = None,
        rotation_degrees: Optional[float] = None,
    ) -> "Drawable":
        """Create a label at the specified coordinates."""
        return self.drawable_manager.label_manager.create_label(
            x,
            y,
            text,
            name=name,
            color=color,
            font_size=font_size,
            rotation_degrees=rotation_degrees,
        )

    def get_segment_by_name(self, name: str) -> Optional["Drawable"]:
        """Get a segment by its name"""
        return self.drawable_manager.segment_manager.get_segment_by_name(name)

    def create_segment(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
        label_text: Optional[str] = None,
        label_visible: Optional[bool] = None,
    ) -> "Drawable":
        """Create a segment between two points"""
        return self.drawable_manager.segment_manager.create_segment(
            x1,
            y1,
            x2,
            y2,
            name,
            color=color,
            extra_graphics=extra_graphics,
            label_text=label_text,
            label_visible=label_visible,
        )

    def create_vector(
        self,
        origin_x: float,
        origin_y: float,
        tip_x: float,
        tip_y: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> "Drawable":
        """Create a vector from origin to tip"""
        return self.drawable_manager.vector_manager.create_vector(
            origin_x,
            origin_y,
            tip_x,
            tip_y,
            name,
            color=color,
            extra_graphics=extra_graphics,
        )

    def get_circle_by_name(self, name: str) -> Optional["Drawable"]:
        """Get a circle by its name"""
        return self.drawable_manager.circle_manager.get_circle_by_name(name)

    def create_circle(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> "Drawable":
        """Create a circle with the specified center and radius"""
        return self.drawable_manager.circle_manager.create_circle(
            center_x,
            center_y,
            radius,
            name,
            color=color,
            extra_graphics=extra_graphics,
        )

    def get_ellipse_by_name(self, name: str) -> Optional["Drawable"]:
        """Get an ellipse by its name"""
        return self.drawable_manager.ellipse_manager.get_ellipse_by_name(name)

    def create_ellipse(
        self,
        center_x: float,
        center_y: float,
        radius_x: float,
        radius_y: float,
        rotation_angle: Optional[float] = 0,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> "Drawable":
        """Create an ellipse with the specified center, radii, and rotation."""
        return self.drawable_manager.ellipse_manager.create_ellipse(
            center_x,
            center_y,
            radius_x,
            radius_y,
            rotation_angle,
            name,
            color=color,
            extra_graphics=extra_graphics,
        )

    def get_function(self, name: str) -> Optional["Drawable"]:
        """Get a function by its name"""
        return self.drawable_manager.function_manager.get_function(name)

    def draw_function(
        self,
        function_string: str,
        name: str,
        left_bound: Optional[float] = None,
        right_bound: Optional[float] = None,
        color: Optional[str] = None,
        undefined_at: Optional[List[float]] = None,
    ) -> "Drawable":
        """Draw a function on the canvas"""
        return self.drawable_manager.function_manager.draw_function(
            function_string,
            name,
            left_bound,
            right_bound,
            color=color,
            undefined_at=undefined_at,
        )

    def draw_piecewise_function(
        self,
        pieces: List[Dict[str, Any]],
        name: Optional[str] = None,
        color: Optional[str] = None,
    ) -> "Drawable":
        """Draw a piecewise function on the canvas."""
        return self.drawable_manager.piecewise_function_manager.draw_piecewise_function(
            pieces,
            name,
            color=color,
        )

    def get_parametric_function(self, name: str) -> Optional["Drawable"]:
        """Get a parametric function by its name."""
        return self.drawable_manager.parametric_function_manager.get_parametric_function(name)

    def draw_parametric_function(
        self,
        x_expression: str,
        y_expression: str,
        name: Optional[str] = None,
        t_min: Optional[float] = 0.0,
        t_max: Optional[float] = None,
        color: Optional[str] = None,
    ) -> "Drawable":
        """Draw a parametric function on the canvas.

        A null t_min means 0 and a null t_max means 2*pi (strict-schema models send null for "not given").
        """
        return self.drawable_manager.parametric_function_manager.draw_parametric_function(
            x_expression,
            y_expression,
            name=name,
            t_min=t_min,
            t_max=t_max,
            color=color,
        )

    # ------------------- Computations -------------------

    def has_computation(self, expression: str) -> bool:
        """Check if a computation with the given expression already exists."""
        return bool(ComputationUtils.has_computation(self.computations, expression))

    def add_computation(self, expression: str, result: Any) -> None:
        """Add a computation to the history if it doesn't already exist."""
        self.computations = ComputationUtils.add_computation(self.computations, expression, result)

    def zoom(self, center_x: float, center_y: float, range_val: float, range_axis: str) -> bool:
        """Center viewport on (center_x, center_y) with specified range on one axis.

        The range applies to the axis specified by range_axis. The other axis
        scales according to the canvas aspect ratio.

        Args:
            center_x: X coordinate to center the viewport on
            center_y: Y coordinate to center the viewport on
            range_val: Half-size for the specified axis
            range_axis: 'x' or 'y' - which axis the range applies to
        """
        left, right, top, bottom = self._compute_zoom_bounds(center_x, center_y, range_val, range_axis)
        self.coordinate_mapper.set_visible_bounds(left, right, top, bottom)
        self._invalidate_cartesian_cache_on_zoom()
        self.draw(apply_zoom=True)
        return True

    def get_zoom_bounds_if_shown(
        self, center_x: float, center_y: float, range_val: float, range_axis: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """The (left, right, top, bottom) that zoom() would show, when the canvas already shows them.

        Compares the scale and pan that zoom() would set with the current ones, each to a
        relative 1e-9, so the check holds at any distance from the origin. Returns None
        when the zoom would change the view or its arguments are invalid.
        """
        mapper = self.coordinate_mapper
        try:
            bounds = self._compute_zoom_bounds(float(center_x), float(center_y), float(range_val), range_axis)
            wanted = mapper.compute_visible_bounds_transform(*bounds)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        current = (float(mapper.scale_factor), float(mapper.offset.x), float(mapper.offset.y))
        if all(math.isclose(a, b, rel_tol=VIEW_RELATIVE_TOLERANCE, abs_tol=1e-12) for a, b in zip(wanted, current)):
            return bounds
        return None

    def _compute_zoom_bounds(
        self, center_x: float, center_y: float, range_val: float, range_axis: str
    ) -> Tuple[float, float, float, float]:
        if range_axis == "x":
            left = center_x - range_val
            right = center_x + range_val
            aspect = self.height / self.width
            y_range = range_val * aspect
            top = center_y + y_range
            bottom = center_y - y_range
            return left, right, top, bottom

        top = center_y + range_val
        bottom = center_y - range_val
        aspect = self.width / self.height
        x_range = range_val * aspect
        left = center_x - x_range
        right = center_x + x_range
        return left, right, top, bottom

    def _invalidate_cartesian_cache_on_zoom(self) -> None:
        if hasattr(self.cartesian2axis, "_invalidate_cache_on_zoom"):
            self.cartesian2axis._invalidate_cache_on_zoom()

    def create_colored_area(
        self,
        drawable1_name: str,
        drawable2_name: Optional[str] = None,
        left_bound: Optional[float] = None,
        right_bound: Optional[float] = None,
        color: Optional[str] = default_area_fill_color,
        opacity: Optional[float] = default_area_opacity,
    ) -> "Drawable":
        """Creates a vertical bounded colored area between two functions, two segments, or a function and a segment"""
        return self.drawable_manager.colored_area_manager.create_colored_area(
            drawable1_name, drawable2_name, left_bound, right_bound, color, opacity
        )

    def create_region_colored_area(
        self,
        *,
        expression: Optional[str] = None,
        triangle_name: Optional[str] = None,
        rectangle_name: Optional[str] = None,
        polygon_segment_names: Optional[List[str]] = None,
        circle_name: Optional[str] = None,
        ellipse_name: Optional[str] = None,
        chord_segment_name: Optional[str] = None,
        arc_clockwise: bool = False,
        resolution: Optional[int] = default_closed_shape_resolution,
        color: Optional[str] = default_area_fill_color,
        opacity: Optional[float] = default_area_opacity,
    ) -> "Drawable":
        """Creates a region colored area from expression or closed shape."""
        return self.drawable_manager.colored_area_manager.create_region_colored_area(
            expression=expression,
            triangle_name=triangle_name,
            rectangle_name=rectangle_name,
            polygon_segment_names=polygon_segment_names,
            circle_name=circle_name,
            ellipse_name=ellipse_name,
            chord_segment_name=chord_segment_name,
            arc_clockwise=arc_clockwise,
            resolution=resolution,
            color=color,
            opacity=opacity,
        )

    def _validate_color_and_opacity(self, color: Optional[str], opacity: Optional[float]) -> bool:
        """Validates both color and opacity values"""
        return bool(StyleUtils.validate_color_and_opacity(color, opacity))

    @property
    def name_generator(self) -> Any:  # NameGenerator
        """Property to access the name generator from the drawable manager"""
        return self.drawable_manager.name_generator

    # Property delegations to CoordinateMapper for backward compatibility
    @property
    def center(self) -> Point:
        """Current viewport center point - delegates to coordinate_mapper.origin"""
        return self.coordinate_mapper.origin

    @center.setter
    def center(self, value: Point) -> None:
        """Set viewport center point - delegates to coordinate_mapper.origin"""
        self.coordinate_mapper.origin = value

    @property
    def scale_factor(self) -> float:
        """Current zoom level - delegates to coordinate_mapper.scale_factor"""
        return float(self.coordinate_mapper.scale_factor)

    @scale_factor.setter
    def scale_factor(self, value: float) -> None:
        """Set zoom level - delegates to coordinate_mapper.scale_factor"""
        self.coordinate_mapper.scale_factor = value

    @property
    def offset(self) -> Point:
        """Current pan offset - delegates to coordinate_mapper.offset"""
        return self.coordinate_mapper.offset

    @offset.setter
    def offset(self, value: Point) -> None:
        """Set pan offset - delegates to coordinate_mapper.offset"""
        self.coordinate_mapper.offset = value

    @property
    def zoom_point(self) -> Point:
        """Current zoom center point - delegates to coordinate_mapper.zoom_point"""
        return self.coordinate_mapper.zoom_point

    @zoom_point.setter
    def zoom_point(self, value: Point) -> None:
        """Set zoom center point - delegates to coordinate_mapper.zoom_point"""
        self.coordinate_mapper.zoom_point = value

    @property
    def zoom_direction(self) -> int:
        """Current zoom direction - delegates to coordinate_mapper.zoom_direction"""
        return int(self.coordinate_mapper.zoom_direction)

    @zoom_direction.setter
    def zoom_direction(self, value: int) -> None:
        """Set zoom direction - delegates to coordinate_mapper.zoom_direction"""
        self.coordinate_mapper.zoom_direction = value

    @property
    def zoom_step(self) -> float:
        """Zoom step size - delegates to coordinate_mapper.zoom_step"""
        return float(self.coordinate_mapper.zoom_step)

    @zoom_step.setter
    def zoom_step(self, value: float) -> None:
        """Set zoom step size - delegates to coordinate_mapper.zoom_step"""
        self.coordinate_mapper.zoom_step = value

    def get_renderer_mode(self) -> str:
        """Return a lowercase string describing the active renderer backend."""
        return self.renderer_mode

    def _resolve_renderer_mode(self, renderer: Optional[RendererProtocol]) -> str:
        if renderer is None:
            return "none"
        mode_from_name = self._resolve_renderer_mode_from_name(renderer.__class__.__name__.lower())
        if mode_from_name is not None:
            return mode_from_name
        module = getattr(renderer, "__module__", "")
        mode_from_module = self._resolve_renderer_mode_from_module(module.lower())
        if mode_from_module is not None:
            return mode_from_module
        return "unknown"

    def _resolve_renderer_mode_from_name(self, name: str) -> Optional[str]:
        return self._resolve_renderer_mode_from_text(name)

    def _resolve_renderer_mode_from_module(self, module_lower: str) -> Optional[str]:
        return self._resolve_renderer_mode_from_text(module_lower)

    def _resolve_renderer_mode_from_text(self, text: str) -> Optional[str]:
        if "canvas2d" in text:
            return "canvas2d"
        if "svg" in text:
            return "svg"
        return None
