"""Canvas 2D primitive adapter for translating drawing commands.

This module provides the Canvas2DPrimitiveAdapter class that implements the
RendererPrimitives interface for HTML5 Canvas 2D contexts. It handles style
state management, font caching, and efficient batching of drawing operations.

Key Features:
    - Efficient style state tracking to minimize context changes
    - Font string caching with LRU eviction
    - Batched line/polyline drawing (one subpath per polyline) for improved performance
    - Optional JavaScript path-tracing helpers (static/canvas2d_paths.js) so long
      paths are not traced point by point from Brython
    - Deferred text layout for screen-offset labels
    - Telemetry integration for performance monitoring
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from rendering.primitives import (
    FillStyle,
    FontStyle,
    RendererPrimitives,
    StrokeStyle,
    TextAlignment,
)
from rendering.helpers.screen_offset_label_layout import make_label_text_call, solve_dy_with_hide_for_text_calls
from rendering.helpers.shared_label_layout import SharedLabelLayout
from rendering.shared_drawable_renderers import Point2D


class Canvas2DPrimitiveAdapter(RendererPrimitives):
    """RendererPrimitives implementation for HTML5 Canvas 2D.

    Translates abstract drawing commands into Canvas 2D API calls with efficient
    state management to minimize redundant context updates.

    Attributes:
        canvas_el: The canvas DOM element.
        ctx: The 2D rendering context.
        FONT_SIZE_QUANTUM_PX: Font size quantization step for caching.
        MAX_FONT_CACHE_ENTRIES: Maximum entries in font string cache.
    """

    FONT_SIZE_QUANTUM_PX: float = 0.25
    MAX_FONT_CACHE_ENTRIES: int = 512
    _FONT_SIZE_EPS: float = 1e-6

    def __init__(
        self,
        canvas_el: Any,
        *,
        telemetry: Optional[Any] = None,
        label_layout: Optional[SharedLabelLayout] = None,
    ) -> None:
        """Initialize the Canvas 2D primitive adapter.

        Args:
            canvas_el: The canvas element to draw on.
            telemetry: Optional telemetry collector for event tracking.
            label_layout: Places the labels together with those of other layers; None places them alone.
        """
        self.canvas_el = canvas_el
        self._label_layout = label_layout
        self.ctx = canvas_el.getContext("2d")
        self._stroke_state: Dict[str, Any] = {"color": None, "width": None, "line_join": None, "line_cap": None}
        self._fill_state: Dict[str, Any] = {"color": None}
        self._global_alpha: float = 1.0
        self._pending_alpha_reset: bool = False
        self._font_cache: Dict[Tuple[Any, ...], str] = {}
        self._font_cache_keys: List[Tuple[Any, ...]] = []
        self._font_cache_eviction_cursor: int = 0
        self._font_state: Dict[str, Any] = {"font": None}
        self._text_color: Optional[str] = None
        self._text_align: Optional[str] = None
        self._text_baseline: Optional[str] = None
        self._shape_depth: int = 0
        self._batch_depth: int = 0
        self._telemetry = telemetry
        self._line_batch: Optional[Dict[str, Any]] = None
        self._polygon_batch: Optional[Dict[str, Any]] = None
        self._deferred_screen_offset_text_calls: List[Any] = []
        self._js_stroke_paths: Any = None
        self._js_trace_polygons: Any = None
        self._resolve_js_path_helpers()

    def _resolve_js_path_helpers(self) -> None:
        """Use the JS path helpers only when drawing onto a real browser 2D context."""
        try:
            import javascript
            from browser import window

            if not isinstance(self.ctx, javascript.JSObject):
                return
            stroke_paths = getattr(window, "MatHudStrokePaths", None)
            trace_polygons = getattr(window, "MatHudTracePolygons", None)
        except Exception:
            return
        if stroke_paths and trace_polygons:
            self._js_stroke_paths = stroke_paths
            self._js_trace_polygons = trace_polygons

    def _record_event(self, name: str, amount: int = 1) -> None:
        telemetry = self._telemetry
        if telemetry is None or not amount:
            return
        try:
            telemetry.record_adapter_event(name, amount)
        except Exception:
            pass

    def _record_batch_depth(self) -> None:
        telemetry = self._telemetry
        if telemetry is None:
            return
        try:
            telemetry.track_batch_depth(self._batch_depth)
        except Exception:
            pass

    def _coerce_number(self, value: Any) -> Any:
        try:
            num = float(value)
        except Exception:
            return value
        if math.isfinite(num) and num.is_integer():
            return int(num)
        return num

    def _format_px(self, size: Any) -> str:
        if isinstance(size, str):
            stripped = size.strip()
            if stripped.endswith("px"):
                stripped = stripped[:-2]
            if not stripped:
                return "0px"
            try:
                num = float(stripped)
            except Exception:
                return stripped + "px"
        else:
            try:
                num = float(size)
            except Exception:
                return f"{size}px"
        try:
            if math.isfinite(num) and num.is_integer():
                return f"{int(num)}px"
            return f"{num}px"
        except Exception:
            return f"{num}px"

    def _flush_batches(self) -> None:
        """Draw any pending batched lines or polygons so later drawing lands on top."""
        if self._polygon_batch is not None:
            self._flush_polygon_batch()
        if self._line_batch is not None:
            self._flush_line_batch()

    def _prepare_stroke(self, stroke: StrokeStyle, *, include_width: bool = True) -> None:
        self._flush_batches()
        self._apply_stroke_style(stroke, include_width=include_width)

    def _prepare_fill(self, fill: FillStyle) -> None:
        self._flush_batches()
        self._apply_fill_style(fill)

    def _begin_path(self) -> None:
        self.ctx.beginPath()
        self._record_event("begin_path_calls")

    def _stroke_path(self) -> None:
        self.ctx.stroke()
        self._record_event("stroke_calls")

    def _fill_path(self) -> None:
        self.ctx.fill()
        self._record_event("fill_calls")

    def _ensure_text_brush(self, color: str, font: FontStyle, alignment: TextAlignment) -> None:
        # Canvas2D uses a single fillStyle for both filled shapes and text.
        # Keep our cached fill state in sync when rendering text, otherwise later
        # shape fills may incorrectly skip setting fillStyle (eg after zoom redraws).
        current_fill = self._fill_state.get("color")
        if color != current_fill:
            self.ctx.fillStyle = color
            self._fill_state["color"] = color
        self._text_color = color
        font_string = self._resolve_font_string(font)
        if font_string != self._font_state["font"]:
            self.ctx.font = font_string
            self._font_state["font"] = font_string
        if alignment.horizontal and alignment.horizontal != self._text_align:
            self.ctx.textAlign = alignment.horizontal
            self._text_align = alignment.horizontal
        if alignment.vertical and alignment.vertical != self._text_baseline:
            self.ctx.textBaseline = alignment.vertical
            self._text_baseline = alignment.vertical

    def begin_shape(self) -> None:
        self._shape_depth += 1
        self._record_event("begin_shape_calls")

    def end_shape(self) -> None:
        if self._shape_depth:
            self._shape_depth -= 1
        self._reset_alpha_if_needed()
        self._record_event("end_shape_calls")

    def _apply_stroke_style(self, stroke: StrokeStyle, *, include_width: bool = True) -> None:
        if stroke.color != self._stroke_state["color"]:
            self.ctx.strokeStyle = stroke.color
            self._stroke_state["color"] = stroke.color
            self._record_event("stroke_color_changes")
        if include_width:
            normalized_width = self._coerce_number(stroke.width)
            if normalized_width != self._stroke_state["width"]:
                self.ctx.lineWidth = normalized_width
                self._stroke_state["width"] = normalized_width
                self._record_event("stroke_width_changes")
        if stroke.line_join != self._stroke_state["line_join"]:
            if stroke.line_join:
                self.ctx.lineJoin = stroke.line_join
            self._stroke_state["line_join"] = stroke.line_join
            self._record_event("stroke_join_changes")
        if stroke.line_cap != self._stroke_state["line_cap"]:
            if stroke.line_cap:
                self.ctx.lineCap = stroke.line_cap
            self._stroke_state["line_cap"] = stroke.line_cap
            self._record_event("stroke_cap_changes")

    def _apply_fill_style(self, fill: FillStyle) -> None:
        if fill.color != self._fill_state["color"]:
            self.ctx.fillStyle = fill.color
            self._fill_state["color"] = fill.color
            self._record_event("fill_color_changes")
        if fill.opacity is None:
            if self._global_alpha != 1.0:
                self.ctx.globalAlpha = 1.0
                self._global_alpha = 1.0
                self._record_event("alpha_sets")
            self._pending_alpha_reset = False
        else:
            opacity = float(fill.opacity)
            if opacity != self._global_alpha:
                self.ctx.globalAlpha = opacity
                self._global_alpha = opacity
                self._record_event("alpha_sets")
            self._pending_alpha_reset = True

    def stroke_line(self, start: Point2D, end: Point2D, stroke: StrokeStyle, *, include_width: bool = True) -> None:
        self._prepare_stroke(stroke, include_width=include_width)
        self._begin_path()
        self.ctx.moveTo(start[0], start[1])
        self.ctx.lineTo(end[0], end[1])
        self._stroke_path()

    def stroke_polyline(self, points: List[Point2D], stroke: StrokeStyle) -> None:
        if len(points) < 2:
            return
        self._prepare_stroke(stroke)
        self._begin_path()
        self.ctx.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            self.ctx.lineTo(x, y)
        self._stroke_path()

    def stroke_circle(self, center: Point2D, radius: float, stroke: StrokeStyle) -> None:
        self._prepare_stroke(stroke)
        self._begin_path()
        coerced_radius = self._coerce_number(radius)
        self.ctx.arc(center[0], center[1], coerced_radius, 0, 2 * math.pi)
        self._stroke_path()

    def fill_circle(
        self,
        center: Point2D,
        radius: float,
        fill: FillStyle,
        stroke: Optional[StrokeStyle] = None,
        *,
        screen_space: bool = False,
    ) -> None:
        self._prepare_fill(fill)
        self._begin_path()
        coerced_radius = self._coerce_number(radius)
        self.ctx.arc(center[0], center[1], coerced_radius, 0, 2 * math.pi)
        self._fill_path()
        if stroke:
            # FillStyle.opacity should apply to the fill only. Canvas2D globalAlpha affects
            # both fill and stroke, so ensure stroke remains opaque.
            fill_opacity = getattr(fill, "opacity", None)
            if fill_opacity is not None:
                try:
                    fill_opacity_f = float(fill_opacity)
                except Exception:
                    fill_opacity_f = None
                if fill_opacity_f is not None and fill_opacity_f != 1.0:
                    if self._global_alpha != 1.0:
                        self.ctx.globalAlpha = 1.0
                        self._global_alpha = 1.0
                        self._record_event("alpha_sets")
                    self._pending_alpha_reset = False
            self._apply_stroke_style(stroke)
            self._stroke_path()
        self._reset_alpha_if_needed()

    def stroke_ellipse(
        self,
        center: Point2D,
        radius_x: float,
        radius_y: float,
        rotation_rad: float,
        stroke: StrokeStyle,
    ) -> None:
        self._prepare_stroke(stroke)
        self._begin_path()
        rx = self._coerce_number(radius_x)
        ry = self._coerce_number(radius_y)
        self.ctx.ellipse(center[0], center[1], rx, ry, rotation_rad, 0, 2 * math.pi)
        self._stroke_path()

    def fill_polygon(
        self,
        points: List[Point2D],
        fill: FillStyle,
        stroke: Optional[StrokeStyle] = None,
        *,
        screen_space: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if len(points) < 3:
            return
        self._batch_fill_polygon(points, fill, stroke)

    def fill_joined_area(
        self,
        forward: List[Point2D],
        reverse: List[Point2D],
        fill: FillStyle,
    ) -> None:
        if len(forward) < 2 or not reverse:
            return
        points: List[Point2D] = list(forward) + list(reverse)
        self._batch_fill_polygon(points, fill, None, is_joined_area=True)

    def stroke_arc(
        self,
        center: Point2D,
        radius: float,
        start_angle_rad: float,
        end_angle_rad: float,
        sweep_clockwise: bool,
        stroke: StrokeStyle,
        css_class: Optional[str] = None,
        *,
        screen_space: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._prepare_stroke(stroke)
        self._begin_path()
        coerced_radius = self._coerce_number(radius)
        self.ctx.arc(center[0], center[1], coerced_radius, start_angle_rad, end_angle_rad, not sweep_clockwise)
        self._stroke_path()

    def draw_text(
        self,
        text: str,
        position: Point2D,
        font: FontStyle,
        color: str,
        alignment: TextAlignment,
        style_overrides: Optional[Dict[str, Any]] = None,
        *,
        screen_space: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        rotation_rad = 0.0
        rotation_deg = 0.0
        if isinstance(metadata, dict):
            label_meta = metadata.get("label")
            if isinstance(label_meta, dict):
                try:
                    rotation_deg = float(label_meta.get("rotation_degrees", 0.0))
                except Exception:
                    rotation_deg = 0.0
                if math.isfinite(rotation_deg) and rotation_deg != 0.0:
                    rotation_rad = math.radians(rotation_deg)

        if screen_space and rotation_rad == 0.0:
            layout = self._label_layout
            call = make_label_text_call(
                order=len(self._deferred_screen_offset_text_calls) if layout is None else len(layout.calls),
                text=text,
                position=(float(position[0]), float(position[1])),
                font=font,
                color=color,
                alignment=alignment,
                style_overrides=style_overrides,
                metadata=metadata,
            )
            if call is not None:
                self._deferred_screen_offset_text_calls.append(call)
                if layout is not None:
                    layout.add(call)
                return

        self._draw_text_immediate(
            text,
            position,
            font,
            color,
            alignment,
            style_overrides,
            rotation_rad=rotation_rad,
        )

    def _draw_text_immediate(
        self,
        text: str,
        position: Point2D,
        font: FontStyle,
        color: str,
        alignment: TextAlignment,
        style_overrides: Optional[Dict[str, Any]] = None,
        *,
        rotation_rad: float = 0.0,
    ) -> None:
        self._flush_batches()
        self._ensure_text_brush(color, font, alignment)
        if rotation_rad:
            self.ctx.save()
            self.ctx.translate(position[0], position[1])
            self.ctx.rotate(-rotation_rad)
            self.ctx.fillText(text, 0, 0)
            self.ctx.restore()
        else:
            self.ctx.fillText(text, position[0], position[1])
        self._record_event("text_draw_calls")

    def _resolve_font_string(self, font: FontStyle) -> str:
        size_key, size_px = self._quantize_font_size(font.size)
        key = (font.weight or "", size_key, font.family or "")
        cached = self._font_cache.get(key)
        if cached is not None:
            return cached
        size_component = self._format_px(size_px)
        parts: List[str] = []
        if font.weight:
            parts.append(str(font.weight))
        parts.append(size_component)
        if font.family:
            parts.append(font.family)
        font_string = " ".join(parts)
        self._font_cache[key] = font_string
        self._font_cache_keys.append(key)
        self._evict_font_cache_if_needed()
        return font_string

    def _coerce_font_size_float(self, size: Any) -> Optional[float]:
        if isinstance(size, str):
            stripped = size.strip()
            if stripped.endswith("px"):
                stripped = stripped[:-2].strip()
            if not stripped:
                return None
            try:
                return float(stripped)
            except Exception:
                return None
        try:
            return float(size)
        except Exception:
            return None

    def _quantize_font_size(self, size: Any) -> Tuple[Any, Any]:
        size_value = self._coerce_font_size_float(size)
        if size_value is None:
            return size, size
        if not math.isfinite(size_value) or size_value <= 0:
            return size, size
        nearest_int = round(size_value)
        if abs(size_value - nearest_int) <= self._FONT_SIZE_EPS:
            coerced = int(nearest_int)
            return coerced, coerced
        quantum = float(self.FONT_SIZE_QUANTUM_PX)
        if quantum <= 0:
            return size_value, size_value
        k = int(round(size_value / quantum))
        quantized = float(k) * quantum
        nearest_int_q = round(quantized)
        if abs(quantized - nearest_int_q) <= self._FONT_SIZE_EPS:
            coerced_q = int(nearest_int_q)
            return coerced_q, coerced_q
        quantized = round(quantized, 6)
        return quantized, quantized

    def _evict_font_cache_if_needed(self) -> None:
        try:
            max_entries = int(self.MAX_FONT_CACHE_ENTRIES)
        except Exception:
            max_entries = 512
        if max_entries <= 0:
            return
        cache = self._font_cache
        if len(cache) <= max_entries:
            return
        keys = self._font_cache_keys
        cursor = int(self._font_cache_eviction_cursor)
        while len(cache) > max_entries and cursor < len(keys):
            key = keys[cursor]
            cursor += 1
            if key in cache:
                try:
                    del cache[key]
                except Exception:
                    pass
        self._font_cache_eviction_cursor = cursor
        if cursor > 2048 and cursor > (len(keys) // 2):
            self._font_cache_keys = keys[cursor:]
            self._font_cache_eviction_cursor = 0

    def _reset_alpha_if_needed(self, *, force: bool = False) -> None:
        if not (self._pending_alpha_reset or force):
            return
        if not force and (self._shape_depth > 0 or self._batch_depth > 0):
            return
        did_reset = False
        was_pending = self._pending_alpha_reset
        if self._global_alpha != 1.0:
            self.ctx.globalAlpha = 1.0
            self._global_alpha = 1.0
            did_reset = True
        self._pending_alpha_reset = False
        if did_reset or was_pending:
            self._record_event("alpha_resets")

    def begin_frame(self) -> None:
        self._shape_depth = 0
        self._batch_depth = 0
        self._pending_alpha_reset = False
        self._deferred_screen_offset_text_calls = []
        # Segments are drawn with the width in use, which must not come from the frame before
        self.ctx.lineWidth = 1.0
        self._stroke_state["width"] = 1.0
        self._record_event("frame_begin")

    def end_frame(self) -> None:
        self._flush_batches()
        self._reset_alpha_if_needed(force=True)
        deferred = getattr(self, "_deferred_screen_offset_text_calls", None)
        if deferred:
            layout = self._label_layout
            dy_by_group, hidden_groups = (
                solve_dy_with_hide_for_text_calls(deferred) if layout is None else layout.solve()
            )
            for call in deferred:
                if call.group in hidden_groups:
                    continue
                dy = float(dy_by_group.get(call.group, 0.0) or 0.0)
                if dy:
                    pos = (call.position[0], call.position[1] + dy)
                else:
                    pos = call.position
                self._draw_text_immediate(
                    call.text,
                    pos,
                    call.font,
                    call.color,
                    call.alignment,
                    call.style_overrides,
                    rotation_rad=0.0,
                )
            self._deferred_screen_offset_text_calls = []
        self._record_event("frame_end")

    def begin_batch(self, plan: Any = None) -> None:
        self._batch_depth += 1
        self._record_event("begin_batch_calls")
        self._record_batch_depth()

    def end_batch(self, plan: Any = None) -> None:
        self._flush_polygon_batch()
        if self._batch_depth:
            self._batch_depth -= 1
        self._reset_alpha_if_needed()
        self._record_event("end_batch_calls")
        self._record_batch_depth()

    def clear_surface(self) -> None:
        self._flush_batches()
        self.ctx.clearRect(0, 0, self.canvas_el.width, self.canvas_el.height)
        self._record_event("clear_surface_calls")

    def fill_background(self, color: Optional[str]) -> None:
        if not color:
            return
        try:
            self.ctx.save()
            self.ctx.setTransform(1, 0, 0, 1, 0, 0)
            self.ctx.fillStyle = color
            self.ctx.fillRect(0, 0, self.canvas_el.width, self.canvas_el.height)
        except Exception:
            pass
        finally:
            try:
                self.ctx.restore()
            except Exception:
                pass

    def resize_surface(self, width: float, height: float) -> None:
        self._flush_batches()
        self.canvas_el.width = width
        self.canvas_el.height = height
        self.canvas_el.attrs["width"] = str(width)
        self.canvas_el.attrs["height"] = str(height)
        self.canvas_el.style.width = f"{int(width)}px"
        self.canvas_el.style.height = f"{int(height)}px"
        self._record_event("resize_surface_calls")

    def execute_optimized(self, command: Any) -> None:
        op = getattr(command, "op", "")
        if op == "stroke_line":
            self._batch_stroke_line(command)
            return
        if op == "stroke_polyline":
            self._batch_polyline(command)
            return
        if op == "fill_polygon" or op == "fill_joined_area":
            self._batch_fill_polygon_from_command(command)
            return
        self._flush_batches()
        if op == "begin_shape":
            self.begin_shape()
            return
        if op == "end_shape":
            self.end_shape()
            return
        handler = getattr(self, op, None)
        if callable(handler):
            handler(*getattr(command, "args", ()), **getattr(command, "kwargs", {}))

    # ------------------------------------------------------------------
    # Line batching helpers
    # ------------------------------------------------------------------

    def _batch_stroke_line(self, command: Any) -> None:
        args: tuple[Any, ...] = getattr(command, "args", ())
        kwargs = getattr(command, "kwargs", {})
        if len(args) < 3:
            return
        start, end, stroke = args[:3]
        include_width = bool(kwargs.get("include_width", True))
        self._queue_path((start, end), 1, stroke, include_width)

    def _batch_polyline(self, command: Any) -> None:
        args: tuple[Any, ...] = getattr(command, "args", ())
        if len(args) < 2:
            return
        points, stroke = args[:2]
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            return
        # One subpath per polyline keeps line joins intact and avoids per-segment work.
        self._queue_path(points, len(points) - 1, stroke, True)

    def _queue_path(self, path: Any, segment_count: int, stroke: StrokeStyle, include_width: bool) -> None:
        """Queue an open path for batched stroking with other paths of the same style."""
        if self._polygon_batch is not None:
            # Keep draw order: polygons queued earlier must be painted before this line.
            self._flush_polygon_batch()
        batch = self._line_batch
        if batch is None or batch["stroke"] is not stroke or batch["include_width"] != include_width:
            signature = (
                getattr(stroke, "color", None),
                getattr(stroke, "line_join", None),
                getattr(stroke, "line_cap", None),
                getattr(stroke, "width", None) if include_width else None,
                include_width,
            )
            if batch is None or batch["signature"] != signature:
                self._flush_line_batch()
                batch = {
                    "stroke": stroke,
                    "include_width": include_width,
                    "paths": [],
                    "segment_count": 0,
                    "signature": signature,
                }
                self._line_batch = batch
        batch["paths"].append(path)
        batch["segment_count"] += segment_count

    def _flush_line_batch(self) -> None:
        batch = self._line_batch
        if not batch:
            return
        self._line_batch = None
        paths = batch["paths"]
        if not paths:
            return
        self._apply_stroke_style(batch["stroke"], include_width=batch["include_width"])
        js_stroke_paths = self._js_stroke_paths
        if js_stroke_paths is not None:
            js_stroke_paths(self.ctx, paths)
        else:
            ctx = self.ctx
            ctx.beginPath()
            for path in paths:
                first = path[0]
                ctx.moveTo(first[0], first[1])
                for point in path[1:]:
                    ctx.lineTo(point[0], point[1])
            ctx.stroke()
        self._record_event("line_batch_segments", batch["segment_count"])
        self._record_event("begin_path_calls")
        self._record_event("stroke_calls")

    # ------------------------------------------------------------------
    # Polygon batching helpers
    # ------------------------------------------------------------------

    def _batch_fill_polygon_from_command(self, command: Any) -> None:
        args: tuple[Any, ...] = getattr(command, "args", ())
        if not args:
            return
        if command.op == "fill_polygon":
            points, fill, stroke = args[:3]
            self._batch_fill_polygon(points, fill, stroke)
        else:
            forward, reverse, fill = args[:3]
            combined = tuple(forward) + tuple(reverse)
            self._batch_fill_polygon(combined, fill, None, is_joined_area=True)

    def _batch_fill_polygon(
        self,
        points: Any,
        fill: FillStyle,
        stroke: Optional[StrokeStyle],
        *,
        is_joined_area: bool = False,
    ) -> None:
        if len(points) < 3:
            return
        if self._line_batch is not None:
            self._flush_line_batch()
        signature = (
            getattr(fill, "color", None),
            getattr(fill, "opacity", None),
            getattr(stroke, "color", None) if stroke else None,
            getattr(stroke, "width", None) if stroke else None,
            is_joined_area,
        )
        batch = self._polygon_batch
        if batch is None or batch["signature"] != signature:
            self._flush_polygon_batch()
            batch = {
                "fill": fill,
                "stroke": stroke,
                "polygons": [],
                "signature": signature,
                "joined": is_joined_area,
            }
            self._polygon_batch = batch
        batch["polygons"].append(points if isinstance(points, tuple) else tuple(points))

    def _trace_polygons(self, polygons: List[Any], fill: bool) -> int:
        """Fill or stroke each closed polygon as its own path; returns paths drawn."""
        js_trace_polygons = self._js_trace_polygons
        if js_trace_polygons is not None:
            return int(js_trace_polygons(self.ctx, polygons, fill))
        ctx = self.ctx
        drawn = 0
        for polygon in polygons:
            if len(polygon) < 3:
                continue
            ctx.beginPath()
            first = polygon[0]
            ctx.moveTo(first[0], first[1])
            for point in polygon[1:]:
                ctx.lineTo(point[0], point[1])
            ctx.closePath()
            if fill:
                ctx.fill()
            else:
                ctx.stroke()
            drawn += 1
        return drawn

    def _flush_polygon_batch(self) -> None:
        batch = self._polygon_batch
        if not batch:
            return
        self._polygon_batch = None
        fill = batch["fill"]
        stroke = batch["stroke"]
        polygons = batch["polygons"]
        if not polygons:
            return
        self._record_event("polygon_batch_polygons", len(polygons))
        self._apply_fill_style(fill)
        fill_opacity = getattr(fill, "opacity", None)
        filled = self._trace_polygons(polygons, True)
        self._record_event("begin_path_calls", filled)
        self._record_event("fill_calls", filled)
        if stroke:
            # FillStyle.opacity should apply to the fill only. Canvas2D globalAlpha affects
            # both fill and stroke, so ensure stroke remains opaque.
            if fill_opacity is not None:
                try:
                    fill_opacity_f = float(fill_opacity)
                except Exception:
                    fill_opacity_f = None
                if fill_opacity_f is not None and fill_opacity_f != 1.0:
                    if self._global_alpha != 1.0:
                        self.ctx.globalAlpha = 1.0
                        self._global_alpha = 1.0
                        self._record_event("alpha_sets")
                    self._pending_alpha_reset = False

            self._apply_stroke_style(stroke)
            stroked = self._trace_polygons(polygons, False)
            self._record_event("begin_path_calls", stroked)
            self._record_event("stroke_calls", stroked)
        self._reset_alpha_if_needed()
