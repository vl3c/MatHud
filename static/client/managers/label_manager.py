"""
MatHud Label Management System

Handles creation, retrieval, and deletion of label drawables. Labels store
math-space anchored annotations and participate in undo/redo flows like other
drawables.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, cast

from constants import default_color, default_label_font_size
from drawables.label import Label
from managers.base_drawable_manager import BaseDrawableManager
from managers.edit_policy import EditRule
from managers.redraw import redraw_if_enabled

if TYPE_CHECKING:
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from name_generator.drawable import DrawableNameGenerator


# How much further out than just reaching an off-screen label it keeps its full size.
_ZOOM_OUT_ROOM = 2.0


class LabelManager(BaseDrawableManager):
    """Manages label drawables for a Canvas."""

    drawable_type: str = "Label"

    def __init__(
        self,
        canvas: "Canvas",
        drawables_container: "DrawablesContainer",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        super().__init__(
            canvas,
            drawables_container,
            name_generator,
            dependency_manager,
            drawable_manager,
        )

    def get_label_by_name(self, name: str) -> Optional[Label]:
        result = self._get_by_name(name)
        return cast(Optional[Label], result)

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
    ) -> Label:
        self.canvas.undo_redo_manager.archive()
        sanitized_name = name.strip() if isinstance(name, str) else ""
        resolved_name = self.name_generator.generate_label_name(sanitized_name or None)
        resolved_color = str(color) if color else default_color
        resolved_font_size = float(font_size) if font_size is not None else float(default_label_font_size)
        label = Label(
            x,
            y,
            text,
            name=resolved_name,
            color=resolved_color,
            font_size=resolved_font_size,
            rotation_degrees=rotation_degrees,
            reference_scale_factor=self._reference_scale(float(x), float(y)),
        )
        self.drawables.add(label)
        redraw_if_enabled(self.canvas)
        return label

    def _reference_scale(self, x: float, y: float) -> Optional[float]:
        """The zoom level at which a label at (x, y) has its full size: further out it shrinks.

        That is the current zoom level. A label outside the view gets the level that zooming
        out to reach it takes, with room to spare, so that it is readable once it is seen.
        """
        mapper = getattr(self.canvas, "coordinate_mapper", None)
        scale = getattr(mapper, "scale_factor", None)
        if mapper is None or not isinstance(scale, (int, float)):
            return None
        try:
            bounds = mapper.get_visible_bounds()
        except Exception:
            return float(scale)
        reach_x = _reach(x, bounds["left"], bounds["right"])
        reach_y = _reach(y, bounds["bottom"], bounds["top"])
        reach = max(reach_x, reach_y)
        return float(scale) if reach <= 1.0 else float(scale) / (reach * _ZOOM_OUT_ROOM)

    def delete_label(self, name: str) -> bool:
        label = self.get_label_by_name(name)
        if label is None:
            return False
        self.canvas.undo_redo_manager.archive()
        removed = self.drawables.remove(label)
        if removed:
            redraw_if_enabled(self.canvas)
        return bool(removed)

    def update_label(
        self,
        name: str,
        new_text: Optional[str] = None,
        new_x: Optional[float] = None,
        new_y: Optional[float] = None,
        new_color: Optional[str] = None,
        new_font_size: Optional[float] = None,
        new_rotation_degrees: Optional[float] = None,
    ) -> bool:
        label = self.get_label_by_name(name)
        if not label:
            raise ValueError(f"Label '{name}' was not found.")

        pending_fields = self._collect_label_requested_fields(
            new_text,
            new_color,
            new_x,
            new_y,
            new_font_size,
            new_rotation_degrees,
        )
        self._validate_label_policy(list(pending_fields.keys()))

        normalized_text = self._normalize_label_text(pending_fields, new_text)
        new_coordinates = self._compute_label_coordinates(pending_fields, new_x, new_y)
        sanitized_color = self._normalize_color_value(pending_fields, new_color)
        normalized_font_size = self._normalize_font_size(pending_fields, new_font_size)
        normalized_rotation = self._normalize_rotation(pending_fields, new_rotation_degrees)

        self.canvas.undo_redo_manager.archive()

        if normalized_text is not None:
            label.update_text(normalized_text)

        if new_coordinates is not None:
            label.update_position(*new_coordinates)

        if sanitized_color is not None:
            label.update_color(sanitized_color)

        if normalized_font_size is not None:
            label.update_font_size(normalized_font_size)

        if normalized_rotation is not None:
            label.update_rotation(normalized_rotation)

        redraw_if_enabled(self.canvas)

        return True

    def _collect_label_requested_fields(
        self,
        new_text: Optional[str],
        new_color: Optional[str],
        new_x: Optional[float],
        new_y: Optional[float],
        new_font_size: Optional[float],
        new_rotation_degrees: Optional[float],
    ) -> Dict[str, str]:
        pending_fields: Dict[str, str] = {}

        if new_text is not None:
            pending_fields["text"] = "text"
        if new_color is not None:
            pending_fields["color"] = "color"
        if new_x is not None or new_y is not None:
            if new_x is None or new_y is None:
                raise ValueError("Updating a label position requires both x and y coordinates.")
            pending_fields["position"] = "position"
        if new_font_size is not None:
            pending_fields["font_size"] = "font_size"
        if new_rotation_degrees is not None:
            pending_fields["rotation"] = "rotation"

        if not pending_fields:
            raise ValueError("Provide at least one property to update.")

        return pending_fields

    def _validate_label_policy(self, requested_fields: List[str]) -> Dict[str, EditRule]:
        if not self.edit_policy:
            raise ValueError("Edit policy for labels is not configured.")

        validated_rules: Dict[str, EditRule] = {}
        for field in requested_fields:
            rule = self.edit_policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for labels.")
            validated_rules[field] = rule
        return validated_rules

    def _normalize_label_text(
        self,
        pending_fields: Dict[str, str],
        new_text: Optional[str],
    ) -> Optional[str]:
        if "text" not in pending_fields:
            return None
        return Label.validate_text("" if new_text is None else new_text)

    def _compute_label_coordinates(
        self,
        pending_fields: Dict[str, str],
        new_x: Optional[float],
        new_y: Optional[float],
    ) -> Optional[tuple[float, float]]:
        if "position" not in pending_fields:
            return None
        return (float(cast(float, new_x)), float(cast(float, new_y)))

    def _normalize_color_value(
        self,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
    ) -> Optional[str]:
        if "color" not in pending_fields:
            return None
        sanitized = str(new_color).strip() if new_color is not None else ""
        if not sanitized:
            raise ValueError("Label color cannot be empty.")
        return sanitized

    def _normalize_font_size(
        self,
        pending_fields: Dict[str, str],
        new_font_size: Optional[float],
    ) -> Optional[float]:
        if "font_size" not in pending_fields:
            return None
        numeric = float(cast(float, new_font_size))
        if numeric <= 0:
            raise ValueError("Label font size must be positive.")
        return numeric

    def _normalize_rotation(
        self,
        pending_fields: Dict[str, str],
        new_rotation_degrees: Optional[float],
    ) -> Optional[float]:
        if "rotation" not in pending_fields:
            return None
        numeric = float(cast(float, new_rotation_degrees))
        if not math.isfinite(numeric):
            raise ValueError("Label rotation must be a finite number.")
        return numeric


def _reach(value: float, low: float, high: float) -> float:
    """How far ``value`` is from the middle of low..high, in halves of that span (over 1 is outside)."""
    half = (high - low) / 2.0
    return abs(value - (low + high) / 2.0) / half if half > 0 else 0.0
