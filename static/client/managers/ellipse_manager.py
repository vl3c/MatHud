"""
MatHud Ellipse Management System

Manages ellipse creation, retrieval, and deletion operations for geometric visualization.
Handles ellipse operations with automatic center point management and dependency tracking.

Core Responsibilities:
    - Ellipse Creation: Creates ellipses from center coordinates, radii, and rotation angle
    - Ellipse Retrieval: Lookup by center/radii parameters or ellipse name
    - Ellipse Deletion: Safe removal with proper cleanup
    - Center Point Management: Automatic creation and tracking of ellipse centers
    - Naming: Honours a requested ellipse name and keeps every ellipse name unique

Manager Features:
    - Collision Detection: Reuses an existing ellipse only when centre, radii and orientation all match
    - Dependency Tracking: Registers ellipse relationships with center points
    - State Archiving: Automatic undo/redo state capture before modifications
    - Extra Graphics: Optional creation of related geometric objects

Integration Points:
    - PointManager: Creates and manages ellipse center points
    - DependencyManager: Tracks ellipse relationships with center points
    - Canvas: Handles rendering and visual updates
    - DrawableManager: Coordinates with other geometric objects

State Management:
    - Undo/Redo: Complete state archiving for ellipse operations
    - Canvas Integration: Immediate visual updates after modifications
    - Drawables Container: Proper storage and retrieval through container system

Dependencies:
    - drawables.ellipse: Ellipse geometric object
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

from drawables.ellipse import Ellipse
from managers.base_drawable_manager import BaseDrawableManager
from managers.edit_policy import EditRule, center_move_hint
from managers.dependency_removal import remove_drawable_with_dependencies
from managers.redraw import redraw_if_enabled

if TYPE_CHECKING:
    from drawables.point import Point
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from managers.point_manager import PointManager
    from name_generator.drawable import DrawableNameGenerator

ROTATION_MATCH_TOLERANCE_DEGREES: float = 1e-6


def _require_positive_radius(field_name: str, value: float) -> None:
    """Raise unless the radius is a finite number above zero."""
    radius = float(value)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"Ellipse {field_name} must be a positive number, got {value}.")


# A requested name that only names the centre point: one letter with optional primes, or
# capital letters with primes, the names segments and polygons take (so "ABC" is not an
# ellipse name a triangle could take later).
_CENTER_HINT_PATTERN = re.compile(r"^(?:[A-Za-z]'*|(?:[A-Z]'*)+)$")
# A custom ellipse name: one that area expressions can read.
_CUSTOM_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
# A requested name in the default '<center>(<radius_x>, <radius_y>)' form, as saved workspaces
# store it, with an optional '_<n>' suffix.
_DEFAULT_NAME_PATTERN = re.compile(r"^[^()]+\([^(),]+, [^(),]+\)(?:_\d+)?$")


class EllipseManager(BaseDrawableManager):
    """
    Manages ellipse drawables for a Canvas.

    This class is responsible for:
    - Creating ellipse objects with center points, radii, and rotation angles
    - Retrieving ellipse objects by coordinates, parameters, or name
    - Deleting ellipse objects with proper cleanup and redrawing
    """

    drawable_type: str = "Ellipse"

    def __init__(
        self,
        canvas: "Canvas",
        drawables_container: "DrawablesContainer",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        point_manager: "PointManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        """
        Initialize the EllipseManager.

        Args:
            canvas: The Canvas object this manager is responsible for
            drawables_container: The container for storing drawables
            name_generator: Generator for drawable names
            dependency_manager: Manager for drawable dependencies
            point_manager: Manager for point drawables
            drawable_manager: The main DrawableManager
        """
        super().__init__(
            canvas,
            drawables_container,
            name_generator,
            dependency_manager,
            drawable_manager,
        )
        self.point_manager: "PointManager" = point_manager

    def get_ellipse(
        self,
        center_x: float,
        center_y: float,
        radius_x: float,
        radius_y: float,
        rotation_angle: Optional[float] = None,
    ) -> Optional[Ellipse]:
        """
        Get an ellipse by its center coordinates, radii and (optionally) rotation angle.

        Rotation angles are compared modulo 180 degrees, since an ellipse turned by a
        half revolution is the same shape, and an ellipse with its radii swapped and
        turned by 90 degrees is the same shape too. Radii agree to 1e-12 of their size.
        When the radii are equal the ellipse is a circle and rotation is ignored.

        Args:
            center_x (float): X-coordinate of the ellipse center
            center_y (float): Y-coordinate of the ellipse center
            radius_x (float): Horizontal radius of the ellipse
            radius_y (float): Vertical radius of the ellipse
            rotation_angle (float, optional): Rotation angle in degrees; None matches any rotation

        Returns:
            Ellipse: The matching ellipse object, or None if not found
        """
        for ellipse in self.drawables.Ellipses:
            if ellipse.center.x != center_x or ellipse.center.y != center_y:
                continue
            if self._has_shape(ellipse, radius_x, radius_y, rotation_angle):
                return cast(Ellipse, ellipse)
        return None

    def _has_shape(self, ellipse: Ellipse, radius_x: float, radius_y: float, rotation_angle: Optional[float]) -> bool:
        """Whether the ellipse has these radii and this rotation, or the radii swapped and turned by 90 degrees."""
        if self._radii_match(ellipse, radius_x, radius_y) and self._rotation_matches(ellipse, rotation_angle):
            return True
        swapped_rotation = None if rotation_angle is None else float(rotation_angle) + 90
        return self._radii_match(ellipse, radius_y, radius_x) and self._rotation_matches(ellipse, swapped_rotation)

    @staticmethod
    def _radii_match(ellipse: Ellipse, radius_x: float, radius_y: float) -> bool:
        return math.isclose(ellipse.radius_x, float(radius_x), rel_tol=1e-12) and math.isclose(
            ellipse.radius_y, float(radius_y), rel_tol=1e-12
        )

    def _rotation_matches(self, ellipse: Ellipse, rotation_angle: Optional[float]) -> bool:
        if rotation_angle is None or math.isclose(ellipse.radius_x, ellipse.radius_y, rel_tol=1e-12):
            return True
        difference = (float(rotation_angle) - float(ellipse.rotation_angle)) % 180
        return min(difference, 180 - difference) <= ROTATION_MATCH_TOLERANCE_DEGREES

    def get_ellipse_by_name(self, name: str) -> Optional[Ellipse]:
        """
        Get an ellipse by its name.

        Args:
            name (str): The name of the ellipse

        Returns:
            Ellipse: The ellipse object with the given name, or None if not found
        """
        result = self._get_by_name(name)
        return cast(Optional[Ellipse], result)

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
        reuse_existing: bool = True,
        center: Optional["Point"] = None,
    ) -> Ellipse:
        """
        Create an ellipse with the specified center, radii, and rotation angle.

        Archives canvas state for undo functionality, creates center point if needed,
        and handles dependency registration and canvas redrawing.

        Args:
            center_x (float): X-coordinate of the ellipse center
            center_y (float): Y-coordinate of the ellipse center
            radius_x (float): Horizontal radius of the ellipse
            radius_y (float): Vertical radius of the ellipse
            rotation_angle (float): Rotation angle in degrees (default: 0). None (strict-schema
                models send null for "not given") means 0
            name (str): Optional name (default: ""). Its letters name the centre point. A
                point name such as "A" or "B'", capital letters such as "AB", or a name
                already in the default '<center>(<radius_x>, <radius_y>)' form gives the
                ellipse the default name; any other name, such as "E1", becomes the
                ellipse's own name and is kept through transforms. A custom name uses
                letters, digits, underscores and primes and starts with a letter or an
                underscore. A name in use gets the first free '_<n>' suffix.
            color (str): Optional color for the ellipse
            extra_graphics (bool): Whether to create additional graphics (default: True)
            reuse_existing (bool): Return an existing ellipse with the same centre, radii
                and orientation instead of creating one (default: True); a workspace
                restore passes False so every saved ellipse comes back
            center (Point): The centre itself (a workspace restore knows which of several
                points on one spot it is); without it the centre is found or made from
                the coordinates and the name

        Raises:
            ValueError: If a custom name has characters other than those above, or a
                radius is not a positive number

        Returns:
            Ellipse: The newly created ellipse object, or the existing ellipse with the
                same centre, radii and orientation if one is already present
        """
        _require_positive_radius("radius_x", radius_x)
        _require_positive_radius("radius_y", radius_y)
        rotation_angle = 0 if rotation_angle is None else rotation_angle
        requested_name = str(name or "").strip()
        custom_name = self._custom_name_from_request(requested_name)

        # Archive before creation
        self.canvas.undo_redo_manager.archive()

        # Check if the ellipse already exists
        center_hint = "" if custom_name else requested_name
        found = self.point_manager.find_center(center_x, center_y, center_hint, min(radius_x, radius_y))
        if reuse_existing:
            for ellipse in self.drawables.Ellipses:
                if found.is_center_of(ellipse, center_x, center_y) and self._has_shape(
                    ellipse, radius_x, radius_y, rotation_angle
                ):
                    return cast(Ellipse, ellipse)

        # Extract point name from ellipse name
        point_names: List[str] = self.name_generator.split_point_names(requested_name, 1)

        # Create center point with the correct name
        center = (
            center
            or found.point
            or self.point_manager.create_point(center_x, center_y, point_names[0], extra_graphics=False)
        )

        # Create the ellipse (math-only)
        color_value = str(color).strip() if color is not None else ""
        if color_value:
            new_ellipse = Ellipse(
                center,
                radius_x,
                radius_y,
                rotation_angle=rotation_angle,
                color=color_value,
                name=custom_name,
            )
        else:
            new_ellipse = Ellipse(center, radius_x, radius_y, rotation_angle=rotation_angle, name=custom_name)
        self._name_new_ellipse(new_ellipse, requested_name)

        # Add to drawables
        self.drawables.add(new_ellipse)

        # Register dependencies
        self.dependency_manager.analyze_drawable_for_dependencies(new_ellipse)

        # Handle extra graphics if requested
        if extra_graphics:
            self.drawable_manager.polygon_manager.create_triangles_from_segments()

        # Draw the ellipse
        redraw_if_enabled(self.canvas)

        return new_ellipse

    def _custom_name_from_request(self, requested_name: str) -> str:
        """The requested name when it names the ellipse itself; "" when it only hints at the centre.

        Raises:
            ValueError: If a custom name has characters area expressions cannot read
        """
        if not requested_name:
            return ""
        if _CENTER_HINT_PATTERN.match(requested_name) or _DEFAULT_NAME_PATTERN.match(requested_name):
            return ""
        if not _CUSTOM_NAME_PATTERN.match(requested_name):
            raise ValueError(
                f"Ellipse name '{requested_name}' is not valid: use letters, digits, underscores and "
                "primes, starting with a letter or an underscore (for example 'E1' or 'orbit')."
            )
        return requested_name

    def _name_new_ellipse(self, ellipse: Ellipse, requested_name: str) -> None:
        """Give a new ellipse a name no other drawable uses.

        A requested default name that fits the ellipse is kept as it is, so a workspace
        restores an '_<n>' suffix and the colored areas that refer to it.
        """
        taken_names = self.drawables.names_in_use(exclude=ellipse)
        if ellipse.has_custom_name:
            ellipse.name = Ellipse.unique_name(ellipse.name, taken_names)
        elif requested_name not in taken_names and ellipse.is_default_name(requested_name):
            ellipse.name = requested_name
        else:
            ellipse.regenerate_name(taken_names)

    def refresh_ellipse_name(self, ellipse: Ellipse) -> None:
        """Regenerate a default name after the geometry changed, avoiding names in use."""
        ellipse.regenerate_name(self.drawables.names_in_use(exclude=ellipse))

    def delete_ellipse(self, name: str) -> bool:
        """
        Delete an ellipse by its name.

        Archives canvas state for undo functionality, removes ellipse from drawables container,
        and triggers canvas redraw.

        Args:
            name (str): The name of the ellipse to delete

        Returns:
            bool: True if the ellipse was successfully deleted, False if not found
        """
        ellipse = self.get_ellipse_by_name(name)
        if not ellipse:
            return False

        # Archive before deletion
        self.canvas.undo_redo_manager.archive()

        # Delete any colored areas that depend on this ellipse (region areas, ellipse segments, etc.).
        try:
            self.drawable_manager.colored_area_manager.delete_colored_areas_for_ellipse(ellipse, archive=False)
        except Exception:
            pass

        # Remove from drawables
        removed = remove_drawable_with_dependencies(self.drawables, self.dependency_manager, ellipse)

        redraw_if_enabled(self.canvas)

        return bool(removed)

    def update_ellipse(
        self,
        name: str,
        new_color: Optional[str] = None,
        new_radius_x: Optional[float] = None,
        new_radius_y: Optional[float] = None,
        new_rotation_angle: Optional[float] = None,
        new_center_x: Optional[float] = None,
        new_center_y: Optional[float] = None,
    ) -> bool:
        ellipse = self._get_ellipse_or_raise(name)
        center: Any = getattr(ellipse, "center", None)
        if (new_center_x is not None or new_center_y is not None) and getattr(center, "has_definition", False):
            raise ValueError(
                f"The centre {center.name} of '{name}' is defined by parameters; change them with "
                f"set_parameter, or first give {center.name} numbers with update_point."
            )
        pending_fields = self._collect_ellipse_requested_fields(
            new_color, new_radius_x, new_radius_y, new_rotation_angle, new_center_x, new_center_y
        )
        rules = self._validate_ellipse_policy(list(pending_fields.keys()))
        self._enforce_ellipse_rules(ellipse, rules, pending_fields, new_center_x, new_center_y)
        self._validate_color_request(pending_fields, new_color)
        self._validate_radius_request("radius_x", pending_fields, new_radius_x)
        self._validate_radius_request("radius_y", pending_fields, new_radius_y)

        self.canvas.undo_redo_manager.archive()
        self._apply_ellipse_updates(
            ellipse,
            pending_fields,
            new_color,
            new_radius_x,
            new_radius_y,
            new_rotation_angle,
            new_center_x,
            new_center_y,
        )

        redraw_if_enabled(self.canvas)

        return True

    def _get_ellipse_or_raise(self, ellipse_name: str) -> Ellipse:
        ellipse = self.get_ellipse_by_name(ellipse_name)
        if not ellipse:
            raise ValueError(f"Ellipse '{ellipse_name}' was not found.")
        return ellipse

    def _collect_ellipse_requested_fields(
        self,
        new_color: Optional[str],
        new_radius_x: Optional[float],
        new_radius_y: Optional[float],
        new_rotation_angle: Optional[float],
        new_center_x: Optional[float],
        new_center_y: Optional[float],
    ) -> Dict[str, str]:
        pending_fields: Dict[str, str] = {}

        if new_color is not None:
            pending_fields["color"] = str(new_color)

        if new_radius_x is not None:
            pending_fields["radius_x"] = "radius_x"

        if new_radius_y is not None:
            pending_fields["radius_y"] = "radius_y"

        if new_rotation_angle is not None:
            pending_fields["rotation_angle"] = "rotation_angle"

        if new_center_x is not None or new_center_y is not None:
            if new_center_x is None or new_center_y is None:
                raise ValueError("Updating an ellipse center requires both x and y coordinates.")
            pending_fields["center"] = "center"

        if not pending_fields:
            raise ValueError("Provide at least one property to update.")

        return pending_fields

    def _validate_ellipse_policy(self, requested_fields: List[str]) -> Dict[str, EditRule]:
        if not self.edit_policy:
            raise ValueError("Edit policy for ellipses is not configured.")

        validated_rules: Dict[str, EditRule] = {}
        for field in requested_fields:
            rule = self.edit_policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for ellipses.")
            validated_rules[field] = rule

        return validated_rules

    def _enforce_ellipse_rules(
        self,
        ellipse: Ellipse,
        rules: Dict[str, EditRule],
        pending_fields: Dict[str, str],
        new_center_x: Optional[float] = None,
        new_center_y: Optional[float] = None,
    ) -> None:
        # Moving the center point moves the ellipse with everything built on it: a working
        # alternative for a center move (not for radii or rotation).
        hint = f"; {center_move_hint(ellipse.center, new_center_x, new_center_y)}" if "center" in pending_fields else ""
        if any(rule.requires_solitary for rule in rules.values()):
            if not self._is_ellipse_solitary(ellipse):
                raise ValueError(
                    f"Ellipse '{ellipse.name}' is referenced by other drawables and cannot be edited in place{hint}."
                )

        if "center" in pending_fields:
            if not self._is_center_point_exclusive(ellipse):
                raise ValueError(
                    f"Ellipse '{ellipse.name}' cannot move its center because that point is referenced by other "
                    f"drawables{hint}."
                )

    def _is_ellipse_solitary(self, ellipse: Ellipse) -> bool:
        parents = set()
        children = set()
        if hasattr(self.dependency_manager, "get_parents"):
            raw_parents = self.dependency_manager.get_parents(ellipse)
            if raw_parents:
                parents = set(raw_parents)
        if hasattr(self.dependency_manager, "get_children"):
            raw_children = self.dependency_manager.get_children(ellipse)
            if raw_children:
                children = set(raw_children)

        parents.discard(ellipse.center)

        return not parents and not children

    def _is_center_point_exclusive(self, ellipse: Ellipse) -> bool:
        center = ellipse.center
        parents = set()
        children = set()
        if hasattr(self.dependency_manager, "get_parents"):
            raw_parents = self.dependency_manager.get_parents(center)
            if raw_parents:
                parents = set(raw_parents)
        if hasattr(self.dependency_manager, "get_children"):
            raw_children = self.dependency_manager.get_children(center)
            if raw_children:
                children = set(raw_children)

        parents.discard(ellipse)
        children.discard(ellipse)

        return not parents and not children

    def _validate_color_request(
        self,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
    ) -> None:
        if "color" in pending_fields and (new_color is None or not str(new_color).strip()):
            raise ValueError("Ellipse color cannot be empty.")

    def _validate_radius_request(
        self,
        field_name: str,
        pending_fields: Dict[str, str],
        new_value: Optional[float],
    ) -> None:
        if field_name not in pending_fields:
            return

        if new_value is None:
            raise ValueError(f"Ellipse {field_name} requires a numeric value.")

        if float(new_value) <= 0:
            raise ValueError(f"Ellipse {field_name} must be greater than zero.")

    def _apply_ellipse_updates(
        self,
        ellipse: Ellipse,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
        new_radius_x: Optional[float],
        new_radius_y: Optional[float],
        new_rotation_angle: Optional[float],
        new_center_x: Optional[float],
        new_center_y: Optional[float],
    ) -> None:
        if "color" in pending_fields and new_color is not None:
            ellipse.update_color(str(new_color))

        if "radius_x" in pending_fields and new_radius_x is not None:
            ellipse.update_radius_x(float(new_radius_x))

        if "radius_y" in pending_fields and new_radius_y is not None:
            ellipse.update_radius_y(float(new_radius_y))

        if "rotation_angle" in pending_fields and new_rotation_angle is not None:
            ellipse.update_rotation_angle(float(new_rotation_angle))

        if "center" in pending_fields and new_center_x is not None and new_center_y is not None:
            ellipse.update_center_position(float(new_center_x), float(new_center_y))

        self.refresh_ellipse_name(ellipse)
