"""
MatHud Circle Management System

Manages circle creation, retrieval, and deletion operations for geometric visualization.
Handles circle operations with automatic center point management and dependency tracking.

Core Responsibilities:
    - Circle Creation: Creates circles from center coordinates and radius values
    - Circle Retrieval: Lookup by center/radius parameters or circle name
    - Circle Deletion: Safe removal with proper cleanup
    - Center Point Management: Automatic creation and tracking of circle centers

Manager Features:
    - Collision Detection: Checks for existing circles before creation
    - Dependency Tracking: Registers circle relationships with center points
    - State Archiving: Automatic undo/redo state capture before modifications
    - Extra Graphics: Optional creation of related geometric objects

Integration Points:
    - PointManager: Creates and manages circle center points
    - DependencyManager: Tracks circle relationships with center points
    - Canvas: Handles rendering and visual updates
    - DrawableManager: Coordinates with other geometric objects

State Management:
    - Undo/Redo: Complete state archiving for circle operations
    - Canvas Integration: Immediate visual updates after modifications
    - Drawables Container: Proper storage and retrieval through container system

Dependencies:
    - drawables.circle: Circle geometric object
    - Dependency Tracking: Maintains relationships with center points
    - Name Generation: Systematic naming for mathematical clarity
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Dict, List, Optional, cast

from drawables.circle import Circle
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

# A requested name that only names the centre point: one letter with optional primes, or
# capital letters with primes, the names segments and polygons take (see ellipse_manager).
_CENTER_HINT_PATTERN = re.compile(r"^(?:[A-Za-z]'*|(?:[A-Z]'*)+)$")
# A custom circle name: one that area expressions can read.
_CUSTOM_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*$")
# A requested name in the default '<center>(<radius>)' form, as saved workspaces store it,
# with an optional '_<n>' suffix. The radius may be an expression with calls: A(sqrt(b)).
_DEFAULT_NAME_PATTERN = re.compile(r"^[^()]+\(.+\)(?:_\d+)?$")


class CircleManager(BaseDrawableManager):
    """
    Manages circle drawables for a Canvas.

    This class is responsible for:
    - Creating circle objects with center points and radius values
    - Retrieving circle objects by coordinates, parameters, or name
    - Deleting circle objects with proper cleanup and redrawing
    """

    drawable_type: str = "Circle"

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
        Initialize the CircleManager.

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

    def get_circle(self, center_x: float, center_y: float, radius: float) -> Optional[Circle]:
        """
        Get a circle by its center coordinates and radius.

        Args:
            center_x (float): X-coordinate of the circle center
            center_y (float): Y-coordinate of the circle center
            radius (float): Radius of the circle

        Returns:
            Circle: The matching circle object, or None if not found
        """
        circles = self.drawables.Circles
        for circle in circles:
            if circle.center.x == center_x and circle.center.y == center_y and circle.radius == radius:
                return circle
        return None

    def get_circle_by_name(self, name: str) -> Optional[Circle]:
        """
        Get a circle by its name.

        Args:
            name (str): The name of the circle

        Returns:
            Circle: The circle object with the given name, or None if not found
        """
        result = self._get_by_name(name)
        return cast(Optional[Circle], result)

    def create_circle(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
        reuse_existing: bool = True,
        center: Optional["Point"] = None,
    ) -> Circle:
        """
        Create a circle with the specified center and radius.

        Archives canvas state for undo functionality, creates center point if needed,
        and handles dependency registration and canvas redrawing.

        Args:
            center_x (float): X-coordinate of the circle center
            center_y (float): Y-coordinate of the circle center
            radius (float): Radius of the circle
            name (str): Optional name (default: ""). Its letters name the centre point. A
                point name such as "A" or "B'", capital letters such as "AB", or a name
                already in the default '<center>(<radius>)' form gives the circle the
                default name; any other name, such as "c1", becomes the circle's own name
                and is kept through transforms. A custom name uses letters, digits,
                underscores and primes and starts with a letter or an underscore. A name
                in use gets the first free '_<n>' suffix.
            color (str): Optional color for the circle
            extra_graphics (bool): Whether to create additional graphics (default: True)
            reuse_existing (bool): Return an existing circle with the same centre and
                radius instead of creating one (default: True); a workspace restore
                passes False so every saved circle comes back
            center (Point): The centre itself (a workspace restore knows which of several
                points on one spot it is); without it the centre is found or made from
                the coordinates and the name

        Raises:
            ValueError: If a custom name has characters other than those above, or the
                radius is not a positive number

        Returns:
            Circle: The newly created circle object, or existing circle if already present
        """
        if not math.isfinite(float(radius)) or float(radius) <= 0:
            raise ValueError(f"Circle radius must be a positive number, got {radius}.")
        requested_name = str(name or "").strip()
        custom_name = self.custom_name_from_request(requested_name)

        # Archive before creation
        self.canvas.undo_redo_manager.archive()

        # Check if the circle already exists
        found = self.point_manager.find_center(center_x, center_y, "" if custom_name else requested_name)
        if reuse_existing:
            for circle in self.drawables.Circles:
                if found.is_center_of(circle, center_x, center_y) and circle.radius == radius:
                    return cast(Circle, circle)

        # Extract point name from circle name
        point_names: List[str] = self.name_generator.split_point_names(requested_name, 1)

        # Create center point with the correct name
        center = (
            center
            or found.point
            or self.point_manager.create_point(center_x, center_y, point_names[0], extra_graphics=False)
        )

        # Create the circle (math-only)
        color_value = str(color).strip() if color is not None else ""
        if color_value:
            new_circle = Circle(center, radius, color=color_value, name=custom_name)
        else:
            new_circle = Circle(center, radius, name=custom_name)
        self._name_new_circle(new_circle, requested_name)

        # Add to drawables
        self.drawables.add(new_circle)

        # Register dependencies
        self.dependency_manager.analyze_drawable_for_dependencies(new_circle)

        # Handle extra graphics if requested
        if extra_graphics:
            self.drawable_manager.polygon_manager.create_triangles_from_segments()

        # Draw the circle
        redraw_if_enabled(self.canvas)

        return new_circle

    def custom_name_from_request(self, requested_name: str) -> str:
        """The requested name when it names the circle itself; "" when it only hints at the centre.

        Raises:
            ValueError: If a custom name has characters area expressions cannot read
        """
        if not requested_name:
            return ""
        if _CENTER_HINT_PATTERN.match(requested_name) or _DEFAULT_NAME_PATTERN.match(requested_name):
            return ""
        if not _CUSTOM_NAME_PATTERN.match(requested_name):
            raise ValueError(
                f"Circle name '{requested_name}' is not valid: use letters, digits, underscores and "
                "primes, starting with a letter or an underscore (for example 'c1' or 'orbit')."
            )
        return requested_name

    def _name_new_circle(self, circle: Circle, requested_name: str) -> None:
        """Give a new circle a name no other drawable uses.

        A requested default name that fits the circle is kept as it is, so a workspace
        restores an '_<n>' suffix and the colored areas that refer to it.
        """
        taken_names = self.drawables.names_in_use(exclude=circle)
        if circle.has_custom_name:
            circle.name = self.drawables.unique_name(circle.name, exclude=circle)
        elif requested_name not in taken_names and circle.is_default_name(requested_name):
            circle.name = requested_name
        else:
            circle.regenerate_name(taken_names)

    def delete_circle(self, name: str) -> bool:
        """
        Delete a circle by its name.

        Archives canvas state for undo functionality, removes circle from drawables container,
        and triggers canvas redraw.

        Args:
            name (str): The name of the circle to delete

        Returns:
            bool: True if the circle was successfully deleted, False if not found
        """
        circle = self.get_circle_by_name(name)
        if not circle:
            return False

        # Archive before deletion
        self.canvas.undo_redo_manager.archive()

        if hasattr(self.drawable_manager, "arc_manager") and self.drawable_manager.arc_manager:
            self.drawable_manager.arc_manager.handle_circle_removed(name)

        # Delete any colored areas that depend on this circle (region areas, circle segments, etc.).
        try:
            self.drawable_manager.colored_area_manager.delete_colored_areas_for_circle(circle, archive=False)
        except Exception:
            pass

        # Remove from drawables
        removed = remove_drawable_with_dependencies(self.drawables, self.dependency_manager, circle)

        redraw_if_enabled(self.canvas)

        return bool(removed)

    def update_circle(
        self,
        name: str,
        new_color: Optional[str] = None,
        new_center_x: Optional[float] = None,
        new_center_y: Optional[float] = None,
    ) -> bool:
        circle = self._get_circle_or_raise(name)
        if (new_center_x is not None or new_center_y is not None) and circle.center.has_definition:
            raise ValueError(
                f"The centre {circle.center.name} of '{name}' is defined by parameters; change them with "
                f"set_parameter, or first give {circle.center.name} numbers with update_point."
            )
        pending_fields = self._collect_circle_requested_fields(new_color, new_center_x, new_center_y)
        rules = self._validate_circle_policy(list(pending_fields.keys()))
        self._enforce_circle_rules(circle, rules, new_center_x, new_center_y)
        self._validate_color_request(pending_fields, new_color)

        self.canvas.undo_redo_manager.archive()
        self._apply_circle_updates(circle, pending_fields, new_color, new_center_x, new_center_y)

        redraw_if_enabled(self.canvas)

        return True

    def _get_circle_or_raise(self, circle_name: str) -> Circle:
        circle = self.get_circle_by_name(circle_name)
        if not circle:
            raise ValueError(f"Circle '{circle_name}' was not found.")
        return circle

    def _collect_circle_requested_fields(
        self,
        new_color: Optional[str],
        new_center_x: Optional[float],
        new_center_y: Optional[float],
    ) -> Dict[str, str]:
        pending_fields: Dict[str, str] = {}

        if new_color is not None:
            pending_fields["color"] = str(new_color)

        if new_center_x is not None or new_center_y is not None:
            if new_center_x is None or new_center_y is None:
                raise ValueError("Updating a circle center requires both x and y coordinates.")
            pending_fields["center"] = "center"

        if not pending_fields:
            raise ValueError("Provide at least one property to update.")

        return pending_fields

    def _validate_circle_policy(self, requested_fields: List[str]) -> Dict[str, EditRule]:
        if not self.edit_policy:
            raise ValueError("Edit policy for circles is not configured.")

        validated_rules: Dict[str, EditRule] = {}
        for field in requested_fields:
            rule = self.edit_policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for circles.")
            validated_rules[field] = rule

        return validated_rules

    def _enforce_circle_rules(
        self,
        circle: Circle,
        rules: Dict[str, EditRule],
        new_center_x: Optional[float] = None,
        new_center_y: Optional[float] = None,
    ) -> None:
        if "center" in rules and rules["center"].requires_solitary:
            if not self._is_center_point_exclusive(circle):
                raise ValueError(
                    f"Circle '{circle.name}' cannot move its center because that point is referenced by other "
                    f"drawables; {center_move_hint(circle.center, new_center_x, new_center_y)}."
                )

    def _is_center_point_exclusive(self, circle: Circle) -> bool:
        center = circle.center
        parents: set = set()
        children: set = set()

        if hasattr(self.dependency_manager, "get_parents"):
            raw_parents = self.dependency_manager.get_parents(center)
            if raw_parents:
                parents = set(cast(List[object], raw_parents))

        if hasattr(self.dependency_manager, "get_children"):
            raw_children = self.dependency_manager.get_children(center)
            if raw_children:
                children = set(cast(List[object], raw_children))

        parents.discard(circle)
        children.discard(circle)

        return not parents and not children

    def _validate_color_request(
        self,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
    ) -> None:
        if "color" in pending_fields and (new_color is None or not str(new_color).strip()):
            raise ValueError("Circle color cannot be empty.")

    def _apply_circle_updates(
        self,
        circle: Circle,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
        new_center_x: Optional[float],
        new_center_y: Optional[float],
    ) -> None:
        if "color" in pending_fields and new_color is not None:
            circle.update_color(str(new_color))

        if "center" in pending_fields and new_center_x is not None and new_center_y is not None:
            dx = float(new_center_x) - circle.center.x
            dy = float(new_center_y) - circle.center.y
            self.drawable_manager.construction_follower.note_given(circle.center, new_center_x, new_center_y)
            circle.update_center_position(float(new_center_x), float(new_center_y))
            self._move_arcs_with_center(circle, dx, dy)

    def _move_arcs_with_center(self, circle: Circle, dx: float, dy: float) -> None:
        """Shift the endpoints of the circle's arcs with its centre, each endpoint once."""
        seen: set = set()
        for arc in getattr(self.drawables, "CircleArcs", None) or []:
            if getattr(arc, "circle", None) is not circle:
                continue
            for point in (arc.point1, arc.point2):
                if id(point) not in seen:
                    seen.add(id(point))
                    point.translate(dx, dy)
            arc.sync_with_circle()
