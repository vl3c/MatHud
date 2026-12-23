"""
MatHud Point Management System

Manages point creation, retrieval, and deletion operations for geometric visualization.
Points serve as the fundamental building blocks for all other geometric objects.

Core Responsibilities:
    - Point Creation: Creates points at specified coordinates with collision detection
    - Point Retrieval: Efficient lookup by coordinates or name
    - Dependency Management: Handles cascading deletion of dependent objects
    - Extra Graphics: Automatically splits segments and creates new connections

Geometric Integration:
    - Segment Splitting: New points automatically split intersecting segments
    - Connection Creation: Generates appropriate segments between nearby points
    - Coordinate Validation: Ensures point placement follows mathematical constraints
    - Name Generation: Provides systematic naming for mathematical clarity

Dependency Hierarchy:
    - Points are used by: Segments, Vectors, Triangles, Rectangles, Circles, Ellipses
    - Deletion cascades to: All dependent geometric objects
    - Preservation logic: Maintains parent segments when deleting child points

Canvas Integration:
    - State Management: Automatic undo/redo archiving for all point operations
    - Visual Updates: Immediate canvas redrawing after point modifications
    - Extra Graphics: Optional geometric enhancement features

Error Handling:
    - Coordinate Validation: Ensures valid mathematical coordinates
    - Existence Checking: Prevents duplicate points at same location
    - Dependency Safety: Safe deletion with preservation of essential objects
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, cast

from drawables.point import Point
from drawables.undefined import is_undefined
from managers.redraw import redraw_if_enabled
from utils.geometry.points import point_matches_coordinates
from managers.base_drawable_manager import BaseDrawableManager
from managers.edit_policy import EditRule, translate_point_hint
from managers.dependency_removal import get_polygon_segments, is_on_canvas, remove_drawable_with_dependencies
from managers.point_lookup import FoundPoint, find_points, points_at

if TYPE_CHECKING:
    from drawables.drawable import Drawable
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from name_generator.drawable import DrawableNameGenerator


class PointManager(BaseDrawableManager):
    """
    Manages point drawables for a Canvas.

    This class is responsible for:
    - Creating point objects
    - Retrieving point objects by various criteria
    - Deleting point objects
    """

    drawable_type: str = "Point"

    def __init__(
        self,
        canvas: "Canvas",
        drawables_container: "DrawablesContainer",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        """
        Initialize the PointManager.

        Args:
            canvas: The Canvas object this manager is responsible for
            drawables_container: The container for storing drawables
            name_generator: Generator for drawable names
            dependency_manager: Manager for drawable dependencies
            drawable_manager: The main DrawableManager
        """
        super().__init__(
            canvas,
            drawables_container,
            name_generator,
            dependency_manager,
            drawable_manager,
        )

    def get_point(self, x: float, y: float) -> Optional[Point]:
        """
        Get a point at the specified coordinates.

        Searches through all existing points to find one that matches the specified
        coordinates using mathematical tolerance for coordinate matching.

        Args:
            x (float): x-coordinate to search for
            y (float): y-coordinate to search for

        Returns:
            Point: The matching point object, or None if no match is found
        """
        for point in self.drawables.Points:
            if point_matches_coordinates(point, x, y) and not is_undefined(point):
                return point
        return None

    def get_point_by_name(self, name: str) -> Optional[Point]:
        """
        Get a point by its name.

        Searches through all existing points to find one with the specified name.

        Args:
            name (str): The name of the point to find

        Returns:
            Point: The point with the matching name, or None if not found
        """
        result = self._get_by_name(name)
        return cast(Optional[Point], result)

    def create_point(
        self,
        x: float,
        y: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
        distinct: bool = False,
    ) -> Point:
        """
        Create a new point at the specified coordinates

        Args:
            x: x-coordinate
            y: y-coordinate
            name: Optional name for the point
            color: Optional color for the point
            extra_graphics: Whether to create additional graphics (e.g. split segments)
            distinct: Create a new point even where one exists (a point defined by
                parameters only passes through the spot at the current values)

        Returns:
            Point: The newly created point
        """
        # Check if a point already exists at these coordinates (nothing changes, so no archive)
        existing_point = None if distinct else self.get_point(x, y)
        if existing_point:
            return existing_point

        # Archive before creation for undo functionality
        self.canvas.undo_redo_manager.archive()

        # Generate a name
        name = self.name_generator.generate_point_name(name)

        # Create the new point
        color_value = str(color).strip() if color is not None else ""
        if color_value:
            new_point = Point(x=x, y=y, name=name, color=color_value)
        else:
            new_point = Point(x=x, y=y, name=name)

        # Add to drawables
        self.drawables.add(new_point)

        # Handle extra graphics - splits segments and creates connections
        if extra_graphics:
            self.drawable_manager.segment_manager._split_segments_with_point(new_point)
            self.drawable_manager.polygon_manager.create_triangles_from_segments()

        # Draw the point if draw_enabled is True
        redraw_if_enabled(self.canvas)

        return new_point

    def find_points(
        self,
        coordinates: Sequence[Tuple[float, float]],
        requested_name: Optional[str] = "",
    ) -> List[FoundPoint]:
        """The existing points a tool call means by these coordinates (see managers/point_lookup.py).

        Args:
            coordinates: Where the figure's points are to be
            requested_name: The name asked for the figure, which can spell its points
        """
        found: List[FoundPoint] = find_points(self.drawables.Points, coordinates, requested_name)
        return found

    def find_center(self, x: float, y: float, requested_name: Optional[str]) -> FoundPoint:
        """The existing point a call for a circle or an ellipse means by its centre."""
        return self.find_points([(x, y)], requested_name)[0]

    def delete_point(self, x: float, y: float, name: Optional[str] = None) -> bool:
        """
        Delete a point at the specified coordinates, with everything that is built on it.

        Args:
            x (float): x-coordinate of the point to delete
            y (float): y-coordinate of the point to delete
            name (str): The point's name; needed when several points are at the coordinates

        Returns:
            bool: True if the point was found and deleted, False otherwise

        Raises:
            ValueError: If the named point is not at the coordinates, or several points are and
                no name says which
        """
        point = self._point_to_delete(x, y, name)
        return point is not None and self.remove_point(point)

    def _point_to_delete(self, x: float, y: float, name: Optional[str]) -> Optional[Point]:
        found = cast(List[Point], points_at(self.drawables.Points, x, y))
        if name:
            point = self.get_point_by_name(name)
            if point is None and found:
                names = ", ".join(other.name for other in found)
                raise ValueError(f"No point is named '{name}'; at ({x:g}, {y:g}) there is {names}.")
            if point is not None and self.drawable_manager.construction_follower.record_placing(point) is not None:
                return point  # it may have followed since the call was written
            if point is not None and not any(other is point for other in found):
                raise ValueError(f"Point '{name}' is at ({point.x:g}, {point.y:g}), not at ({x:g}, {y:g}).")
            return point
        if len(found) > 1:
            names = ", ".join(point.name for point in found)
            raise ValueError(f"Points {names} are all at ({x:g}, {y:g}); give the name of the one to delete.")
        return found[0] if found else None

    def delete_point_by_name(self, name: str) -> bool:
        """
        Delete a point by its name.

        Finds and removes the point with the specified name, along with all
        dependent geometric objects.

        Args:
            name (str): The name of the point to delete

        Returns:
            bool: True if the point was found and deleted, False otherwise
        """
        point = self.get_point_by_name(name)
        return point is not None and self.remove_point(point)

    def remove_point(self, point: Point) -> bool:
        """Delete this point and everything built on it; other points on the same spot stay."""
        self.canvas.undo_redo_manager.archive()
        self._delete_point_dependencies(point)
        removed = remove_drawable_with_dependencies(self.drawables, self.dependency_manager, point)
        redraw_if_enabled(self.canvas)
        return bool(removed)

    def _delete_point_dependencies(self, point: Point) -> None:
        """Delete everything built on the point, dependents before what they stand on."""
        self._delete_angles_and_arcs_on(point)
        self._delete_polygons_with_vertex(point)
        for segment in [s for s in self.drawables.Segments if s.point1 is point or s.point2 is point]:
            # Deleting an earlier segment can take this one along (its split parts).
            if is_on_canvas(self.drawables, segment):
                self.drawable_manager.segment_manager.remove_segment(segment)
        for vector in self.drawables.Vectors.copy():
            if vector.origin is point or vector.tip is point:
                self.drawable_manager.vector_manager.remove_vector(vector)
        for circle in self.drawables.Circles.copy():
            if circle.center is point:
                self.drawable_manager.circle_manager.delete_circle(circle.name)
        for ellipse in self.drawables.Ellipses.copy():
            if ellipse.center is point:
                self.drawable_manager.ellipse_manager.delete_ellipse(ellipse.name)

    def _delete_angles_and_arcs_on(self, point: Point) -> None:
        for child in cast(List["Drawable"], list(self.dependency_manager.get_children(point))):
            class_name = child.get_class_name()
            if class_name == "Angle":
                # The point's segments go with it; leave the angle's arms to that cascade.
                self.drawable_manager.angle_manager.delete_angle(child.name, delete_unused_arms=False)
            elif class_name == "CircleArc":
                self.drawable_manager.arc_manager.delete_circle_arc(child.name)

    def _delete_polygons_with_vertex(self, point: Point) -> None:
        for polygon in list(self.drawables.iter_polygons()):
            segments = [segment for segment in get_polygon_segments(polygon) if segment is not None]
            if not any(segment.point1 is point or segment.point2 is point for segment in segments):
                continue
            if polygon.name:
                try:
                    self.drawable_manager.colored_area_manager.delete_region_expression_colored_areas_referencing_name(
                        polygon.name,
                        archive=False,
                    )
                except Exception:
                    pass
            remove_drawable_with_dependencies(self.drawables, self.dependency_manager, polygon)

    def is_used(self, point: Point) -> bool:
        """Whether other objects are built on the point."""
        return not self._is_point_solitary(point)

    def _is_point_solitary(self, point: Point) -> bool:
        """Return True when the point has no dependency relationships."""
        parents = set()
        children = set()

        if hasattr(self.dependency_manager, "get_parents"):
            parents = cast(set, self.dependency_manager.get_parents(point))
        if hasattr(self.dependency_manager, "get_children"):
            children = cast(set, self.dependency_manager.get_children(point))

        return not parents and not children

    def _can_bypass_solitary_rules(
        self,
        point: Point,
        rules: Dict[str, EditRule],
        pending_fields: Dict[str, str],
    ) -> bool:
        if set(pending_fields.keys()) != {"name"}:
            return False

        if not self._is_point_only_circle_center(point):
            return False

        return True

    def _is_point_only_circle_center(self, point: Point) -> bool:
        circles = [
            circle for circle in getattr(self.drawables, "Circles", []) if getattr(circle, "center", None) is point
        ]
        if not circles:
            return False

        allowed = set(circles)

        parents = set()
        children = set()
        if hasattr(self.dependency_manager, "get_parents"):
            parents = cast(set, self.dependency_manager.get_parents(point))
        if hasattr(self.dependency_manager, "get_children"):
            children = cast(set, self.dependency_manager.get_children(point))

        return parents.issubset(allowed) and children.issubset(allowed)

    def _rename_dependent_rotational_drawables(self, point: Point) -> None:
        for circle in getattr(self.drawables, "Circles", []):
            if getattr(circle, "center", None) is point and hasattr(circle, "regenerate_name"):
                circle.regenerate_name(self.drawables.names_in_use(exclude=circle))
        for ellipse in getattr(self.drawables, "Ellipses", []):
            if getattr(ellipse, "center", None) is point and hasattr(ellipse, "regenerate_name"):
                ellipse.regenerate_name(self.drawables.names_in_use(exclude=ellipse))

    def _validate_point_policy(self, requested_fields: List[str]) -> Dict[str, EditRule]:
        """Ensure every requested field is allowed by the policy definition."""
        if not self.edit_policy:
            raise ValueError("Edit policy for points is not configured.")

        validated_rules: Dict[str, EditRule] = {}
        for field in requested_fields:
            rule = self.edit_policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for points.")
            validated_rules[field] = rule

        return validated_rules

    def update_point(
        self,
        point_name: str,
        new_name: Optional[str] = None,
        new_x: Optional[float] = None,
        new_y: Optional[float] = None,
        new_color: Optional[str] = None,
    ) -> bool:
        """Update selectable properties of a solitary point."""
        point = self.get_point_by_name(point_name)
        if not point:
            raise ValueError(f"Point '{point_name}' was not found.")

        pending_fields: Dict[str, str] = {}
        if new_name is not None:
            pending_fields["name"] = new_name
        if new_color is not None:
            pending_fields["color"] = new_color
        if new_x is not None or new_y is not None:
            if new_x is None or new_y is None:
                raise ValueError("Updating a point position requires both x and y coordinates.")
            pending_fields["position"] = "position"

        if "position" in pending_fields and self._point_is_locked_center(point):
            raise ValueError(
                f"Point '{point_name}' is the center of a circle or ellipse and must be moved via the appropriate "
                f"update command (update_circle or update_ellipse with new_center_x and new_center_y), or "
                f"{self._move_hint(point, new_x, new_y)}."
            )

        if not pending_fields:
            raise ValueError("Provide at least one property to update.")

        rules = self._validate_point_policy(list(pending_fields.keys()))
        if any(rule.requires_solitary for rule in rules.values()):
            if not self._is_point_solitary(point):
                if not self._can_bypass_solitary_rules(point, rules, pending_fields):
                    message = f"Point '{point_name}' is referenced by other drawables and cannot be edited in place"
                    if "position" in pending_fields:
                        message += f"; {self._move_hint(point, new_x, new_y)}"
                    raise ValueError(message + ".")

        filtered_name = self._compute_updated_name(point, pending_fields)
        new_coordinates = self._compute_updated_coordinates(point, pending_fields, new_x, new_y)
        self._validate_color_request(pending_fields, new_color)

        # Archive once the payload has been validated
        self.canvas.undo_redo_manager.archive()

        if filtered_name is not None:
            point.update_name(filtered_name)
            self._rename_dependent_rotational_drawables(point)

        if new_coordinates is not None:
            x_val, y_val = new_coordinates
            point.clear_definition()  # numbers make a point defined by parameters free
            point.update_position(x_val, y_val)

        if "color" in pending_fields and new_color is not None:
            point.update_color(str(new_color))

        redraw_if_enabled(self.canvas)

        return True

    @staticmethod
    def _move_hint(point: Point, new_x: Optional[float], new_y: Optional[float]) -> str:
        """The translate_object call that moves ``point`` to (new_x, new_y), objects built on it included."""
        if new_x is None or new_y is None:
            return str(translate_point_hint(point.name))
        return str(translate_point_hint(point.name, float(new_x) - float(point.x), float(new_y) - float(point.y)))

    def _point_is_locked_center(self, point: Point) -> bool:
        for circle in getattr(self.drawables, "Circles", []):
            if getattr(circle, "center", None) is point:
                return True
        for ellipse in getattr(self.drawables, "Ellipses", []):
            if getattr(ellipse, "center", None) is point:
                return True
        return False

    def _compute_updated_name(self, original_point: Point, pending_fields: Dict[str, str]) -> Optional[str]:
        if "name" not in pending_fields:
            return None

        candidate = pending_fields["name"]
        filtered_candidate: str = str(
            self.name_generator.filter_string(candidate) if hasattr(self.name_generator, "filter_string") else candidate
        )
        filtered_candidate = filtered_candidate.strip()
        if not filtered_candidate:
            raise ValueError("Point name cannot be empty.")

        existing_point = self.get_point_by_name(filtered_candidate)
        if existing_point and existing_point is not original_point:
            raise ValueError(f"Another point named '{filtered_candidate}' already exists.")
        if filtered_candidate != original_point.name and filtered_candidate in self.drawables.names_in_use(
            exclude=original_point
        ):
            raise ValueError(f"The name '{filtered_candidate}' is already used by another object.")

        return filtered_candidate

    def _compute_updated_coordinates(
        self,
        original_point: Point,
        pending_fields: Dict[str, str],
        new_x: Optional[float],
        new_y: Optional[float],
    ) -> Optional[tuple[float, float]]:
        if "position" not in pending_fields:
            return None

        x_val = float(cast(float, new_x))
        y_val = float(cast(float, new_y))
        self.refuse_taken_place(original_point, x_val, y_val)
        return (x_val, y_val)

    def refuse_taken_place(self, moving: Point, x: float, y: float) -> None:
        """Raise ValueError when another point is where a point is to go.

        One constructed from it (its midpoint with another) does not count: it moves away with it.
        """
        follower = self.drawable_manager.construction_follower
        for other in points_at(self.drawables.Points, x, y):
            if other is not moving and not is_undefined(other) and not follower.depends_on(other, moving):
                raise ValueError(f"Another point already exists at ({x}, {y}).")

    def _validate_color_request(self, pending_fields: Dict[str, str], new_color: Optional[str]) -> None:
        if "color" in pending_fields and (new_color is None or not str(new_color).strip()):
            raise ValueError("Point color cannot be empty.")
