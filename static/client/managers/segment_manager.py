"""
MatHud Segment Management System

Manages line segment creation, retrieval, and deletion with comprehensive geometric integration.
Handles segment operations including point-to-point connections, intersections, and splitting.

Core Responsibilities:
    - Segment Creation: Creates line segments between points with endpoint management
    - Segment Retrieval: Lookup by coordinates, endpoints, or segment names
    - Segment Splitting: Automatic division when new points intersect existing segments
    - Dependency Tracking: Manages relationships with triangles, rectangles, and vectors

Geometric Operations:
    - Point Integration: Automatically creates missing endpoint points
    - Intersection Detection: Identifies and handles segment intersections
    - Splitting Logic: Divides segments while preserving dependent objects
    - Collinearity Handling: Manages segments that share the same line

Advanced Features:
    - Dependency Preservation: Maintains parent-child relationships during operations
    - Connection Finding: Identifies potential new segments from point arrangements
    - Validation: Ensures mathematical validity of segment configurations
    - Name Generation: Systematic naming based on endpoint coordinates

Integration Points:
    - PointManager: Automatic point creation for segment endpoints
    - PolygonManager: Supplies edges for polygon formation
    - VectorManager: Creates underlying segments for vector visualization

State Management:
    - Undo/Redo: Complete state archiving for all segment operations
    - Canvas Updates: Immediate visual feedback for segment modifications
    - Dependency Updates: Cascading updates to dependent geometric objects
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, cast

from drawables.label import Label
from drawables.segment import Segment
from managers.redraw import redraw_if_enabled
from utils.geometry.points import EPSILON
from utils.geometry.segments import is_point_on_segment, segment_has_end_point, segment_matches_coordinates
from managers.base_drawable_manager import BaseDrawableManager
from managers.dependency_removal import get_polygon_segments, is_on_canvas, remove_drawable_with_dependencies
from managers.edit_policy import EditRule
from managers.point_lookup import FoundPoint, is_printed_at, names_spelled_in

if TYPE_CHECKING:
    from drawables.drawable import Drawable
    from drawables.point import Point
    from view.canvas import Canvas
    from managers.drawables_container import DrawablesContainer
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from managers.point_manager import PointManager
    from name_generator.drawable import DrawableNameGenerator


class SegmentManager(BaseDrawableManager):
    """
    Manages segment drawables for a Canvas.

    This class is responsible for:
    - Creating segment objects
    - Retrieving segment objects by various criteria
    - Deleting segment objects
    """

    drawable_type: str = "Segment"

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
        Initialize the SegmentManager.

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

    def get_segment_by_coordinates(self, x1: float, y1: float, x2: float, y2: float) -> Optional[Segment]:
        """
        Get a segment by its endpoint coordinates.

        Searches through all existing segments to find one that matches the specified
        endpoint coordinates using mathematical tolerance for coordinate matching.

        Args:
            x1 (float): x-coordinate of the first endpoint
            y1 (float): y-coordinate of the first endpoint
            x2 (float): x-coordinate of the second endpoint
            y2 (float): y-coordinate of the second endpoint

        Returns:
            Segment: The matching segment object, or None if no match is found
        """
        for segment in self.drawables.Segments:
            if segment_matches_coordinates(segment, x1, y1, x2, y2):
                return segment
        return None

    def get_segment_by_name(self, name: str) -> Optional[Segment]:
        """
        Get a segment by its name.

        Searches through all existing segments to find one with the specified name.

        Args:
            name (str): The name of the segment to find

        Returns:
            Segment: The segment with the matching name, or None if not found
        """
        result = self._get_by_name(name)
        return cast(Optional[Segment], result)

    def get_segment_by_points(self, p1: "Point", p2: "Point") -> Optional[Segment]:
        """The segment between these two point objects, in either direction, or None."""
        for segment in self.drawables.Segments:
            if (segment.point1 is p1 and segment.point2 is p2) or (segment.point1 is p2 and segment.point2 is p1):
                return cast(Segment, segment)
        return None

    def _find_segment(self, ends: List[FoundPoint], coordinates: Sequence[Tuple[float, float]]) -> Optional[Segment]:
        """The segment a create call describes: on the points its name spells, elsewhere at its coordinates."""
        first, second = ends
        start, end = coordinates
        for segment in self.drawables.Segments:
            p1, p2 = segment.point1, segment.point2
            if (first.matches(p1, *start) and second.matches(p2, *end)) or (
                first.matches(p2, *start) and second.matches(p1, *end)
            ):
                return cast(Segment, segment)
        return None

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
    ) -> Segment:
        """
        Create a new segment between the specified points

        Args:
            x1, y1: Coordinates of the first endpoint
            x2, y2: Coordinates of the second endpoint
            name: Optional name for the segment
            color: Optional color for the segment
            extra_graphics: Whether to create additional graphics
            label_text: Optional label text to attach to the segment
            label_visible: Optional visibility flag for the attached label

        Returns:
            Segment: The newly created segment

        Raises:
            ValueError: If both endpoints are the same point
        """
        if abs(x1 - x2) < EPSILON and abs(y1 - y2) < EPSILON:
            raise ValueError(
                f"A segment needs two distinct endpoints; both are at ({x1}, {y1}), which would give a zero-length segment"
            )

        # Archive before creation
        self.canvas.undo_redo_manager.archive()

        # Check if the segment already exists
        coordinates = [(x1, y1), (x2, y2)]
        ends = self.point_manager.find_points(coordinates, name)
        existing_segment = self._find_segment(ends, coordinates)
        if existing_segment:
            return existing_segment

        # Handle point names from segment name, if provided
        point_names: List[str] = ["", ""]
        if name:
            point_names = self.name_generator.split_point_names(name, 2)

        # Create or get the endpoints with proper names
        p1, p2 = [
            end.point or self.point_manager.create_point(x, y, name=point_name, extra_graphics=False)
            for end, (x, y), point_name in zip(ends, coordinates, point_names)
        ]
        segment = self._add_segment(p1, p2, color, label_text, label_visible)

        # Handle extra graphics
        if extra_graphics:
            self.drawable_manager.polygon_manager.create_triangles_from_segments()

        # Draw the segment
        redraw_if_enabled(self.canvas)

        return segment

    def _add_segment(
        self,
        p1: "Point",
        p2: "Point",
        color: Optional[str],
        label_text: Optional[str],
        label_visible: Optional[bool],
    ) -> Segment:
        # Create the segment (math-only; renderer uses canvas as needed)
        color_value = str(color).strip() if color is not None else ""
        sanitized_label_text = Label.validate_text(label_text or "") if label_text is not None else ""
        label_visibility = bool(label_visible) if label_visible is not None else False
        if color_value:
            segment = Segment(
                p1,
                p2,
                color=color_value,
                label_text=sanitized_label_text,
                label_visible=label_visibility,
            )
        else:
            segment = Segment(
                p1,
                p2,
                label_text=sanitized_label_text,
                label_visible=label_visibility,
            )

        # Add to drawables
        self.drawables.add(segment)

        # Register with dependency manager
        self.dependency_manager.analyze_drawable_for_dependencies(segment)

        return segment

    def create_segment_from_points(
        self,
        p1: "Point",
        p2: "Point",
        name: str = "",
        color: Optional[str] = None,
        label_text: Optional[str] = None,
        label_visible: Optional[bool] = None,
    ) -> Segment:
        """Create a segment between two existing Point objects.

        Unlike create_segment, it looks at the point objects and never at their coordinates: a
        segment between other points on the same spots stays and is not reused, and the two
        points may lie on the same spot (a saved segment that has no length at the moment).

        Args:
            p1: The first endpoint Point object
            p2: The second endpoint Point object
            name: Not used; a segment is named after its points
            color: Optional color for the segment
            label_text: Optional label text to attach to the segment
            label_visible: Optional visibility flag for the attached label

        Returns:
            Segment: The new segment, or the one already between these points

        Raises:
            ValueError: If both ends are the same point
        """
        if p1 is p2:
            raise ValueError(f"A segment needs two different points; both ends are '{p1.name}'.")
        existing_segment = self.get_segment_by_points(p1, p2)
        if existing_segment:
            return existing_segment
        segment = self._add_segment(p1, p2, color, label_text, label_visible)
        redraw_if_enabled(self.canvas)
        return segment

    def delete_segment(self, x1: float, y1: float, x2: float, y2: float, name: Optional[str] = None) -> bool:
        """
        Delete a segment by its endpoint coordinates, with everything that is built on it.

        Args:
            x1, y1: Coordinates of the first endpoint
            x2, y2: Coordinates of the second endpoint
            name: The segment's name; needed when several segments are at the coordinates

        Returns:
            bool: True if the segment was deleted, False otherwise

        Raises:
            ValueError: If the named segment is not at the coordinates, or several segments are
                and no name says which
        """
        segment = self._segment_to_delete(x1, y1, x2, y2, name)
        return segment is not None and self.remove_segment(segment)

    def _segment_to_delete(self, x1: float, y1: float, x2: float, y2: float, name: Optional[str]) -> Optional[Segment]:
        found = self._segments_at(x1, y1, x2, y2)
        place = f"({x1:g}, {y1:g}) to ({x2:g}, {y2:g})"
        if name:
            segment = self.get_segment_by_name(name) or self.get_segment_by_name(self._reversed_name(name))
            if segment is None and found:
                names = ", ".join(other.name for other in found)
                raise ValueError(f"No segment is named '{name}'; from {place} there is {names}.")
            if segment is not None and not any(other is segment for other in found):
                p1, p2 = segment.point1, segment.point2
                raise ValueError(
                    f"Segment '{segment.name}' goes from ({p1.x:g}, {p1.y:g}) to ({p2.x:g}, {p2.y:g}), not from {place}."
                )
            return segment
        if len(found) > 1:
            names = ", ".join(segment.name for segment in found)
            raise ValueError(f"Segments {names} all go from {place}; give the name of the one to delete.")
        return found[0] if found else None

    def _segments_at(self, x1: float, y1: float, x2: float, y2: float) -> List[Segment]:
        """Every segment at the coordinates, or else every one whose printed coordinates they are."""
        segments = cast(List[Segment], self.drawables.Segments)
        here = [segment for segment in segments if segment_matches_coordinates(segment, x1, y1, x2, y2)]
        return here or [
            segment
            for segment in segments
            if (is_printed_at(segment.point1, x1, y1) and is_printed_at(segment.point2, x2, y2))
            or (is_printed_at(segment.point1, x2, y2) and is_printed_at(segment.point2, x1, y1))
        ]

    @staticmethod
    def _reversed_name(name: str) -> str:
        """BA for AB: a segment is named after its points in the order they were given."""
        return "".join(reversed(names_spelled_in(name)))

    def remove_segment(self, segment: Segment, delete_children: bool = True, delete_parents: bool = False) -> bool:
        """
        Delete this segment and what is built on it; other segments at the same place stay.

        Args:
            segment: The segment to delete
            delete_children: Whether to delete the segments it was split into
            delete_parents: Whether to delete the segments it is a part of
        """
        # Archive before deletion
        self.canvas.undo_redo_manager.archive()

        # Delete any colored areas that depend on this segment.
        # This keeps region/area drawables from becoming orphaned when a boundary segment is removed.
        try:
            self.drawable_manager.colored_area_manager.delete_colored_areas_for_segment(segment, archive=False)
        except Exception:
            pass

        # Handle deletion of dependent angles using the dependency manager
        dependent_children = self.dependency_manager.get_children(segment)
        for child in cast(List["Drawable"], list(dependent_children)):
            if hasattr(child, "get_class_name") and child.get_class_name() == "Angle":
                print(
                    f"SegmentManager: Segment '{segment.name}' is being deleted. Removing dependent angle '{child.name}'."
                )
                if hasattr(self.drawable_manager, "angle_manager") and self.drawable_manager.angle_manager:
                    # The segment is going; the angle's other arm stays.
                    self.drawable_manager.angle_manager.delete_angle(child.name, delete_unused_arms=False)

        # Also notify AngleManager if a segment is about to be removed (for backward compatibility)
        if hasattr(self.drawable_manager, "angle_manager") and self.drawable_manager.angle_manager:
            self.drawable_manager.angle_manager.handle_segment_removed(segment.name)

        # Handle dependencies by calling the internal method
        self._delete_segment_dependencies(segment, delete_children, delete_parents)

        # Now remove the segment itself
        remove_drawable_with_dependencies(self.drawables, self.dependency_manager, segment)

        redraw_if_enabled(self.canvas)

        return True

    def delete_segment_by_name(self, name: str, delete_children: bool = True, delete_parents: bool = False) -> bool:
        """
        Delete a segment by its name.

        Finds and removes the segment with the specified name, along with
        dependent objects based on the deletion flags.

        Args:
            name (str): The name of the segment to delete
            delete_children (bool): Whether to recursively delete child segments
            delete_parents (bool): Whether to recursively delete parent segments

        Returns:
            bool: True if the segment was found and deleted, False otherwise
        """
        segment = self.get_segment_by_name(name)
        return segment is not None and self.remove_segment(segment, delete_children, delete_parents)

    def update_segment(
        self,
        name: str,
        new_color: Optional[str] = None,
        new_label_text: Optional[str] = None,
        new_label_visible: Optional[bool] = None,
    ) -> bool:
        segment = self._get_segment_or_raise(name)
        pending_fields = self._collect_segment_requested_fields(new_color, new_label_text, new_label_visible)
        self._validate_segment_policy(list(pending_fields.keys()))

        new_color_value = self._normalize_color_request(pending_fields, new_color)
        normalized_label_text = self._normalize_label_text(pending_fields, new_label_text)
        normalized_label_visibility = self._normalize_label_visibility(pending_fields, new_label_visible)

        self.canvas.undo_redo_manager.archive()

        if new_color_value is not None:
            segment.update_color(new_color_value)
        if normalized_label_text is not None:
            segment.update_label_text(normalized_label_text)
        if normalized_label_visibility is not None:
            segment.set_label_visibility(normalized_label_visibility)

        redraw_if_enabled(self.canvas)

        return True

    def _get_segment_or_raise(self, segment_name: str) -> Segment:
        segment = self.get_segment_by_name(segment_name)
        if not segment:
            raise ValueError(f"Segment '{segment_name}' was not found.")
        return segment

    def _collect_segment_requested_fields(
        self,
        new_color: Optional[str],
        new_label_text: Optional[str],
        new_label_visible: Optional[bool],
    ) -> Dict[str, str]:
        pending_fields: Dict[str, str] = {}
        if new_color is not None:
            pending_fields["color"] = "color"
        if new_label_text is not None:
            pending_fields["label_text"] = "label_text"
        if new_label_visible is not None:
            pending_fields["label_visible"] = "label_visible"

        if not pending_fields:
            raise ValueError("Provide at least one property to update.")
        return pending_fields

    def _validate_segment_policy(self, requested_fields: List[str]) -> Dict[str, EditRule]:
        if not self.edit_policy:
            raise ValueError("Edit policy for segments is not configured.")

        validated_rules: Dict[str, EditRule] = {}
        for field in requested_fields:
            rule = self.edit_policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for segments.")
            validated_rules[field] = rule
        return validated_rules

    def _normalize_color_request(
        self,
        pending_fields: Dict[str, str],
        new_color: Optional[str],
    ) -> Optional[str]:
        if "color" not in pending_fields:
            return None
        sanitized = str(new_color).strip() if new_color is not None else ""
        if not sanitized:
            raise ValueError("Segment color cannot be empty.")
        return sanitized

    def _normalize_label_text(
        self,
        pending_fields: Dict[str, str],
        new_label_text: Optional[str],
    ) -> Optional[str]:
        if "label_text" not in pending_fields:
            return None
        result = Label.validate_text("" if new_label_text is None else new_label_text)
        return str(result) if result is not None else None

    def _normalize_label_visibility(
        self,
        pending_fields: Dict[str, str],
        new_label_visible: Optional[bool],
    ) -> Optional[bool]:
        if "label_visible" not in pending_fields:
            return None
        return bool(new_label_visible)

    def _delete_segment_dependencies(
        self, segment: Segment, delete_children: bool = True, delete_parents: bool = False
    ) -> None:
        """
        Delete all geometric objects that depend on the specified segment.

        Handles cascading deletion of dependent objects including child segments,
        parent segments, and the polygons that contain the segment. Vectors on the same
        endpoints are separate objects and are left alone.
        Uses dependency manager for proper relationship tracking.

        Args:
            segment (Segment): The segment being deleted
            delete_children (bool): Whether to recursively delete child segments
            delete_parents (bool): Whether to recursively delete parent segments
        """
        # Handle recursive deletion of children if requested
        if delete_children:
            children = self.dependency_manager.get_all_children(segment)
            # print(f"Handling deletion of {len(children)} children for segment {segment.name}") # Keep commented unless debugging
            for child in cast(List["Drawable"], list(children)):  # Iterate over a copy
                if hasattr(child, "point1") and hasattr(child, "point2"):  # Check if child is segment-like
                    # Unlink child from the current segment being processed
                    self.dependency_manager.unregister_dependency(child=child, parent=segment)

                    # Check if the child still has any other SEGMENT parents remaining
                    parents_of_child = self.dependency_manager.get_parents(child)
                    has_segment_parent = any(
                        hasattr(p, "get_class_name") and p.get_class_name() == "Segment" for p in parents_of_child
                    )

                    # If the child no longer has any segment parents, delete it recursively
                    if not has_segment_parent:
                        self._remove_related_segment(child)
                else:
                    # Handle non-segment children.
                    #
                    # Graph drawables are intentionally registered as children of segments so they can
                    # remove internal references when a segment is deleted (via DrawableDependencyManager.remove_drawable).
                    # They are not part of the segment-splitting child-segment recursion and should be ignored here.
                    child_class = child.get_class_name() if hasattr(child, "get_class_name") else ""
                    if child_class in ("Graph", "DirectedGraph", "UndirectedGraph", "Tree"):
                        continue

                    # Keep this silent for other non-segment children; they are handled by the rest of the deletion
                    # logic (angles, polygons, colored areas).
                    continue

        # Handle recursive deletion of parents if requested
        if delete_parents:
            parents_to_delete = self.dependency_manager.get_all_parents(segment)
            print(f"Handling deletion of {len(parents_to_delete)} parents for segment {segment.name}")
            for parent in cast(List["Drawable"], list(parents_to_delete)):
                if hasattr(parent, "point1") and hasattr(parent, "point2"):
                    self._remove_related_segment(parent)
                else:
                    print(f"Warning: Parent {parent} of {segment.name} is not a segment, cannot recursively delete.")

        # Delete all polygons that contain the segment
        for polygon in list(self.drawables.iter_polygons()):
            polygon_segments = get_polygon_segments(polygon)
            if any(edge is segment for edge in polygon_segments):
                polygon_name = getattr(polygon, "name", "")
                if polygon_name:
                    try:
                        self.drawable_manager.colored_area_manager.delete_region_expression_colored_areas_referencing_name(
                            polygon_name,
                            archive=False,
                        )
                    except Exception:
                        pass
                remove_drawable_with_dependencies(self.drawables, self.dependency_manager, polygon)

    def _remove_related_segment(self, segment: Any) -> None:
        """Delete a split part or a parent, unless an earlier step of the same delete already did."""
        if is_on_canvas(self.drawables, segment):
            self.remove_segment(segment)

    def _split_segments_with_point(self, point: "Point") -> None:
        """
        Split the existing segments that pass through a new point.

        Each of them becomes a parent of the two new segments from the point to its ends,
        through the dependency manager.

        Args:
            point: The new point
        """
        for segment in self.drawables.Segments.copy():
            # No split where the point is on one of the segment's ends
            if segment_has_end_point(segment, point.x, point.y):
                continue
            p1, p2 = segment.point1, segment.point2
            if is_point_on_segment(point.x, point.y, p1.x, p1.y, p2.x, p2.y):
                for end in (p1, p2):
                    self._register_split_part(self.create_segment_from_points(point, end), segment)

    def _register_split_part(self, part: Segment, segment: Segment) -> None:
        """Make a part the child of the segment that was split, and of the segments that one is a part of."""
        self.dependency_manager.register_dependency(child=part, parent=segment)
        for ancestor in self.dependency_manager.get_all_parents(segment):
            if hasattr(ancestor, "get_class_name") and ancestor.get_class_name() == "Segment":
                self.dependency_manager.register_dependency(child=part, parent=ancestor)
