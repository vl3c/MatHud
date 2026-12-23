"""
MatHud Vector Management System

Manages vector creation, retrieval, and deletion for directed line segment visualization.
Handles vector operations with automatic point and segment management.

Core Responsibilities:
    - Vector Creation: Creates directed line segments from origin to tip points
    - Vector Retrieval: Lookup by origin/tip coordinates with mathematical precision
    - Vector Deletion: Safe removal with underlying segment cleanup
    - Point Integration: Automatic creation and management of endpoint points

Vector Properties:
    - Direction: Maintains explicit origin and tip point relationships
    - Visualization: Renders with directional arrows and proper styling
    - Mathematical Accuracy: Preserves vector mathematics with coordinate precision
    - Naming: Systematic naming based on endpoint coordinates or custom names

Integration Points:
    - PointManager: Creates and manages origin and tip points
    - SegmentManager: Creates underlying line segments for vector visualization
    - DrawableManager: Coordinates with other geometric objects
    - Canvas: Handles rendering and visual updates

Advanced Features:
    - Extra Graphics: Optional creation of related geometric objects
    - Dependency Management: Tracks relationships with underlying segments
    - State Preservation: Maintains vector integrity during operations
    - Cleanup Logic: Intelligent removal of unused segments during deletion

Mathematical Context:
    - Vector Mathematics: Supports standard vector operations and properties
    - Coordinate System: Works within canvas coordinate space
    - Precision Handling: Uses mathematical tolerance for coordinate matching
    - Geometric Relationships: Integrates with other geometric constructions
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, cast

from drawables.vector import Vector
from managers.base_drawable_manager import BaseDrawableManager
from managers.dependency_removal import remove_drawable_with_dependencies
from managers.point_lookup import FoundPoint
from managers.redraw import redraw_if_enabled
from utils.geometry.points import point_matches_coordinates

if TYPE_CHECKING:
    from view.canvas import Canvas
    from drawables.point import Point
    from managers.drawables_container import DrawablesContainer
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from managers.point_manager import PointManager
    from name_generator.drawable import DrawableNameGenerator


class VectorManager(BaseDrawableManager):
    """
    Manages vector drawables for a Canvas.

    This class is responsible for:
    - Creating vector objects
    - Retrieving vector objects by various criteria
    - Deleting vector objects
    """

    drawable_type: str = "Vector"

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
        Initialize the VectorManager.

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

    def get_vector(self, x1: float, y1: float, x2: float, y2: float) -> Optional[Vector]:
        """
        Get a vector by its origin and tip coordinates.

        Searches through all existing vectors to find one that matches the specified
        origin and tip coordinates using mathematical tolerance for coordinate matching.

        Args:
            x1 (float): x-coordinate of the vector origin
            y1 (float): y-coordinate of the vector origin
            x2 (float): x-coordinate of the vector tip
            y2 (float): y-coordinate of the vector tip

        Returns:
            Vector: The matching vector object, or None if no match is found
        """
        vectors = self.drawables.Vectors
        for vector in vectors:
            if point_matches_coordinates(vector.origin, x1, y1) and point_matches_coordinates(vector.tip, x2, y2):
                return vector
        return None

    def get_vector_by_name(self, name: str) -> Optional[Vector]:
        result = self._get_by_name(name)
        return cast(Optional[Vector], result)

    def create_vector(
        self,
        origin_x: float,
        origin_y: float,
        tip_x: float,
        tip_y: float,
        name: str = "",
        color: Optional[str] = None,
        extra_graphics: bool = True,
    ) -> Vector:
        """
        Create a vector from origin to tip coordinates.

        Creates a new vector object between the specified origin and tip points.
        Automatically creates the necessary point objects if they don't exist,
        and generates a proper name if not provided.

        Args:
            origin_x (float): x-coordinate of the vector origin
            origin_y (float): y-coordinate of the vector origin
            tip_x (float): x-coordinate of the vector tip
            tip_y (float): y-coordinate of the vector tip
            name (str): Optional name for the vector
            color (str): Optional color for the vector
            extra_graphics (bool): Whether to create additional related graphics

        Returns:
            Vector: The newly created or existing vector object
        """
        # Check if the vector already exists
        coordinates = [(origin_x, origin_y), (tip_x, tip_y)]
        ends = self.point_manager.find_points(coordinates, name)
        existing_vector = self._find_vector(ends, coordinates)
        if existing_vector:
            return existing_vector

        # Extract point names from vector name
        point_names: List[str] = ["", ""]
        if name:
            point_names = self.name_generator.split_point_names(name, 2)

        # Create or get the origin and tip points
        origin, tip = [
            end.point or self.point_manager.create_point(x, y, name=point_name, extra_graphics=False)
            for end, (x, y), point_name in zip(ends, coordinates, point_names)
        ]
        new_vector = self._add_vector(origin, tip, color)

        # Handle extra graphics if requested
        if extra_graphics:
            self.drawable_manager.polygon_manager.create_triangles_from_segments()

        # Draw the vector
        redraw_if_enabled(self.canvas)

        return new_vector

    def _find_vector(self, ends: List[FoundPoint], coordinates: Sequence[Tuple[float, float]]) -> Optional[Vector]:
        """The vector a create call describes: on the points its name spells, elsewhere at its coordinates."""
        origin, tip = ends
        for vector in self.drawables.Vectors:
            if origin.matches(vector.origin, *coordinates[0]) and tip.matches(vector.tip, *coordinates[1]):
                return cast(Vector, vector)
        return None

    def _add_vector(self, origin: "Point", tip: "Point", color: Optional[str]) -> Vector:
        color_value = str(color).strip() if color is not None else ""
        vector = Vector(origin, tip, color=color_value) if color_value else Vector(origin, tip)
        self.drawables.add(vector)
        self.dependency_manager.analyze_drawable_for_dependencies(vector)
        return vector

    def create_vector_from_points(
        self,
        origin: "Point",
        tip: "Point",
        name: str = "",
        color: Optional[str] = None,
    ) -> Vector:
        """Create a vector between two existing Point objects.

        Unlike create_vector, it looks at the point objects and never at their coordinates: a
        vector between other points on the same spots stays and is not reused.

        Args:
            origin: The origin Point object
            tip: The tip Point object
            name: Not used; a vector is named after its points
            color: Optional color for the vector

        Returns:
            Vector: The new vector, or the one already between these points
        """
        for vector in self.drawables.Vectors:
            if vector.origin is origin and vector.tip is tip:
                return cast(Vector, vector)
        new_vector = self._add_vector(origin, tip, color)
        redraw_if_enabled(self.canvas)
        return new_vector

    def delete_vector(self, origin_x: float, origin_y: float, tip_x: float, tip_y: float) -> bool:
        """
        Delete a vector by its origin and tip coordinates.

        Finds and removes the vector that matches the specified coordinates.
        Only the vector is removed: its line is the vector's own internal segment,
        so a canvas segment on the same endpoints is a separate object and stays.
        Archives the state for undo functionality.

        Args:
            origin_x (float): x-coordinate of the vector origin
            origin_y (float): y-coordinate of the vector origin
            tip_x (float): x-coordinate of the vector tip
            tip_y (float): y-coordinate of the vector tip

        Returns:
            bool: True if the vector was found and deleted, False otherwise
        """
        vector = self.get_vector(origin_x, origin_y, tip_x, tip_y)
        return vector is not None and self.remove_vector(vector)

    def remove_vector(self, vector: Vector) -> bool:
        """Delete this vector; other vectors at the same place stay."""
        self.canvas.undo_redo_manager.archive()
        removed = remove_drawable_with_dependencies(self.drawables, self.dependency_manager, vector)

        # The internal segment is not a canvas drawable; drop its now-empty dependency entry.
        internal_segment = getattr(vector, "segment", None)
        if removed and internal_segment is not None:
            self.dependency_manager.remove_drawable(internal_segment)

        redraw_if_enabled(self.canvas)
        return bool(removed)

    def update_vector(
        self,
        name: str,
        new_color: Optional[str] = None,
    ) -> bool:
        vector = self.get_vector_by_name(name)
        if not vector:
            raise ValueError(f"Vector '{name}' was not found.")

        if new_color is None:
            raise ValueError("Provide at least one property to update.")

        sanitized_color = str(new_color).strip()
        if not sanitized_color:
            raise ValueError("Vector color cannot be empty.")

        self.canvas.undo_redo_manager.archive()
        vector.update_color(sanitized_color)

        redraw_if_enabled(self.canvas)

        return True
