"""Polygon manager for creating and managing polygon drawables.

This module provides the PolygonManager class which handles creation,
update, and deletion for all polygon types from triangle to decagon.

Key Features:
    - Unified create/update/delete API for all polygon types
    - Vertices keep the given order and are never re-ordered
    - Subtypes: exact vertices are used verbatim, near ones get the fewest vertices
      adjusted (never an existing point, and the result says so), others are refused
    - Triangle subtypes: equilateral, isosceles, scalene, right
    - Quadrilateral subtypes: rectangle, square, parallelogram, rhombus, etc.
    - Point and segment creation with dependency tracking
    - Edit policy enforcement for property updates
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union, cast

from drawables.decagon import Decagon
from drawables.generic_polygon import GenericPolygon
from drawables.heptagon import Heptagon
from drawables.hexagon import Hexagon
from drawables.nonagon import Nonagon
from drawables.octagon import Octagon
from drawables.pentagon import Pentagon
from drawables.quadrilateral import Quadrilateral
from drawables.rectangle import Rectangle
from drawables.triangle import Triangle
from drawables.position import Position
from managers.base_drawable_manager import BaseDrawableManager
from managers.dependency_removal import release_segment, remove_drawable_with_dependencies
from managers.polygon_type import PolygonType
from managers.edit_policy import EditRule, get_drawable_edit_policy
from itertools import combinations

from managers.point_lookup import FoundPoint
from managers.redraw import redraw_if_enabled
from utils.geometry.geometry_utils import GeometryUtils
from utils.geometry.points import EPSILON, points_orientation
from utils.geometry.polygon_subtype_checks import (
    SubtypeResolution,
    format_coordinate,
    resolve_polygon_subtype,
    shape_name,
)
from utils.geometry.polygon_subtypes import QuadrilateralSubtype, TriangleSubtype

if TYPE_CHECKING:
    from view.canvas import Canvas
    from drawables.drawable import Drawable
    from drawables.point import Point
    from drawables.segment import Segment
    from managers.drawable_dependency_manager import DrawableDependencyManager
    from managers.drawable_manager import DrawableManager
    from managers.drawables_container import DrawablesContainer
    from managers.point_manager import PointManager
    from managers.segment_manager import SegmentManager
    from name_generator.drawable import DrawableNameGenerator


Coordinate = Tuple[float, float]
SegmentList = List["Segment"]


def _signed_double_area(vertices: Sequence[Coordinate]) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(vertices, [*vertices[1:], vertices[0]]))


_NAME_SEPARATOR = "\x00"


def _pair_key(first: str, second: str) -> str:
    return f"{first}{_NAME_SEPARATOR}{second}"


class PolygonManager(BaseDrawableManager):
    """Manages polygonal drawables with shared create/update/delete flows."""

    _TYPE_TO_SIDE_COUNT: Dict[PolygonType, int] = {
        PolygonType.TRIANGLE: 3,
        PolygonType.QUADRILATERAL: 4,
        PolygonType.RECTANGLE: 4,
        PolygonType.SQUARE: 4,
        PolygonType.PENTAGON: 5,
        PolygonType.HEXAGON: 6,
        PolygonType.HEPTAGON: 7,
        PolygonType.OCTAGON: 8,
        PolygonType.NONAGON: 9,
        PolygonType.DECAGON: 10,
    }

    _TYPE_TO_CLASSES: Dict[PolygonType, Tuple[str, ...]] = {
        PolygonType.TRIANGLE: ("Triangle",),
        PolygonType.QUADRILATERAL: ("Quadrilateral", "Rectangle"),
        PolygonType.RECTANGLE: ("Rectangle",),
        PolygonType.SQUARE: ("Rectangle",),
        PolygonType.PENTAGON: ("Pentagon",),
        PolygonType.HEXAGON: ("Hexagon",),
        PolygonType.HEPTAGON: ("Heptagon",),
        PolygonType.OCTAGON: ("Octagon",),
        PolygonType.NONAGON: ("Nonagon",),
        PolygonType.DECAGON: ("Decagon",),
        PolygonType.GENERIC: ("GenericPolygon",),
    }

    _ALL_POLYGON_CLASSES: Tuple[str, ...] = (
        "Triangle",
        "Quadrilateral",
        "Rectangle",
        "Pentagon",
        "Hexagon",
        "Heptagon",
        "Octagon",
        "Nonagon",
        "Decagon",
        "GenericPolygon",
    )

    def __init__(
        self,
        canvas: "Canvas",
        drawables_container: "DrawablesContainer",
        name_generator: "DrawableNameGenerator",
        dependency_manager: "DrawableDependencyManager",
        point_manager: "PointManager",
        segment_manager: "SegmentManager",
        drawable_manager: "DrawableManager",
    ) -> None:
        super().__init__(
            canvas,
            drawables_container,
            name_generator,
            dependency_manager,
            drawable_manager,
        )
        self.point_manager: "PointManager" = point_manager
        self.segment_manager: "SegmentManager" = segment_manager
        # Vertices the last create_polygon moved to fit its subtype (for the tool result).
        self.last_adjustment_notes: List[str] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def create_polygon(
        self,
        vertices: Sequence[Any],
        *,
        polygon_type: Optional[Union[str, PolygonType]] = None,
        name: str = "",
        color: Optional[str] = None,
        subtype: Optional[Union[str, TriangleSubtype, QuadrilateralSubtype]] = None,
        extra_graphics: bool = True,
    ) -> "Drawable":
        # Vertices keep the given order. A subtype (or the rectangle/square type) is resolved
        # against them: exact vertices are used verbatim, near ones are adjusted as little as
        # possible (never an existing point), and anything else is refused.
        self.last_adjustment_notes = []
        normalized_vertices = self.vertex_coordinates(vertices)
        found = self.point_manager.find_points(normalized_vertices, name)
        normalized_vertices = [
            (end.point.x, end.point.y) if end.point is not None else vertex
            for end, vertex in zip(found, normalized_vertices)
        ]
        normalized_type, constraints = self._resolve_polygon_type(normalized_vertices, polygon_type)
        triangle_subtype, quad_subtype = self._normalize_polygon_subtype(subtype, normalized_type)
        # Explicit None checks: truth-testing an Enum member fails under Brython.
        if quad_subtype is None:
            quad_subtype = self._subtype_from_constraints(constraints)
        if quad_subtype in (QuadrilateralSubtype.RECTANGLE, QuadrilateralSubtype.SQUARE):
            # Promote to Rectangle type for rectangle/square subtypes
            normalized_type = PolygonType.RECTANGLE

        point_names = self._build_point_names(name, len(normalized_vertices))
        requested_subtype: Optional[Union[TriangleSubtype, QuadrilateralSubtype]] = (
            triangle_subtype if triangle_subtype is not None else quad_subtype
        )
        resolution: Optional[SubtypeResolution] = None
        if requested_subtype is not None:
            resolution = self._resolve_subtype(normalized_vertices, requested_subtype, point_names, found)
            normalized_vertices = resolution.vertices

        self._validate_polygon_coordinates(normalized_vertices, normalized_type, constraints)

        existing = self._find_polygon(found, normalized_vertices, normalized_type)
        if existing:
            return existing
        self._refuse_sides_without_length(normalized_vertices)

        self.canvas.undo_redo_manager.archive()

        points = self._create_points(normalized_vertices, point_names, found)
        notes: List[str] = []
        if resolution is not None and requested_subtype is not None:
            notes = self._adjustment_notes(resolution, points, requested_subtype)
        polygon = self._add_polygon(points, normalized_type, color)

        if extra_graphics:
            self.drawable_manager.polygon_manager.create_triangles_from_segments()
        # Set after the extra graphics, which may create polygons of their own.
        self.last_adjustment_notes = notes

        redraw_if_enabled(self.canvas)

        return polygon

    def create_polygon_from_points(
        self, points: Sequence["Point"], polygon_type: PolygonType, color: Optional[str] = None
    ) -> "Drawable":
        """Create a polygon with these point objects as its corners, in order.

        Unlike create_polygon, it looks at the point objects and never at their coordinates, and
        checks no shape: corners of a saved or followed polygon can lie on the same spot or on
        one line at the moment. A polygon that already has these corners is returned as it is.
        """
        for polygon in self.drawables.iter_polygons(self._allowed_classes_for_type(polygon_type)):
            corners = list(getattr(polygon, "get_vertices")())
            if len(corners) == len(points) and all(any(p is corner for corner in corners) for p in points):
                return polygon
        self.canvas.undo_redo_manager.archive()
        polygon = self._add_polygon(points, polygon_type, color)
        redraw_if_enabled(self.canvas)
        return polygon

    def _add_polygon(self, points: Sequence["Point"], polygon_type: PolygonType, color: Optional[str]) -> "Drawable":
        polygon = self._instantiate_polygon(polygon_type, self._create_segments(points, color), color)
        self.drawables.add(polygon)
        self.dependency_manager.analyze_drawable_for_dependencies(polygon)
        return polygon

    def update_polygon(
        self,
        polygon_name: str,
        *,
        polygon_type: Optional[Union[str, PolygonType]] = None,
        new_color: Optional[str] = None,
    ) -> bool:
        polygon = self.get_polygon_by_name(polygon_name, polygon_type)
        if not polygon:
            raise ValueError(f"Polygon '{polygon_name}' was not found.")

        pending_fields = self._collect_requested_fields(new_color)
        self._resolve_edit_policy(polygon, pending_fields)
        self._validate_color_request(pending_fields, new_color)

        self.canvas.undo_redo_manager.archive()
        self._apply_updates(polygon, pending_fields, new_color)

        redraw_if_enabled(self.canvas)

        return True

    def delete_polygon(
        self,
        *,
        polygon_type: Optional[Union[str, PolygonType]] = None,
        name: Optional[str] = None,
        vertices: Optional[Sequence[Any]] = None,
    ) -> bool:
        target = None
        if name:
            target = self.get_polygon_by_name(name, polygon_type)
        if target is None and vertices is not None:
            normalized_vertices = self.vertex_coordinates(vertices)
            target = self.get_polygon_by_vertices(normalized_vertices, polygon_type)

        return target is not None and self.remove_polygon(target)

    def remove_polygon(self, polygon: "Drawable") -> bool:
        """Delete this polygon and the edges nothing else uses; another of the same name stays."""
        undo_manager = self.canvas.undo_redo_manager
        undo_manager.archive()
        # One archive covers the whole delete; the segment deletes below would otherwise archive again.
        undo_manager.suspend_archiving()
        try:
            removed = self._remove_polygon_and_unused_edges(polygon)
        finally:
            undo_manager.resume_archiving()

        redraw_if_enabled(self.canvas)

        return bool(removed)

    def _remove_polygon_and_unused_edges(self, target: "Drawable") -> bool:
        """Remove the polygon, then each edge that no other drawable still uses.

        Vertex points always stay. Edges that another polygon, an angle, a graph or
        another dependent drawable still uses stay too, so deleting one of two
        triangles keeps their common side. An edge kept only for a graph passes to
        that graph, so deleting the graph later removes it.
        """
        # Remove any expression-based region colored areas that reference this polygon by name.
        polygon_name = getattr(target, "name", "")
        if polygon_name:
            try:
                self.drawable_manager.colored_area_manager.delete_region_expression_colored_areas_referencing_name(
                    polygon_name,
                    archive=False,
                )
            except Exception:
                pass

        removed = remove_drawable_with_dependencies(self.drawables, self.dependency_manager, target)
        if removed:
            edges = list(self._iter_polygon_segments(target))
            for segment in edges:
                release_segment(segment, self.drawables, self.dependency_manager, self.segment_manager, released=edges)
        return bool(removed)

    def get_polygon_by_name(
        self,
        name: str,
        polygon_type: Optional[Union[str, PolygonType]] = None,
    ) -> Optional["Drawable"]:
        allowed_classes = self._allowed_classes_for_type(polygon_type)
        return self.drawables.get_polygon_by_name(name, allowed_classes)

    def get_polygon_by_vertices(
        self,
        vertices: Sequence[Coordinate],
        polygon_type: Optional[Union[str, PolygonType]] = None,
    ) -> Optional["Drawable"]:
        allowed_classes = self._allowed_classes_for_type(polygon_type, len(vertices))
        vertex_signature = self._build_vertex_signature(vertices)

        for polygon in self.drawables.iter_polygons(allowed_classes):
            if self._build_vertex_signature(self._extract_polygon_vertices(polygon)) == vertex_signature:
                return polygon
        return None

    def _find_polygon(
        self, found: Sequence[FoundPoint], vertices: Sequence[Coordinate], polygon_type: PolygonType
    ) -> Optional["Drawable"]:
        """The polygon a create call describes: with the corners its name spells, elsewhere at its coordinates."""
        named = [end.point for end in found if end.named]
        signature = self._build_vertex_signature(vertices)
        for polygon in self.drawables.iter_polygons(self._allowed_classes_for_type(polygon_type)):
            if self._build_vertex_signature(self._extract_polygon_vertices(polygon)) != signature:
                continue
            corners = list(getattr(polygon, "get_vertices")())
            if all(any(point is corner for corner in corners) for point in named):
                return polygon
        return None

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def vertex_coordinates(vertices: Optional[Sequence[Any]]) -> List[Coordinate]:
        """The vertices, given as {"x", "y"} objects or pairs, as pairs of floats; at least three."""
        if not vertices:
            raise ValueError("Provide at least three vertices.")

        normalized: List[Coordinate] = []
        for vertex in vertices:
            if isinstance(vertex, dict):
                x = vertex.get("x")
                y = vertex.get("y")
            else:
                try:
                    x, y = vertex  # type: ignore[misc]
                except Exception as exc:
                    raise ValueError("Vertices must be pairs of numeric coordinates.") from exc
            if x is None or y is None:
                raise ValueError("Each vertex must include both x and y coordinates.")
            normalized.append((float(x), float(y)))

        if len(normalized) < 3:
            raise ValueError("Provide at least three vertices.")

        return normalized

    def _coerce_type(
        self,
        polygon_type: Optional[Union[str, PolygonType]],
    ) -> Optional[PolygonType]:
        if polygon_type is None:
            return None
        if isinstance(polygon_type, PolygonType):
            return polygon_type
        return PolygonType.coerce(polygon_type)

    def _resolve_polygon_type(
        self,
        vertices: Sequence[Coordinate],
        explicit_type: Optional[Union[str, PolygonType]],
    ) -> Tuple[PolygonType, Dict[str, bool]]:
        coerced = self._coerce_type(explicit_type)
        if coerced is not None:
            self._validate_vertex_count(len(vertices), coerced)
            constraints = self._type_constraints(coerced)
            resolved_type = PolygonType.RECTANGLE if coerced is PolygonType.SQUARE else coerced
            return resolved_type, constraints

        inferred = self._infer_type_from_vertex_count(len(vertices))
        return inferred, {}

    def _validate_polygon_coordinates(
        self,
        vertices: Sequence[Coordinate],
        polygon_type: PolygonType,
        constraints: Dict[str, bool],
    ) -> None:
        if constraints.get("require_rectangle") or constraints.get("require_square"):
            positions = [Position(x, y) for x, y in vertices]
            if not GeometryUtils.is_rectangle(positions):
                raise ValueError(
                    "Provided vertices do not form a rectangle in the given order; vertices are never re-ordered."
                )
            if constraints.get("require_square") and not GeometryUtils.is_square(positions):
                raise ValueError(
                    "Provided vertices do not form a square in the given order; vertices are never re-ordered."
                )
        if len(vertices) == 4 and abs(_signed_double_area(vertices)) <= 1e-9:
            raise ValueError("Quadrilateral area must be non-zero")

    @staticmethod
    def _refuse_sides_without_length(vertices: Sequence[Coordinate]) -> None:
        for (x1, y1), (x2, y2) in zip(vertices, [*vertices[1:], vertices[0]]):
            if abs(x1 - x2) < EPSILON and abs(y1 - y2) < EPSILON:
                raise ValueError(
                    f"Two neighbouring vertices are both at ({x1}, {y1}); a polygon's side needs a length."
                )

    @staticmethod
    def _subtype_from_constraints(constraints: Dict[str, bool]) -> Optional[QuadrilateralSubtype]:
        if constraints.get("require_square"):
            return QuadrilateralSubtype.SQUARE
        if constraints.get("require_rectangle"):
            return QuadrilateralSubtype.RECTANGLE
        return None

    def _resolve_subtype(
        self,
        vertices: Sequence[Coordinate],
        subtype: Union[TriangleSubtype, QuadrilateralSubtype],
        point_names: Sequence[str],
        found: Sequence[FoundPoint],
    ) -> SubtypeResolution:
        """Fit the vertices to the subtype; raises ValueError when they cannot be fitted."""
        fixed = [end.point is not None for end in found]
        labels = list(point_names) if all(point_names) and len(set(point_names)) == len(point_names) else None
        return resolve_polygon_subtype(vertices, subtype, fixed=fixed, labels=labels)

    @staticmethod
    def _adjustment_notes(
        resolution: SubtypeResolution,
        points: Sequence["Point"],
        subtype: Union[TriangleSubtype, QuadrilateralSubtype],
    ) -> List[str]:
        return [
            f"Point '{points[index].name}' placed at {format_coordinate(placed)} instead of "
            f"{format_coordinate(given)} to make {shape_name(subtype)}."
            for index, given, placed in resolution.moves
        ]

    def _build_point_names(self, name: str, count: int) -> List[str]:
        if not name:
            return [""] * count
        return self.name_generator.split_point_names(name, count)

    def _create_points(
        self,
        vertices: Sequence[Coordinate],
        point_names: Sequence[str],
        found: Sequence[FoundPoint],
    ) -> List["Point"]:
        points: List["Point"] = []
        for index, (x, y) in enumerate(vertices):
            preferred_name = point_names[index] if index < len(point_names) else ""
            point = found[index].point or self.point_manager.create_point(
                x,
                y,
                name=preferred_name,
                extra_graphics=False,
            )
            points.append(point)
        return points

    def _create_segments(
        self,
        points: Sequence["Point"],
        color: Optional[str],
    ) -> SegmentList:
        return [
            self.segment_manager.create_segment_from_points(start, end, color=color)
            for start, end in zip(points, [*points[1:], points[0]])
        ]

    def _instantiate_polygon(
        self,
        polygon_type: PolygonType,
        segments: SegmentList,
        color: Optional[str],
    ) -> "Drawable":
        color_value = str(color).strip() if color is not None else ""

        if polygon_type is PolygonType.TRIANGLE:
            s1, s2, s3 = segments
            polygon = Triangle(s1, s2, s3, color=color_value) if color_value else Triangle(s1, s2, s3)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.RECTANGLE:
            s1, s2, s3, s4 = segments
            polygon = Rectangle(s1, s2, s3, s4, color=color_value) if color_value else Rectangle(s1, s2, s3, s4)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.QUADRILATERAL:
            s1, s2, s3, s4 = segments
            polygon = Quadrilateral(s1, s2, s3, s4, color=color_value) if color_value else Quadrilateral(s1, s2, s3, s4)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.PENTAGON:
            polygon = Pentagon(segments, color=color_value) if color_value else Pentagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.HEXAGON:
            polygon = Hexagon(segments, color=color_value) if color_value else Hexagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.HEPTAGON:
            polygon = Heptagon(segments, color=color_value) if color_value else Heptagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.OCTAGON:
            polygon = Octagon(segments, color=color_value) if color_value else Octagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.NONAGON:
            polygon = Nonagon(segments, color=color_value) if color_value else Nonagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.DECAGON:
            polygon = Decagon(segments, color=color_value) if color_value else Decagon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        if polygon_type is PolygonType.GENERIC:
            polygon = GenericPolygon(segments, color=color_value) if color_value else GenericPolygon(segments)
            if color_value:
                polygon.update_color(color_value)
            return polygon

        raise ValueError(f"Unsupported polygon type '{polygon_type.value}'.")

    def _collect_requested_fields(self, new_color: Optional[str]) -> Dict[str, str]:
        pending: Dict[str, str] = {}
        if new_color is not None:
            pending["color"] = "color"
        if not pending:
            raise ValueError("Provide at least one property to update.")
        return pending

    def _resolve_edit_policy(self, polygon: "Drawable", pending_fields: Dict[str, str]) -> Dict[str, EditRule]:
        class_name = polygon.get_class_name() if hasattr(polygon, "get_class_name") else polygon.__class__.__name__
        policy = get_drawable_edit_policy(class_name)
        if not policy:
            raise ValueError(f"Edit policy for {class_name} is not configured.")

        validated: Dict[str, EditRule] = {}
        for field in pending_fields:
            rule = policy.get_rule(field)
            if not rule:
                raise ValueError(f"Editing field '{field}' is not permitted for {class_name.lower()}s.")
            validated[field] = rule
        return validated

    def _validate_color_request(self, pending_fields: Dict[str, str], new_color: Optional[str]) -> None:
        if "color" in pending_fields:
            sanitized = str(new_color).strip() if new_color is not None else ""
            if not sanitized:
                raise ValueError("Polygon color cannot be empty.")

    def _apply_updates(
        self,
        polygon: "Drawable",
        pending_fields: Dict[str, str],
        new_color: Optional[str],
    ) -> None:
        if "color" in pending_fields and new_color is not None:
            if hasattr(polygon, "update_color") and callable(getattr(polygon, "update_color")):
                polygon.update_color(str(new_color))
            else:
                polygon.color = str(new_color)

    def _allowed_classes_for_type(
        self,
        polygon_type: Optional[Union[str, PolygonType]],
        vertex_count: Optional[int] = None,
    ) -> Iterable[str]:
        normalized = self._coerce_type(polygon_type)
        if normalized:
            return self._TYPE_TO_CLASSES.get(normalized, self._ALL_POLYGON_CLASSES)
        if vertex_count is not None:
            inferred = self._infer_type_from_vertex_count(vertex_count)
            return self._TYPE_TO_CLASSES.get(inferred, self._ALL_POLYGON_CLASSES)
        return self._ALL_POLYGON_CLASSES

    def _infer_type_from_vertex_count(self, count: int) -> PolygonType:
        for polygon_type, expected in self._TYPE_TO_SIDE_COUNT.items():
            if polygon_type in (PolygonType.RECTANGLE, PolygonType.SQUARE):
                continue
            if expected == count:
                return polygon_type
        if count >= GenericPolygon.MIN_SIDES:
            return PolygonType.GENERIC
        raise ValueError(f"Unsupported polygon with {count} vertices.")

    def _validate_vertex_count(self, count: int, polygon_type: PolygonType) -> None:
        if polygon_type is PolygonType.GENERIC:
            if count < GenericPolygon.MIN_SIDES:
                raise ValueError(
                    f"Generic polygon requires at least {GenericPolygon.MIN_SIDES} vertices, received {count}."
                )
            return
        expected = self._TYPE_TO_SIDE_COUNT.get(polygon_type)
        if expected is not None and expected != count:
            raise ValueError(
                f"{polygon_type.value.capitalize()} requires exactly {expected} vertices, received {count}."
            )

    def _type_constraints(self, polygon_type: PolygonType) -> Dict[str, bool]:
        if polygon_type is PolygonType.SQUARE:
            return {"require_rectangle": True, "require_square": True}
        if polygon_type is PolygonType.RECTANGLE:
            return {"require_rectangle": True}
        return {}

    def _normalize_polygon_subtype(
        self,
        subtype: Optional[Union[str, TriangleSubtype, QuadrilateralSubtype]],
        polygon_type: PolygonType,
    ) -> Tuple[Optional[TriangleSubtype], Optional[QuadrilateralSubtype]]:
        if subtype is None:
            return None, None
        sanitized = str(subtype).strip()
        if not sanitized:
            return None, None
        if polygon_type is PolygonType.TRIANGLE:
            try:
                return TriangleSubtype.from_value(subtype), None
            except ValueError as exc:
                allowed = ", ".join(sorted(TriangleSubtype.values()))
                raise ValueError(f"Unsupported triangle subtype '{subtype}'. Expected one of: {allowed}.") from exc
        if polygon_type is PolygonType.QUADRILATERAL:
            try:
                return None, QuadrilateralSubtype.from_value(subtype)
            except ValueError as exc:
                allowed = ", ".join(sorted(QuadrilateralSubtype.values()))
                raise ValueError(f"Unsupported quadrilateral subtype '{subtype}'. Expected one of: {allowed}.") from exc
        raise ValueError("Polygon subtype hints are only supported for triangle or quadrilateral polygons.")

    def create_triangles_from_segments(self) -> None:
        """Create a triangle for every three points joined pairwise by segments.

        Triangles come in the order a scan of every triple of segments, in canvas
        order, would meet them, but are found through each point's neighbours, so the
        cost grows with the segments and their shared points, not with every triple.
        """
        for unique_points in self._segment_triangle_point_names():
            p1 = self.point_manager.get_point_by_name(unique_points[0])
            p2 = self.point_manager.get_point_by_name(unique_points[1])
            p3 = self.point_manager.get_point_by_name(unique_points[2])
            if not all([p1, p2, p3]):
                continue

            if points_orientation(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y) == 0:
                continue

            self.create_polygon_from_points([p1, p2, p3], PolygonType.TRIANGLE)

    def _segment_triangle_point_names(self) -> List[List[str]]:
        """Sorted point names of each triangle the segments close, earliest segments first."""
        # Keyed by joined strings and kept in lists: Brython mangles tuple dictionary keys.
        # The separator can't appear in a point name. A segment whose two ends share a name
        # (not possible with generated names) never closes a triangle and is skipped.
        first_segment: Dict[str, int] = {}
        pairs: List[List[str]] = []
        neighbours: Dict[str, Set[str]] = {}
        for index, segment in enumerate(self.drawables.Segments):
            a, b = sorted([segment.point1.name, segment.point2.name])
            if a == b or _pair_key(a, b) in first_segment:
                continue
            first_segment[_pair_key(a, b)] = index
            pairs.append([a, b])
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)

        seen: Set[str] = set()
        triangles: List[Tuple[List[int], List[str]]] = []
        for a, b in pairs:
            for c in neighbours[a] & neighbours[b]:
                names = sorted([a, b, c])
                key = _NAME_SEPARATOR.join(names)
                if key in seen:
                    continue
                seen.add(key)
                order = sorted(first_segment[_pair_key(p, q)] for p, q in combinations(names, 2))
                triangles.append((order, names))
        triangles.sort(key=lambda triangle: triangle[0])
        return [names for _, names in triangles]

    def _iter_polygon_segments(self, polygon: "Drawable") -> Iterable["Segment"]:
        if hasattr(polygon, "get_segments") and callable(getattr(polygon, "get_segments")):
            segments = getattr(polygon, "get_segments")()
            if segments:
                return cast(Iterable["Segment"], list(segments))

        explicit_segments: List["Segment"] = []
        for attribute in ("segment1", "segment2", "segment3", "segment4", "segment5", "segment6"):
            segment = getattr(polygon, attribute, None)
            if segment is not None:
                explicit_segments.append(segment)
        return explicit_segments

    def _extract_polygon_vertices(self, polygon: "Drawable") -> List[Coordinate]:
        if hasattr(polygon, "get_vertices") and callable(getattr(polygon, "get_vertices")):
            vertices = getattr(polygon, "get_vertices")()
            return [(point.x, point.y) for point in vertices]  # type: ignore[attr-defined]
        vertices: List[Coordinate] = []
        for segment in self._iter_polygon_segments(polygon):
            vertices.append((segment.point1.x, segment.point1.y))
            vertices.append((segment.point2.x, segment.point2.y))
        return vertices

    def _build_vertex_signature(self, vertices: Sequence[Coordinate]) -> Tuple[Tuple[float, float], ...]:
        """Normalize vertex coordinates for comparison, rounding to mitigate floating drift."""
        rounded = {(round(float(x), 6), round(float(y), 6)) for x, y in vertices}
        return tuple(sorted(rounded))
