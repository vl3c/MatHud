"""
MatHud Drawable Dependency Management System

Maintains hierarchical relationships between drawable objects to preserve geometric integrity
and enable intelligent cascading operations. Tracks parent-child dependencies and manages
the propagation of changes through the dependency graph.

Dependency Architecture:
    - Hierarchical Relationships: Parent-child tracking between geometric objects
    - Type-Based Hierarchy: Points → Segments → Triangles/Rectangles → Complex Objects
    - Bidirectional Mapping: Efficient lookup of both parents and children
    - Transitive Closure: Recursive traversal of entire dependency chains

Core Dependency Rules:
    - Segments depend on their endpoint Points
    - Vectors depend on their origin and tip Points
    - Triangles depend on their three Segments and six Points
    - Rectangles depend on their four Segments and four Points
    - Circles/Ellipses depend on their center Points
    - ColoredAreas depend on their boundary Functions and/or Segments
    - Angles depend on their vertex Point and two arm Segments

Change Propagation:
    - Canvas Reference Updates: Ensures all objects maintain proper canvas references
    - Dependency Analysis: Automatic detection of relationships during object creation
    - Cascading Operations: Moving/deleting parents affects all children
    - Integrity Maintenance: Prevents orphaned objects and broken references

Graph Operations:
    - Dependency Registration: register_dependency(child, parent)
    - Relationship Queries: get_parents(), get_children(), get_all_parents(), get_all_children()
    - Graph Cleanup: remove_drawable() removes all references
    - Topological Sorting: resolve_dependency_order() for proper operation sequencing

State Management:
    - Deep Copying Support: Handles state serialization for undo/redo
    - Reference Restoration: Rebuilds dependency graph after state restoration
    - Validation: Ensures all objects have required methods (get_class_name)
    - Error Recovery: Graceful handling of missing or invalid dependencies

Mathematical Integration:
    - Coordinate Matching: Uses utils.geometry for floating-point coordinate comparisons
    - Geometric Validation: Ensures relationships match geometric reality
    - Tolerance Handling: Robust matching with mathematical precision considerations
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple


if TYPE_CHECKING:
    from drawables.drawable import Drawable
    from managers.drawable_manager import DrawableManager

# The attributes that hold what each class is built on: one drawable, or a list of them.
# Classes missing here, such as points and plain functions, stand on their own.
_MANY_SIDED = ("_segments",)
_GRAPH = ("_segments", "_vectors", "_isolated_points")
PARENT_ATTRIBUTES: Dict[str, Tuple[str, ...]] = {
    "Segment": ("point1", "point2"),
    "Vector": ("segment",),
    "Triangle": ("segment1", "segment2", "segment3"),
    "Rectangle": ("segment1", "segment2", "segment3", "segment4"),
    "Quadrilateral": ("segment1", "segment2", "segment3", "segment4"),
    "Pentagon": _MANY_SIDED,
    "Hexagon": _MANY_SIDED,
    "Heptagon": _MANY_SIDED,
    "Octagon": _MANY_SIDED,
    "Nonagon": _MANY_SIDED,
    "Decagon": _MANY_SIDED,
    "GenericPolygon": _MANY_SIDED,
    "Circle": ("center",),
    "Ellipse": ("center",),
    "Angle": ("segment1", "segment2", "vertex_point", "arm1_point", "arm2_point"),
    "CircleArc": ("point1", "point2", "circle"),
    "SegmentsBoundedColoredArea": ("segment1", "segment2"),
    "FunctionSegmentBoundedColoredArea": ("func", "segment"),
    "FunctionsBoundedColoredArea": ("func1", "func2"),
    "ClosedShapeColoredArea": ("segments", "circle", "ellipse", "chord_segment"),
    "Graph": _GRAPH,
    "DirectedGraph": _GRAPH,
    "UndirectedGraph": _GRAPH,
    "Tree": _GRAPH,
}
_OTHER_COLORED_AREA = ("function", "segments")


def _parent_attributes(class_name: str) -> Tuple[str, ...]:
    default = _OTHER_COLORED_AREA if class_name.endswith("ColoredArea") else ()
    return PARENT_ATTRIBUTES.get(class_name, default)


def _parents_in(drawable: "Drawable", attribute: str) -> List["Drawable"]:
    """The drawables held in an attribute; an axis or a constant in place of a function is none."""
    value: Any = getattr(drawable, attribute, None)
    values = value if isinstance(value, (list, tuple)) else [value]
    return [parent for parent in values if parent and hasattr(parent, "get_class_name")]


def parts_of(drawable: "Drawable") -> List["Drawable"]:
    """What a drawable is built on, one level down (see ``PARENT_ATTRIBUTES``)."""
    return [parent for name in _parent_attributes(drawable.get_class_name()) for parent in _parents_in(drawable, name)]


class DrawableDependencyManager:
    """
    Manages dependencies between drawable objects to maintain hierarchical structure.

    This class:
    - Tracks parent-child relationships between drawables
    - Resolves dependency chains
    - Handles propagation of changes (like canvas references)
    """

    def __init__(
        self,
        drawable_manager: Optional["DrawableManager"] = None,
        debug_logging: bool = False,
    ) -> None:
        """Initialize the dependency manager"""
        self.drawable_manager: Optional["DrawableManager"] = drawable_manager
        self._debug_logging: bool = bool(debug_logging)
        # Re-add internal state maps needed by other methods
        self._parents: Dict[int, Set[int]] = {}
        self._children: Dict[int, Set[int]] = {}
        self._object_lookup: Dict[int, "Drawable"] = {}
        # Type hierarchy - which types depend on which other types
        self._type_hierarchy: Dict[str, List[str]] = {
            "Point": [],
            "Segment": ["Point"],
            "Vector": ["Segment"],
            "Triangle": ["Segment", "Point"],
            "Rectangle": ["Segment", "Point"],
            "Quadrilateral": ["Segment", "Point"],
            "Pentagon": ["Segment", "Point"],
            "Hexagon": ["Segment", "Point"],
            "Heptagon": ["Segment", "Point"],
            "Octagon": ["Segment", "Point"],
            "Nonagon": ["Segment", "Point"],
            "Decagon": ["Segment", "Point"],
            "GenericPolygon": ["Segment", "Point"],
            "Circle": ["Point"],
            "Ellipse": ["Point"],
            "Angle": ["Segment", "Point"],
            "CircleArc": ["Point", "Circle"],
            "Function": [],
            "ColoredArea": ["Function", "Segment"],
            "SegmentsBoundedColoredArea": ["Segment"],
            "FunctionSegmentBoundedColoredArea": ["Function", "Segment"],
            "FunctionsBoundedColoredArea": ["Function"],
            "ClosedShapeColoredArea": ["Segment", "Circle", "Ellipse"],
            "Graph": ["Segment", "Vector", "Point"],
            "DirectedGraph": ["Vector", "Point"],
            "UndirectedGraph": ["Segment", "Point"],
            "Tree": ["Segment", "Point"],
        }

    def _describe_drawable(self, drawable: Optional["Drawable"]) -> str:
        if drawable is None:
            return "None"
        class_name = drawable.get_class_name() if hasattr(drawable, "get_class_name") else type(drawable).__name__
        name = getattr(drawable, "name", "")
        suffix = f"({name})" if name else ""
        return f"{class_name}{suffix}#{id(drawable)}"

    def _debug_log_dependency_event(
        self,
        event: str,
        *,
        child: Optional["Drawable"] = None,
        parent: Optional["Drawable"] = None,
        drawable: Optional["Drawable"] = None,
    ) -> None:
        if not self._debug_logging:
            return

        message = f"[deps] {event}"
        if child is not None:
            message += f" child={self._describe_drawable(child)}"
        if parent is not None:
            message += f" parent={self._describe_drawable(parent)}"
        if drawable is not None:
            message += f" drawable={self._describe_drawable(drawable)}"
        print(message)

    def _should_skip_point_point_dependency(self, child: "Drawable", parent: "Drawable") -> bool:
        """Check if a dependency registration should be skipped (e.g., Point as child of Point)."""
        is_child_point = (
            hasattr(child, "get_class_name")
            and callable(getattr(child, "get_class_name", None))
            and child.get_class_name() == "Point"
        )
        is_parent_point = (
            hasattr(parent, "get_class_name")
            and callable(getattr(parent, "get_class_name", None))
            and parent.get_class_name() == "Point"
        )
        return is_child_point and is_parent_point

    def register_dependency(self, child: "Drawable", parent: "Drawable") -> None:
        """
        Register a child-parent dependency

        Args:
            child: The child drawable that depends on the parent
            parent: The parent drawable that child depends on
        """
        if child is None or parent is None:
            return

        child_getter = getattr(child, "get_class_name", None)
        parent_getter = getattr(parent, "get_class_name", None)
        if not callable(child_getter) or not callable(parent_getter):
            return

        # Prevent Point from being registered as a child of another Point using the helper method
        if self._should_skip_point_point_dependency(child, parent):
            return

        # Verify objects have get_class_name
        self._verify_get_class_name_method(child, "Child")
        self._verify_get_class_name_method(parent, "Parent")

        child_id = id(child)
        parent_id = id(parent)

        self._object_lookup[child_id] = child
        self._object_lookup[parent_id] = parent

        if child_id not in self._parents:
            self._parents[child_id] = set()
        if parent_id not in self._children:
            self._children[parent_id] = set()

        self._parents[child_id].add(parent_id)
        self._children[parent_id].add(child_id)
        self._debug_log_dependency_event("register", child=child, parent=parent)

    def unregister_dependency(self, child: Optional["Drawable"], parent: Optional["Drawable"]) -> None:
        """
        Unregister a specific child-parent dependency.

        Args:
            child: The child drawable.
            parent: The parent drawable.
        """
        if child is None or parent is None:
            # print("Warning: Trying to unregister dependency with None drawable(s).") # Retaining print for now, can be removed if too verbose
            return

        child_id = id(child)
        parent_id = id(parent)

        if child_id in self._parents:
            self._parents[child_id].discard(parent_id)
            if not self._parents[child_id]:
                del self._parents[child_id]

        if parent_id in self._children:
            self._children[parent_id].discard(child_id)
            if not self._children[parent_id]:
                del self._children[parent_id]

        self._prune_lookup_if_orphaned(child_id)
        self._prune_lookup_if_orphaned(parent_id)
        self._debug_log_dependency_event("unregister", child=child, parent=parent)

    def _prune_lookup_if_orphaned(self, drawable_id: int) -> None:
        """Drop object lookup entry when drawable has no remaining edges."""
        if drawable_id in self._object_lookup:
            has_parents = drawable_id in self._parents
            has_children = drawable_id in self._children
            if not has_parents and not has_children:
                del self._object_lookup[drawable_id]

    def _verify_get_class_name_method(self, obj: Any, obj_type_name: str) -> None:
        """
        Verify that an object has the get_class_name method

        Args:
            obj: The object to verify
            obj_type_name: A string indicating the type of object (e.g., "Child", "Parent")
        """
        if not hasattr(obj, "get_class_name"):
            print(f"WARNING: {obj_type_name} {obj} is missing get_class_name method")
            # If missing, let's make sure we can still identify the object
            print(f"{obj_type_name} object type: {type(obj)}")

    def get_parents(self, drawable: Optional["Drawable"]) -> Set["Drawable"]:
        """
        Get all direct parents of a drawable

        Args:
            drawable: The drawable to find parents for

        Returns:
            set: Set of parent drawables
        """
        if drawable is None:
            print("Warning: Trying to get parents for None drawable")
            return set()

        drawable_id = id(drawable)
        return {
            self._object_lookup[parent_id]
            for parent_id in self._parents.get(drawable_id, set())
            if parent_id in self._object_lookup
        }

    def get_children(self, drawable: Optional["Drawable"]) -> Set["Drawable"]:
        """
        Get all direct children of a drawable

        Args:
            drawable: The drawable to find children for

        Returns:
            set: Set of child drawables
        """
        if drawable is None:
            print("Warning: Trying to get children for None drawable")
            return set()

        drawable_id = id(drawable)
        return {
            self._object_lookup[child_id]
            for child_id in self._children.get(drawable_id, set())
            if child_id in self._object_lookup
        }

    def get_all_parents(self, drawable: Optional["Drawable"]) -> Set["Drawable"]:
        """
        Get all parents recursively (transitive closure)

        Args:
            drawable: The drawable to find all parents for

        Returns:
            set: Set of all parent drawables
        """
        if drawable is None:
            print("Warning: Trying to get parents for None drawable")
            return set()

        all_parents = set()
        # Operate on a copy to avoid modifying the original set
        to_process = self.get_parents(drawable).copy()

        while to_process:
            parent = to_process.pop()
            if parent is None:
                print("Warning: Found None parent in dependency tree")
                continue

            if parent not in all_parents:
                all_parents.add(parent)
                to_process.update(self.get_parents(parent))

        return all_parents

    def get_all_children(self, drawable: Optional["Drawable"]) -> Set["Drawable"]:
        """
        Get all children recursively (transitive closure)

        Args:
            drawable: The drawable to find all children for

        Returns:
            set: Set of all child drawables
        """
        if drawable is None:
            print("Warning: Trying to get children for None drawable")
            return set()

        all_children = set()
        to_process = self.get_children(drawable)

        while to_process:
            child = to_process.pop()
            if child is None:
                print("Warning: Found None child in dependency tree")
                continue

            if child not in all_children:
                all_children.add(child)
                to_process.update(self.get_children(child))

        return all_children

    def remove_drawable(self, drawable: "Drawable") -> None:
        """
        Remove a drawable from the dependency graph

        Args:
            drawable: The drawable to remove
        """
        drawable_id = id(drawable)
        drawable_class = drawable.get_class_name() if hasattr(drawable, "get_class_name") else ""

        # Notify children (e.g., graphs) to remove references to this drawable
        for child_id in self._children.get(drawable_id, set()).copy():
            child = self._object_lookup.get(child_id)
            if child:
                self._notify_child_of_parent_removal(child, drawable, drawable_class)
            parents = self._parents.get(child_id)
            if parents and drawable_id in parents:
                parents.discard(drawable_id)

        # Remove from parents' children
        for parent_id in self._parents.get(drawable_id, set()).copy():
            children = self._children.get(parent_id)
            if children and drawable_id in children:
                children.discard(drawable_id)

        # Remove drawable's entries
        if drawable_id in self._parents:
            del self._parents[drawable_id]
        if drawable_id in self._children:
            del self._children[drawable_id]
        if drawable_id in self._object_lookup:
            del self._object_lookup[drawable_id]
        self._debug_log_dependency_event("remove_drawable", drawable=drawable)

    def _notify_child_of_parent_removal(self, child: "Drawable", parent: "Drawable", parent_class: str) -> None:
        """Notify a child drawable that one of its parents has been removed."""
        child_class = child.get_class_name() if hasattr(child, "get_class_name") else ""

        # Handle graph types - remove the reference from internal lists
        if child_class in ("Graph", "DirectedGraph", "UndirectedGraph", "Tree"):
            if parent_class == "Segment" and hasattr(child, "remove_segment"):
                child.remove_segment(parent)
            elif parent_class == "Vector" and hasattr(child, "remove_vector"):
                child.remove_vector(parent)
            elif parent_class == "Point" and hasattr(child, "remove_point"):
                child.remove_point(parent)

    def analyze_drawable_for_dependencies(self, drawable: "Drawable") -> List["Drawable"]:
        """Find what a drawable is built on (see ``PARENT_ATTRIBUTES``), register and return it."""
        self._verify_get_class_name_method(drawable, "Drawable")
        if not hasattr(drawable, "get_class_name"):
            print(f"Cannot analyze dependencies for {drawable} without get_class_name method")
            return []
        dependencies = parts_of(drawable)
        for parent in dependencies:
            self.register_dependency(drawable, parent)
        return dependencies

    def resolve_dependency_order(self, drawables: List["Drawable"]) -> List["Drawable"]:
        """
        Determine the correct order to process drawables based on dependencies

        Args:
            drawables: List of drawables to process

        Returns:
            list: Ordered list of drawables (parents before children)
        """
        # Filter out None values
        filtered_drawables: List["Drawable"] = [d for d in drawables if d is not None]

        # Simple topological sort
        result: List["Drawable"] = []
        visited: Set["Drawable"] = set()

        def visit(drawable: "Drawable") -> None:
            if drawable in visited:
                return

            visited.add(drawable)

            # Visit all parents first
            for parent in self.get_parents(drawable):
                visit(parent)

            result.append(drawable)

        # Process all drawables
        for drawable in filtered_drawables:
            visit(drawable)

        return result
