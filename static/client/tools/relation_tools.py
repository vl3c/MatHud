"""The inspect_relation tool: finds the named objects on the canvas and checks a relation between them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, cast

from drawables.undefined import refuse_undefined
from utils.geometry.relation_inspector import RelationInspector

if TYPE_CHECKING:
    from view.canvas import Canvas


def inspect_relation_tool(canvas: "Canvas") -> Callable[..., Any]:
    """Build the inspect_relation tool for the objects of ``canvas``."""

    def inspect_relation(*, operation: str, objects: List[str], object_types: List[str]) -> Dict[str, Any]:
        """Check a geometric relation among named canvas objects.

        Args:
            operation: Relation to check (e.g. ``"parallel"``, ``"auto"``).
            objects: Names of drawables to inspect.
            object_types: Parallel list of type tags for each name.

        Returns:
            Result dict from :class:`RelationInspector`.

        Raises:
            ValueError: If one of them is hidden because it is undefined at the moment
        """
        if len(objects) != len(object_types):
            return {"error": "Error: objects and object_types must have the same length"}

        resolved: List[Any] = []
        for name, object_type in zip(objects, object_types):
            drawable = _drawable_by_type(canvas, name, object_type)
            if drawable is None:
                return {"error": f"Error: {object_type} '{name}' not found on canvas"}
            refuse_undefined(drawable)
            resolved.append(drawable)

        return cast(Dict[str, Any], RelationInspector.inspect(operation, resolved, object_types))

    return inspect_relation


def _drawable_by_type(canvas: "Canvas", name: str, object_type: str) -> Optional[Any]:
    """The drawable of that type and name, or None (also for an unknown type)."""
    managers = canvas.drawable_manager
    lookups: Dict[str, Callable[[str], Optional[Any]]] = {
        "point": managers.point_manager.get_point_by_name,
        "segment": managers.segment_manager.get_segment_by_name,
        "vector": managers.vector_manager.get_vector_by_name,
        "circle": managers.circle_manager.get_circle_by_name,
        "ellipse": managers.ellipse_manager.get_ellipse_by_name,
        "triangle": managers.drawables.get_triangle_by_name,
        "rectangle": managers.drawables.get_rectangle_by_name,
    }
    lookup = lookups.get(object_type)
    return lookup(name) if lookup is not None else None
