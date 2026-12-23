"""Refuses vectors without length and polygons without area when a tool asks for one.

The managers still build them, because dragging points can flatten a shape and a saved canvas
with one must load.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence, Tuple

# Relative to the size of the shape: 0.1 + 0.2 and 0.3 are the same spot
_TOLERANCE = 1e-12


def create_vector_tool(create_vector: Callable[..., Any]) -> Callable[..., Any]:
    """The create_vector tool, refusing a tip on the origin."""

    def create_vector_with_length(origin_x: float, origin_y: float, tip_x: float, tip_y: float, **options: Any) -> Any:
        if origin_x == tip_x and origin_y == tip_y:
            raise ValueError(
                f"A vector needs a tip away from its origin; both are at ({origin_x}, {origin_y}), "
                "which would give a zero-length vector."
            )
        return create_vector(origin_x, origin_y, tip_x, tip_y, **options)

    return create_vector_with_length


def refuse_flat_polygon(vertices: Sequence[Tuple[float, float]]) -> None:
    """Raise ValueError when all the vertices lie on one line."""
    if _on_one_line(vertices):
        points = ", ".join(f"({x:g}, {y:g})" for x, y in vertices)
        raise ValueError(f"The vertices {points} lie on one line, so they enclose no area.")


def _on_one_line(vertices: Sequence[Tuple[float, float]]) -> bool:
    start_x, start_y = vertices[0]
    offsets = [(x - start_x, y - start_y) for x, y in vertices]
    far_x, far_y = max(offsets, key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
    # Offsets come from subtraction, so their error grows with the coordinates themselves
    size = max(max(abs(x), abs(y)) for x, y in vertices)
    allowed = _TOLERANCE * size * max(abs(far_x), abs(far_y))
    return all(abs(far_x * y - far_y * x) <= allowed for x, y in offsets)
