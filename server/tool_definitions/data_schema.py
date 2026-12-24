"""The schema of an argument that takes a list, or a column of a dataset written as text."""

from __future__ import annotations

from typing import Any, Dict, Optional

COLUMN = (
    "a column of a dataset (a table listed on the canvas as name = Dataset(...)), written dataset.column, such as "
    "heights.weight or heights.weight where sex = F (conditions joined with and); a column "
    "name with spaces or brackets is written as it is shown. Never copy the numbers of a dataset"
)


def data_schema(
    description: str, *, item_type: str = "number", nullable: bool = False, min_items: Optional[int] = None
) -> Dict[str, Any]:
    """A list, or a text naming a column (null where nullable, which an empty text then means too)."""
    items: Dict[str, Any] = {"type": "array", "items": {"type": item_type}}
    if min_items is not None:
        items["minItems"] = min_items
    text: Dict[str, Any] = {"type": ["string", "null"] if nullable else "string"}
    return {"anyOf": [items, text], "description": description}
