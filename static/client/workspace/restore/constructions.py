"""Restores the records that make constructed objects follow their points."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Sequence

from utils.geometry.constructions import CONSTRUCTIONS
from workspace.restore.saved_item import SavedItem, item_args, item_name

if TYPE_CHECKING:
    from view.canvas import Canvas


def restore_construction(canvas: "Canvas", item: SavedItem) -> None:
    """A construction record on the objects it was saved with, which are back on the canvas already."""
    args = item_args(item)
    op = args.get("op")
    rule = CONSTRUCTIONS.get(op) if isinstance(op, str) else None
    if rule is None:
        raise ValueError(f"this version does not know the construction '{op}'")
    inputs = _saved_objects(canvas, args.get("inputs"), ["Point"] * rule.inputs)
    outputs = _saved_objects(canvas, args.get("outputs"), rule.outputs, some_deleted=True)
    canvas.drawable_manager.construction_follower.add(str(op), inputs, outputs, _params(args), item_name(item))


def _saved_objects(
    canvas: "Canvas", references: Any, class_names: Sequence[str], some_deleted: bool = False
) -> List[Any]:
    """The drawables that saved [class, name] pairs name, of the expected classes."""
    if not isinstance(references, list) or len(references) != len(class_names):
        raise ValueError(f"it needs {len(class_names)} objects")
    found: List[Any] = []
    for reference, class_name in zip(references, class_names):
        if reference is None and some_deleted:
            found.append(None)
            continue
        if not isinstance(reference, list) or len(reference) != 2 or reference[0] != class_name:
            raise ValueError(f"it names no {class_name.lower()} where it needs one")
        matches = [d for d in canvas.get_drawables_by_class_name(class_name) if d.name == reference[1]]
        if not matches:
            raise ValueError(f"its {class_name.lower()} '{reference[1]}' is missing")
        found.append(matches[0])
    return found


def _params(args: Dict[str, Any]) -> Dict[str, Any]:
    params: Dict[str, Any] = {key: True for key in ("mirrored", "reflex") if args.get(key) is True}
    if args.get("length") is not None:
        params["length"] = float(args["length"])
    return params
