"""OpenRouter's reasoning_details: read from replies and put together from stream fragments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# reasoning_details fields that arrive in fragments when streamed.
_REASONING_DETAIL_TEXT_FIELDS = ("text", "summary", "data")


def normalize_reasoning_details(value: Any) -> List[Dict[str, Any]]:
    """Return reasoning_details entries as plain dicts (SDK objects are dumped)."""
    if not isinstance(value, (list, tuple)):
        return []
    entries: List[Dict[str, Any]] = []
    for entry in value:
        if isinstance(entry, dict):
            entries.append(dict(entry))
            continue
        model_dump = getattr(entry, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump()
            if isinstance(dumped, dict):
                entries.append(dumped)
    return entries


def accumulate_reasoning_details(chunk_entries: Any, accumulator: List[Dict[str, Any]]) -> None:
    """Merge streamed reasoning_details entries into ``accumulator``.

    Fragments that share an ``index`` and ``type`` (or have the index and no
    type) extend one entry: their text fields are concatenated and other fields
    (id, format, signature) are set once they arrive. Entries without an index
    are kept as they come.
    """
    for entry in normalize_reasoning_details(chunk_entries):
        target = _find_reasoning_detail(accumulator, entry)
        if target is None:
            accumulator.append(entry)
            continue
        for key, value in entry.items():
            if value is None:
                continue
            current = target.get(key)
            if key in _REASONING_DETAIL_TEXT_FIELDS and isinstance(value, str) and isinstance(current, str):
                target[key] = current + value
            else:
                target[key] = value


def _find_reasoning_detail(accumulator: List[Dict[str, Any]], entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Find the accumulated entry a streamed fragment belongs to, if any.

    A fragment without a ``type`` continues the latest entry with its index.
    """
    index = entry.get("index")
    if not isinstance(index, int):
        return None
    entry_type = entry.get("type")
    for existing in reversed(accumulator):
        if existing.get("index") == index and (entry_type is None or existing.get("type") == entry_type):
            return existing
    return None
