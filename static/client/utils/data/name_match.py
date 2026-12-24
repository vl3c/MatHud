"""Finding a column or a value by the name somebody wrote for it.

The exact name wins. Otherwise case, spaces and signs are ignored (height_cm for "Height (cm)"),
but only when one candidate fits: the genotypes aa, Aa and AA stay three.

Pure Python: no browser imports.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

_LISTED = 12
_SIGNS = frozenset(" \u00a0\t_-–()[]{}/\\.,;:'\"%°^*+=<>|!?#&@~`$€£¥")


def loose(name: str) -> str:
    """A name without case, spaces and signs; x² is not x, and the micro sign is the Greek letter."""
    folded = name.casefold().replace("\u00b5", "\u03bc")  # Brython's casefold leaves the micro sign
    return "".join([character for character in folded if character not in _SIGNS])


def match_name(wanted: str, names: Sequence[str]) -> Optional[int]:
    """The index of the one name that fits, None when none or several do."""
    if wanted in names:
        return names.index(wanted)
    folded = [index for index, name in enumerate(names) if name.casefold() == wanted.casefold()]
    if len(folded) == 1:
        return folded[0]
    reduced = loose(wanted)
    fitting = [index for index, name in enumerate(names) if reduced and loose(name) == reduced]
    return fitting[0] if len(fitting) == 1 else None


def match_value(wanted: str, values: Sequence[str]) -> Optional[int]:
    """The index of the one value that fits; only case and spaces are ignored, as A+ and A- differ."""
    if wanted in values:
        return values.index(wanted)
    folded = "".join(wanted.casefold().split())
    fitting = [index for index, value in enumerate(values) if "".join(value.casefold().split()) == folded]
    return fitting[0] if len(fitting) == 1 else None


def column_index(wanted: str, headings: Sequence[str]) -> int:
    """
    Raises:
        ValueError: No column has the name, or several could be meant
    """
    name = unquoted(str(wanted).strip())
    index = match_name(name, headings)
    if index is None:
        raise ValueError(f"there is no column '{name}'; the columns are {listed(headings)}")
    return index


def unquoted(text: str) -> str:
    """The text without one pair of quotes around it."""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        return text[1:-1]
    return text


def listed(names: Sequence[str], limit: int = _LISTED) -> str:
    """Names for a message: 'a', 'b', 'c' and 4 more."""
    shown: List[str] = [f"'{name}'" for name in names[:limit]]
    more = len(names) - limit
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")
