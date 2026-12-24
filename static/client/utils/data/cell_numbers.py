"""Numbers as people and spreadsheets write them in a table's cells.

A table has one decimal mark, "." or ",", for all its cells. The other mark, a space, a no-break
space or an apostrophe may then set thousands apart: 1,234.5 with ".", 1.234,5 with ",". One
percent or currency sign is ignored: 45% is 45.

Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

POINT = "."
COMMA = ","
DECIMAL_MARKS: Tuple[str, ...] = (POINT, COMMA)

# Written for "no value"; so read only where the other cells of the column are numbers
MISSING_WORDS = frozenset(
    ("na", "n/a", "nan", "null", "none", "-", "–", "—", "?", "#n/a", "#div/0!", "#value!", "#ref!", "#num!", "#name?")
)

_PLAIN_CHARACTERS = frozenset("0123456789.-")
_DIGITS = frozenset("0123456789")
_SIGNS_AROUND = "%$€£¥ \u00a0\u202f"
_NUMBER = {
    mark: re.compile(
        r"^[-+]?(?:\d+|\d{1,3}(?:" + group + r"\d{3})+|\d{1,3}(?:[ '\u2019\u00a0\u202f]\d{3})+)?"
        r"(?:" + re.escape(mark) + r"(\d*))?(?:[eE][-+]?\d+)?$"
    )
    for mark, group in ((POINT, ","), (COMMA, r"\."))
}
_GROUP_MARKS = re.compile(r"[ '\u2019\u00a0\u202f]")

# What only one of the two decimal marks explains
_ONLY_COMMA = re.compile(
    r"^\d{1,3}(?:\.\d{3})+,\d+$|^\d{1,3}(?:\.\d{3}){2,}$|^0,\d+$|^\d{4,},\d+$|^\d*,(?:\d{1,2}|\d{4,})$"
)
_ONLY_POINT = re.compile(
    r"^\d{1,3}(?:,\d{3})+\.\d*$|^\d{1,3}(?:,\d{3}){2,}$|^0\.\d+$|^\d{4,}\.\d+$|^\d*\.(?:\d{1,2}|\d{4,})$"
)
# 1,234 or 1.234: thousands or three decimals
_EITHER = re.compile(r"^\d{1,3}([.,])\d{3}$")


def read_number(text: str, decimal: str = POINT) -> Optional[float]:
    """The number a cell holds, or None when it holds none."""
    if decimal == POINT and text and _PLAIN_CHARACTERS.issuperset(text):
        return _as_float(text)
    stripped = _bare(text)
    match = _NUMBER[decimal].match(stripped)
    if match is None or not _DIGITS.intersection(stripped.split("e")[0].split("E")[0]):
        return None
    ungrouped = _GROUP_MARKS.sub("", stripped)
    if decimal == POINT:
        return _as_float(ungrouped.replace(",", ""))
    return _as_float(ungrouped.replace(".", "").replace(",", "."))


def _as_float(text: str) -> Optional[float]:
    try:
        number = float(text)
    except ValueError:
        return None
    return number if abs(number) <= 1.7976931348623157e308 else None


def _bare(text: str) -> str:
    """The cell without its percent or currency sign, and with a plain minus sign."""
    stripped = text.replace("\u2212", "-").strip()
    if stripped.startswith("-") and len(stripped) > 1 and stripped[1] in _SIGNS_AROUND:
        stripped = "-" + stripped[1:].strip(_SIGNS_AROUND)
    return stripped.strip(_SIGNS_AROUND)


def decimal_mark_of(cells: Iterable[str], default: str) -> Tuple[str, Optional[str]]:
    """The decimal mark a table's cells are written with, and a cell that shows the choice was a guess.

    Cells that only one mark explains decide (1,5 or 1.234,56 against 1.5 or 1,234.56). Without
    one, ``default`` holds, and the first cell that the other mark would read as another number
    is returned with it.
    """
    commas = points = 0
    doubtful: List[str] = []
    for cell in cells:
        if "," not in cell and "." not in cell:
            continue
        digits = _bare(cell).lstrip("+-")
        if _ONLY_COMMA.match(digits):
            commas += 1
        elif _ONLY_POINT.match(digits):
            points += 1
        elif not doubtful and _EITHER.match(digits):
            doubtful.append(cell.strip())
    if commas != points:
        return (COMMA if commas > points else POINT), None
    return default, (doubtful[0] if doubtful else None)


def is_missing_word(text: str) -> bool:
    return text.lower() in MISSING_WORDS


def number_text(value: float, decimal: str = POINT) -> str:
    """A computed number as a cell: 12 significant digits, without trailing zeros or a stray -0."""
    text = f"{value:.12g}"
    if text == "-0":
        return "0"
    return text if decimal == POINT else text.replace(".", ",")
