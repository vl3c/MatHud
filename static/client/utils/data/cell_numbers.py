"""Numbers as people and spreadsheets write them in a table's cells.

A table has one decimal mark, "." or ",", for all its cells. The other mark, a space, a no-break
space or an apostrophe may then set thousands apart: 1,234.5 with ".", 1.234,5 with ",". One
percent or currency sign is ignored: 45% is 45.

Pure Python: no browser imports.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

POINT = "."
COMMA = ","
DECIMAL_MARKS: Tuple[str, ...] = (POINT, COMMA)

# Written for "no value"; so read only where the other cells of the column are numbers
MISSING_WORDS = frozenset(
    ("na", "n/a", "nan", "null", "none", "-", "–", "—", "?", "#n/a", "#div/0!", "#value!", "#ref!", "#num!", "#name?")
)

_PLAIN_CHARACTERS = frozenset("0123456789.-")
_PLAIN_WITH_COMMA = frozenset("0123456789,-")
_DIGITS = frozenset("0123456789")
_SIGNS_AROUND = "%$€£¥ \u00a0\u202f"
_CURRENCY_WORDS = frozenset(("lei", "ron", "eur", "euro", "usd", "gbp", "chf"))
_CURRENCY_ENDS = frozenset([word[-1] for word in _CURRENCY_WORDS])
_NUMBER = {
    mark: re.compile(
        r"^[-+]?(?:\d+|\d{1,3}(?:" + group + r"\d{3})+|\d{1,3}(?:[ '\u2019\u00a0\u202f]\d{3})+)?"
        r"(?:" + re.escape(mark) + r"(\d*))?(?:[eE][-+]?\d+)?$"
    )
    for mark, group in ((POINT, ","), (COMMA, r"\."))
}
_EXPONENT = re.compile(r"[eE][-+]?\d+$")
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
# 8.30, 31.12 and 01.2024 are times, days and months in countries that write 1,5
_MONTH = r"(?:0?[1-9]|1[0-2])\.(?:19|20)\d\d"
_TIME_OR_MONTH = re.compile(rf"^(?:(?:[01]?\d|2[0-3])\.[0-5]\d|(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])|{_MONTH})$")
_MONTH_OF_YEAR = re.compile(rf"^{_MONTH}$")
_WHOLE_UP_TO = 2**53
_CELLS_THAT_DECIDE = 200


def read_number(text: str, decimal: str = POINT) -> Optional[float]:
    """The number a cell holds, or None when it holds none."""
    if decimal == POINT and text and _PLAIN_CHARACTERS.issuperset(text):
        return _as_float(text)
    if decimal == COMMA and text and _PLAIN_WITH_COMMA.issuperset(text):
        return _as_float(text.replace(",", "."))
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
    except (ValueError, TypeError):  # Brython raises TypeError for a text such as 2024-01-05
        return None
    return number if abs(number) <= 1.7976931348623157e308 else None


def _bare(text: str) -> str:
    """The cell without its percent or currency sign, and with a plain minus sign."""
    stripped = text.replace("\u2212", "-").strip()
    if stripped[-1:].lower() in _CURRENCY_ENDS:  # 12,50 lei; isalpha is slow in Brython
        number, _, word = stripped.rpartition(" ")
        stripped = number if word.lower() in _CURRENCY_WORDS else stripped
    if stripped.startswith("-") and len(stripped) > 1 and stripped[1] in _SIGNS_AROUND:
        stripped = "-" + stripped[1:].strip(_SIGNS_AROUND)
    return stripped.strip(_SIGNS_AROUND)


def decimal_mark_of(columns: Iterable[Sequence[str]], default: str, when_both: str) -> Tuple[str, Optional[str]]:
    """The decimal mark a table's columns are written with, and a cell that shows the choice was a guess.

    Columns whose cells only one mark explains decide (1,5 or 1.234,56 against 1.5 or 1,234.56).
    When both kinds are there, clock times, days and months (8.30, 31.12, 01.2024) do not count, then the
    larger number of columns decides, then ``when_both``. Without any, ``default`` holds. The
    cell is the first one that the other mark would read as another number.
    """
    examples: Dict[str, List[str]] = {POINT: [], COMMA: []}
    times: List[str] = []
    doubtful = None
    for cells in columns:
        mark, example, is_time = _mark_of_column(cells)
        if mark is None:
            doubtful = doubtful or example
        elif is_time:
            times.append(example or "")
        else:
            examples[mark].append(example or "")
    commas, points = len(examples[COMMA]), len(examples[POINT])
    if not commas and not points:
        return (POINT if times else default), doubtful
    if commas == points:
        decimal = when_both
    else:
        decimal = COMMA if commas > points else POINT
    others = examples[POINT if decimal == COMMA else COMMA]
    return decimal, (others[0] if others else doubtful)


def _mark_of_column(cells: Sequence[str]) -> Tuple[Optional[str], Optional[str], bool]:
    """The mark that explains a column's cells, one of these cells, and whether they may be times or months.

    Without such a mark, the cell is one that both explain (1,234), if any.
    """
    found: Dict[str, List[str]] = {POINT: [], COMMA: []}
    doubtful = None
    for cell in cells:
        if "," not in cell and "." not in cell:
            continue
        if doubtful is not None and len(cell) <= 7 and cell[-4:-3] in (".", ",") and cell[-3:].isdigit():
            if cell[0] in "123456789":
                continue  # another 1,234; a whole column of them would take seconds in Brython
        digits = cell if _is_plain(cell) else _EXPONENT.sub("", _GROUP_MARKS.sub("", _bare(cell).lstrip("+-")))
        mark, is_either = _mark_of_cell(digits)
        if mark is not None:
            found[mark].append(digits)
        elif doubtful is None and is_either:
            doubtful = cell.strip()
        if len(found[COMMA]) + len(found[POINT]) >= _CELLS_THAT_DECIDE:
            break
    if len(found[COMMA]) == len(found[POINT]):
        return None, doubtful, False
    mark = COMMA if len(found[COMMA]) > len(found[POINT]) else POINT
    is_time = mark == POINT and all(_TIME_OR_MONTH.match(digits) for digits in found[POINT])
    return mark, found[mark][0], is_time


def _is_plain(cell: str) -> bool:
    """Digits with one mark somewhere among them."""
    return _DIGITS.issuperset(cell.replace(",", "", 1) if "," in cell else cell.replace(".", "", 1))


def _mark_of_cell(digits: str) -> Tuple[Optional[str], bool]:
    """The only mark that explains a number, or None; and whether both do (1,234)."""
    if _is_plain(digits):  # the usual case, without the expressions, which are slow in Brython
        mark = COMMA if COMMA in digits else POINT
        whole, _, decimals = digits.partition(mark)
        if len(decimals) != 3:
            return (mark if decimals else None), False
        if whole == "0" or len(whole) > 3:
            return mark, False
        return None, bool(whole)
    if _ONLY_COMMA.match(digits):
        return COMMA, False
    if _ONLY_POINT.match(digits):
        return POINT, False
    return None, _EITHER.match(digits) is not None


def is_month_of_year(text: str) -> bool:
    """01.2024"""
    return _MONTH_OF_YEAR.match(text) is not None


def is_code(text: str) -> bool:
    """Digits that say more than their number: a postcode such as 010011, or an identifier of 16 or more."""
    is_long = len(text) > 15 or (len(text) > 1 and text[0] == "0")
    return is_long and _DIGITS.issuperset(text)


def is_missing_word(text: str) -> bool:
    return text.lower() in MISSING_WORDS


def number_text(value: float, decimal: str = POINT) -> str:
    """A computed number as a cell: whole numbers in full, others with 14 digits and without a stray -0."""
    if value == int(value) and abs(value) <= _WHOLE_UP_TO:
        return str(int(value))
    text = f"{value:.14g}"
    return text if decimal == POINT else text.replace(".", ",")


def given_number_text(value: Union[int, float], decimal: str = POINT) -> str:
    """A number that was given, with all its digits."""
    if isinstance(value, int) or (value == int(value) and abs(value) <= _WHOLE_UP_TO):
        return str(int(value))
    text = repr(value)
    return text if decimal == POINT else text.replace(".", ",")
