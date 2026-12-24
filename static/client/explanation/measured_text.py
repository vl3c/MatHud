"""What a length or an angle mark shows: the text of the model with the measured value behind it.

The number always comes from the drawing. A number in the text has to be the measured one, and a text
that is not the name of what is measured, such as "a²", "OP > r" or "Δy = -2", is shown as it is:
an "= 3" behind it would be false.

No browser imports.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

_NUMBER = r"[-−+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?"
_DEGREES = r"\s*(?:[°º˚]|degrees|deg)"
_LENGTH_UNIT = r"\s*(?:cm|mm|km|units?)[²³]?|\s+(?:m|in|ft|dm)[²³]?"
_UNIT = rf"(?:({_DEGREES})|({_LENGTH_UNIT}))"
# "= 5", "≈ 53.1°", "= 6 cm", or nothing but a number: a text that gives the measured value itself
_VALUE_AFTER_SIGN = re.compile(rf"(?:^|[=≈:]\s*)({_NUMBER}){_UNIT}?$")
# "angle 80°", "length 6 cm", "radius 5" and "right angle (90°)" can give it too, but "side 1" is a name
_VALUE_AFTER_WORD = re.compile(rf"(?<=[^\W\d_])\s+\(?({_NUMBER}){_UNIT}?\)?$")
_ONE_NAME = re.compile(r"(?:.*\bangle(?:\s+[^\W\d_]+)?|∠?\s*[^\W\d_]+)$", re.IGNORECASE)
_HELD_BACK = re.compile(rf"\?{_UNIT}?$")
_RELATION = re.compile(r"[<>≤≥≠∥⊥≅≡∝∈]")
_POWERS = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\bsquared\b|\bcubed\b")
_LOWERED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_WORD_POWERS = {"squared": 2, "cubed": 3}
# Quantities that can be negative, though the length that shows them cannot
_OF_A_PLACE = re.compile(r"\b(?:sin|cos|tan)\b|[^\W\d_]\(")
_CHANGE = re.compile(r"[Δ∆]")
_DIGIT = re.compile(r"[1-9]$")

_FULL_PLACES = 2
_EXACT = 1e-9


def value_text(value: float) -> str:
    """A measured value with its sign: "= 5" when that is all of it, "≈ 1.41" when it is rounded."""
    shown = _rounded(value)
    is_exact = abs(float(shown) - value) <= _EXACT * max(1.0, abs(value))
    return f"{'=' if is_exact else '≈'} {shown}"


def holds_back(text: str) -> bool:
    """Whether a text keeps the answer open: "?", "α = ?°"."""
    return _HELD_BACK.search(text) is not None


def length_text(text: str, value: float, start: Any, end: Any) -> str:
    """What the mark of a length between two places shows.

    Raises:
        ValueError: The text gives another value than the measured one
    """
    is_negative = (_OF_A_PLACE.search(text) is not None and min(start.x, start.y, end.x, end.y) < 0) or (
        _CHANGE.search(text) is not None and (end.x < start.x or end.y < start.y)
    )
    return _text_with_value(text, value, "", is_negative)


def angle_text(text: str, degrees: float) -> str:
    """What the mark of an angle shows.

    Raises:
        ValueError: The text gives another value than the measured one
    """
    if _DIGIT.match(text) and not _is_rounded_value(text, degrees):
        text = f"∠{text}"
    return _text_with_value(text, degrees, "°", False)


def _text_with_value(text: str, value: float, unit: str, is_negative: bool) -> str:
    """The text with the value behind it, or as it is where the value does not belong.

    A number the text gives itself is replaced by the measured one, so "≈ 53°" shows as "≈ 53.13°".
    With a power, "a² = 9" is right on a length of 3.
    """
    if holds_back(text) or _RELATION.search(text):
        return text
    shown = value_text(value)
    given = _given_value(text, value, unit)
    powers = [_WORD_POWERS.get(power) or int(power.translate(_LOWERED)) for power in _POWERS.findall(text)]
    if given is not None:
        number = given.group(1)
        if not any(_is_rounded_value(number.lstrip("-−"), _raised(value, power)) for power in (1, *powers)):
            raise ValueError(_wrong_value(text, f"{shown[2:]}{unit}", unit))
        is_negative = is_negative or number[0] in "-−"
    if powers or is_negative:
        return text
    if given is not None:
        unit = unit or (given.group(3) or "").rstrip()
        text = text[: given.start()]
    text = text.rstrip("=≈: ")
    if not text:
        return f"{shown[2:] if shown.startswith('=') else shown}{unit}"
    return f"{text} {shown}{unit}"


def _given_value(text: str, value: float, unit: str) -> Optional[Any]:
    """The match of the value that a text gives, with the number and its unit; None without one."""
    after_sign = _VALUE_AFTER_SIGN.search(text)
    if after_sign is not None:
        return after_sign
    after_word = _VALUE_AFTER_WORD.search(text)
    if after_word is None or (after_word.group(2) and not unit):  # "sin 30°" is a length
        return None
    has_unit = bool(after_word.group(2) or after_word.group(3))
    if _is_rounded_value(after_word.group(1), value):
        return after_word
    return after_word if has_unit and _ONE_NAME.match(text[: after_word.start()]) else None


def _wrong_value(text: str, shown: str, unit: str) -> str:
    advice = "leave the number out, it is added"
    if not unit:
        advice += "; for anything but the length use a line or label mark"
    return f"text says '{text}', but on this drawing it measures {shown}; {advice}"


def _raised(value: float, power: int) -> float:
    return float(value**power) if power <= 9 and abs(value) < 1e9 else math.inf


def _is_rounded_value(given: str, value: float) -> bool:
    """Whether a number is the value, rounded to as many decimals as it is written with."""
    number = given.replace("−", "-").replace(",", ".")
    decimals = len(number.split(".")[1]) if "." in number and "e" not in number.lower() else 0
    return abs(float(number) - value) <= 0.5000001 * 10.0**-decimals


def _rounded(value: float) -> str:
    """At most two decimals, but three digits of a small number, and no zeros at the end."""
    size = abs(value)
    if size >= 1e7 or 0 < size < 1e-3:
        return f"{value:.3g}"
    decimals = _FULL_PLACES
    if 0 < size < 0.1:
        decimals = 2 - math.floor(math.log10(size))
    text = f"{value:.{decimals}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text in ("-0", "") else text
