"""Number functions that expressions call and math.js computes (sqrt, pow, det, round, ...)."""

from __future__ import annotations

import math
from random import uniform
from typing import Any, Sequence, Union

from browser import window

Number = Union[int, float]


def try_convert_to_number(value: Any) -> Any:
    try:
        return float(value)
    except Exception:
        return value


def sqrt(x: Number) -> Any:
    try:
        result = window.math.format(window.math.sqrt(x))
        return try_convert_to_number(result)
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def pow(x: Number, exp: Number) -> Any:
    try:
        result = window.math.format(window.math.pow(x, exp))
        return try_convert_to_number(result)
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def det(matrix: Sequence[Sequence[Number]]) -> Any:
    try:
        result = window.math.format(window.math.det(matrix))
        return try_convert_to_number(result)
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def convert(value: Number, from_unit: str, to_unit: str) -> Any:
    try:
        return window.math.format(window.math.evaluate(f"{value} {from_unit} to {to_unit}"))
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def random(min_value: Number = 0, max_value: Number = 1) -> float:
    return uniform(min_value, max_value)


def round(value: Number, ndigits: int = 0) -> float:
    """Round half away from zero, as math.js does (Python's round() rounds half to even:
    round(2.5) is 2), so an expression rounds alike whichever evaluator runs it."""
    if isinstance(value, int) and ndigits >= 0:
        return value  # already exact (a float would lose digits of a large integer)
    if 0 <= ndigits <= 15:
        return float(window.math.round(value, ndigits))  # math.js corrects 1.005 -> 1.01
    if ndigits < 0:
        step = 10.0**-ndigits  # round to tens, hundreds, ...
        return math.copysign(math.floor(abs(value) / step + 0.5) * step, value)
    scale = 10.0**ndigits
    return math.copysign(math.floor(abs(value) * scale + 0.5) / scale, value)
