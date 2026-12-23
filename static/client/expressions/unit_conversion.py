"""The convert tool: math.js converts, after common unit names it does not know are translated."""

from __future__ import annotations

import re
from typing import Dict, Tuple, Union

from browser import window

# Digits kept of a result: 3 ft is 0.9144 m, not 0.9144000000000001 m
_PRECISION = 14

# Names math.js reads as something else or not at all, and the ones it knows
_UNIT_NAMES: Dict[str, str] = {
    "min": "minute",
    "mins": "minute",
    "sec": "second",
    "secs": "second",
    "yr": "year",
    "metre": "meter",
    "metres": "meter",
    "kilometre": "kilometer",
    "kilometres": "kilometer",
    "pound": "lb",
    "pounds": "lb",
    "ounces": "oz",
    "kmh": "kph",
    "kmph": "kph",
    "calorie": "cal",
    "calories": "cal",
    "kilocalorie": "kcal",
    "kilocalories": "kcal",
    "nmi": "nauticalmile",
    "nauticalmiles": "nauticalmile",
    "ly": "lightyear",
    "lightyears": "lightyear",
}

# Units added to math.js: name, definition, and which prefixes it takes ("short" allows kcal)
_NEW_UNITS: Tuple[Tuple[str, str, str], ...] = (
    ("mph", "1 mile/hour", "none"),
    ("kph", "1 km/hour", "none"),
    ("cal", "4.184 J", "short"),
    ("lightyear", "9460730472580800 m", "none"),
    ("nauticalmile", "1852 m", "none"),
)

# C and F are coulomb and farad in math.js. Neither converts into the other or into kelvin, so
# two of these letters together can only mean temperatures.
_TEMPERATURES: Dict[str, str] = {"C": "degC", "°C": "degC", "F": "degF", "°F": "degF", "K": "K"}

_WORD = re.compile(r"[A-Za-z]+")


def convert(value: Union[int, float], from_unit: str, to_unit: str) -> str:
    """``value`` in ``to_unit`` as text with its unit, or an error message."""
    try:
        _define_new_units()
        source, target = _unit_names(from_unit, to_unit)
        result = window.math.evaluate(f"{value} {source} to {target}")
        return str(window.math.format(result, _PRECISION))
    except Exception as e:
        return f"Error: {e} {getattr(e, 'message', str(e))}"


def _define_new_units() -> None:
    """Add the units math.js lacks; once per page, since it refuses a unit it already has."""
    for name, definition, prefixes in _NEW_UNITS:
        if not window.math.Unit.isValuelessUnit(name):
            window.math.createUnit(name, {"definition": definition, "prefixes": prefixes})


def _unit_names(from_unit: str, to_unit: str) -> Tuple[str, str]:
    source, target = from_unit.strip(), to_unit.strip()
    source_temperature, target_temperature = _temperature(source), _temperature(target)
    if source_temperature and target_temperature:
        return source_temperature, target_temperature
    return _known_names(source), _known_names(target)


def _temperature(unit: str) -> str:
    """The math.js name of a temperature unit, or "" for another unit."""
    if unit in _TEMPERATURES.values():
        return unit
    if unit.lower() in ("celsius", "fahrenheit", "kelvin"):
        return _TEMPERATURES[unit[0].upper()]
    return _TEMPERATURES.get(unit, "")


def _known_names(unit: str) -> str:
    """``unit`` with each name in it, as in "miles/hour", replaced by one math.js knows."""
    for spaced in ("nautical mile", "light year"):
        unit = unit.replace(spaced, spaced.replace(" ", ""))
    return _WORD.sub(lambda match: _UNIT_NAMES.get(match.group(0), match.group(0)), unit)
