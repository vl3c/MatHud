"""The values of the constant parts of an expression (check_steps).

A number that is new in a step of a derivation stands for something the steps before had
written out: 0.037 for 1/27, 47.1 for 2*pi*7.5 in 2*pi*7.5*h. constant_parts gives the
values it can stand for: the numbers, the calls, and the sums and products of any of the
terms and factors without the variable; roots_and_logs adds what solving puts on them.

The tree is the one utils.algebra.polynomials describes. Pure Python.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Set, Tuple

# Terms or factors taken in every combination; of a longer sum or product only its parts and the whole
_MAX_COMBINED = 6
_SUM = ("add", "subtract")
_PRODUCT = ("multiply", "divide")


def constant_parts(tree: Any) -> Set[float]:
    """The absolute values, without 0, of the constant parts of a tree."""
    found: Set[float] = set()
    _collect(tree, found)
    return {abs(value) for value in found if value != 0 and math.isfinite(value)}


def roots_and_logs(sizes: Set[float]) -> Set[float]:
    """The square root and the logarithms of each: 1.05^t = 2 gives t = 0.6931/0.04879."""
    found: Set[float] = set()
    for value in sizes:
        found |= {math.sqrt(value), abs(math.log(value)), abs(math.log10(value))}
    found.discard(0.0)
    return found


def _collect(tree: Any, found: Set[float]) -> Optional[float]:
    """The value of tree, None when it is no constant; the values of its parts go to found."""
    value: Optional[float] = None
    kind = tree[0]
    if kind in ("num", "const"):
        value = float(tree[1])
    elif kind == "op":
        value = _operation(tree, found)
    if value is not None:
        found.add(value)
    return value


def _operation(tree: Any, found: Set[float]) -> Optional[float]:
    name, operands = tree[1], tree[2]
    if name in _SUM and len(operands) == 2:
        return _combined(_flat(tree, _SUM, "subtract"), found, product=False)
    if name in _PRODUCT and len(operands) == 2:
        return _combined(_flat(tree, _PRODUCT, "divide"), found, product=True)
    values = [_collect(operand, found) for operand in operands]
    if any(value is None for value in values):
        return None
    if len(values) == 1:
        return -float(values[0] or 0.0) if name == "unaryMinus" else values[0]
    try:
        power = float(values[0] or 0.0) ** float(values[1] or 0.0)
    except (ArithmeticError, ValueError):
        return None
    return power if name == "pow" and isinstance(power, float) and math.isfinite(power) else None


def _flat(tree: Any, names: Tuple[str, str], inverse: str) -> List[Tuple[Any, int]]:
    """The terms of a sum or the factors of a product, each with 1, or -1 when it is subtracted
    or divided by."""
    if tree[0] != "op" or tree[1] not in names or len(tree[2]) != 2:
        return [(tree, 1)]
    turned = -1 if tree[1] == inverse else 1
    first, second = tree[2]
    return _flat(first, names, inverse) + [(part, side * turned) for part, side in _flat(second, names, inverse)]


def _coefficient(tree: Any) -> float:
    """The product of the constant factors of a term: 4 for 4*x, 63 for 63."""
    result = 1.0
    for factor, side in _flat(tree, _PRODUCT, "divide"):
        value = _collect(factor, set())
        if value:
            result = result * value if side > 0 else result / value
    return result


def _combined(parts: List[Tuple[Any, int]], found: Set[float], product: bool) -> Optional[float]:
    """The value of a sum or product, None when a part is no constant; its constant parts'
    combinations go to found."""
    values: List[float] = []
    spread: List[float] = []
    for part, side in parts:
        value = _collect(part, found)
        if value is None or (product and value == 0):
            if value is None and product and side > 0:
                spread += [_coefficient(term) for term, _ in _flat(part, _SUM, "subtract")]
            continue
        values.append((value if side > 0 else 1 / value) if product else side * value)
    combinations = [1.0 if product else 0.0]
    if len(values) <= _MAX_COMBINED:
        for value in values:
            combinations += [before * value if product else before + value for before in combinations]
    else:
        for value in values:
            combinations.append(combinations[-1] * value if product else combinations[-1] + value)
        found.update(values)
    found.update(combinations[1:])
    # 25.2*63 and 25.2*4 for 25.2*(63 - 4*x)
    found.update([one * term for one in combinations[1:] for term in spread])
    return combinations[-1] if len(values) == len(parts) else None
