"""The functions expressions may call, one row per function.

ExpressionValidator (the whitelist, aliases, superscript notation and both Python
evaluation namespaces) and mathjs_evaluation (Python-only routing and the names math.js knows)
derive their tables from the rows below, so a function is described in one place.

Adding a function:
    1. Add a row to ``FUNCTIONS``. ``python`` is the callable, or its name in
       ``function_implementations`` as a string (resolved on first use, so this module never
       imports the browser). Set ``mathjs`` when math.js knows it under another name and
       ``None`` when math.js lacks it; mark it ``python_only`` when Python must compute it.
    2. When ``described`` is true (the default), also name it in the hand-written
       ``evaluate_expression`` description in ``server/tool_definitions/evaluation.py``;
       ``server_tests/test_expression_functions.py`` fails until both agree.
    3. Set ``sympy`` when ``server/sympy_cas.py`` accepts it (the same test checks the
       SymPy table).
    4. A ``curve_safe`` row of exactly one argument needs sample points in
       ``client_tests/test_expression_functions.py``, which compares its Python value with
       math.js in the browser.

Pure Python (no browser imports), so server-side pytest imports it directly.
"""

from __future__ import annotations

import ast
import keyword
import math
import random
import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Type, Union, cast

PythonFunction = Union[Callable[..., Any], str]
Arity = Tuple[int, Optional[int]]


class ExpressionFunction:
    """One function expressions may call.

    Attributes:
        name: The canonical name, as fix_math_expression writes it.
        python: The callable, or its name in function_implementations (resolved lazily).
        arity: (min, max) argument counts, max None for variadic. Not enforced; tests
            check it against the callable's signature and the SymPy table.
        mathjs: The name math.js knows it by, or None when math.js lacks it.
        aliases: Spellings rewritten to name when "(" follows them (sine( -> sin().
        curve_safe: Allowed in parametric curves (the curve namespace, FUNCTIONS_CURVE in
            compiled_expression). Function and piecewise plots still use the full namespace.
        superscript: sin²(x) means sin(x)^2.
        inverse: The function a superscript ⁻¹ names (sin⁻¹ -> asin), if any.
        python_only: Python must compute it (math.js lacks it).
        sympy: The server's SymPy parser (sympy_cas) accepts it.
        described: Named in the evaluate_expression tool description.
    """

    __slots__ = (
        "name",
        "python",
        "arity",
        "mathjs",
        "aliases",
        "curve_safe",
        "superscript",
        "inverse",
        "python_only",
        "sympy",
        "described",
    )

    def __init__(
        self,
        name: str,
        python: PythonFunction,
        arity: Arity,
        *,
        mathjs: Optional[str] = "",
        aliases: Tuple[str, ...] = (),
        curve_safe: bool = False,
        superscript: bool = False,
        inverse: Optional[str] = None,
        python_only: bool = False,
        sympy: bool = False,
        described: bool = True,
    ) -> None:
        self.name = name
        self.python = python
        self.arity = arity
        # "" means math.js uses the same name
        self.mathjs: Optional[str] = name if mathjs == "" else mathjs
        self.aliases = aliases
        self.curve_safe = curve_safe
        self.superscript = superscript
        self.inverse = inverse
        self.python_only = python_only
        self.sympy = sympy
        self.described = described

    def __repr__(self) -> str:
        return f"ExpressionFunction({self.name!r})"


# Reciprocal trigonometric functions and their inverses, which Python's math module lacks.
# They follow math.js: acot(x) = atan(1/x), so acot(0) = pi/2 and acot(-1) = -pi/4.
def _sec(x: float) -> float:
    return 1 / math.cos(x)


def _csc(x: float) -> float:
    return 1 / math.sin(x)


def _cot(x: float) -> float:
    return 1 / math.tan(x)


def _asec(x: float) -> float:
    return math.acos(1 / x)


def _acsc(x: float) -> float:
    return math.asin(1 / x)


def _acot(x: float) -> float:
    return math.pi / 2 if x == 0 else math.atan(1 / x)


def _randint(a: int, b: int) -> int:
    """A random integer in [a, b] (math.js has no inclusive equivalent)."""
    return random.randint(a, b)


def _ln(x: float) -> float:
    return math.log(x)


def _log(x: float, base: Optional[float] = None) -> float:
    """log(x) to base 10, as on calculators, and log(x, b) to base b."""
    return math.log10(x) if base is None else math.log(x, base)


# Calculator functions, following math.js 15.3.0 so plots and evaluate_expression agree.
def _mod(x: float, y: float) -> float:
    """The floored remainder (its sign is the divisor's): mod(-7, 3) = 2, mod(7, -3) = -2.

    A zero divisor gives x, as math.js does (Python's % raises instead).
    """
    return x if y == 0 else x % y


def _nthroot(x: float, n: float) -> float:
    """The real n-th root, as math.js nthRoot: nthroot(-8, 3) = -2, nthroot(16, -2) = 0.25.

    Raises:
        ValueError: for n = 0, and for a negative x unless n is an odd integer.
    """
    if n == 0:
        raise ValueError("nthroot: the root n must not be 0")
    if x < 0:
        if n != int(n) or int(n) % 2 == 0:
            raise ValueError("nthroot: the root must be odd when the value is negative")
        return -float((-x) ** (1 / n))
    return float(x ** (1 / n))


def _gamma(x: float) -> float:
    """Γ(x), by the reflection formula below 0, where Brython 3.15's math.gamma fails for some x."""
    if x >= 0 or x == math.floor(x) or math.isinf(x):
        return math.gamma(x)
    nearest = round(x)
    sine = math.sin(math.pi * (x - nearest)) * (-1 if nearest % 2 else 1)
    try:
        return math.pi / (sine * math.gamma(1 - x))
    except OverflowError:  # Γ(1 - x) is too large, so Γ(x) is nearly 0
        return 0.0


def _sign(x: Any) -> Any:
    """-1, 0 or 1 for a real number (NaN stays NaN); z/|z| for a complex number (0 at 0)."""
    if isinstance(x, complex):
        return x / abs(x) if x != 0 else 0.0
    if x != x:  # NaN
        return x
    return float((x > 0) - (x < 0))


# Parts of a complex number; a real number is its own real part, with angle 0 or pi.
def _re(z: Any) -> Any:
    return z.real if isinstance(z, complex) else z


def _im(z: Any) -> Any:
    return z.imag if isinstance(z, complex) else 0.0


def _arg(z: Any) -> float:
    """The angle of z, between -pi and pi: arg(-1) = pi."""
    if isinstance(z, complex):
        return math.atan2(z.imag, z.real)
    return math.atan2(0.0, z)


def _conj(z: Any) -> Any:
    return z.conjugate() if isinstance(z, complex) else z


_F = ExpressionFunction
_ONE: Arity = (1, 1)


def _elementary(name: str, python: PythonFunction, arity: Arity = _ONE, **options: Any) -> ExpressionFunction:
    """A row allowed in curves, with superscript notation, that SymPy accepts (sin, log, exp...)."""
    return ExpressionFunction(name, python, arity, curve_safe=True, superscript=True, sympy=True, **options)


FUNCTIONS: Tuple[ExpressionFunction, ...] = (
    _elementary("sin", math.sin, aliases=("sine",), inverse="asin"),
    _elementary("cos", math.cos, aliases=("cosine",), inverse="acos"),
    _elementary("tan", math.tan, aliases=("tangent",), inverse="atan"),
    _elementary("sqrt", "sqrt", aliases=("square root",)),
    # static/mathjs_notation.js gives math.js these two meanings (its own log is natural)
    _elementary("ln", _ln),
    _elementary("log", _log, (1, 2), aliases=("logarithm",)),
    _elementary("log10", math.log10, aliases=("logarithm10",)),
    _elementary("log2", math.log2, aliases=("logarithm2",)),
    _F("factorial", math.factorial, _ONE, aliases=("fact",), curve_safe=True, sympy=True),
    _elementary("asin", math.asin, aliases=("arcsine", "arcsin")),
    _elementary("acos", math.acos, aliases=("arccosine", "arccos")),
    _elementary("atan", math.atan, aliases=("arctangent", "arctan")),
    _elementary("sinh", math.sinh, aliases=("hyperbolic sine",), inverse="asinh"),
    _elementary("cosh", math.cosh, aliases=("hyperbolic cosine",), inverse="acosh"),
    _elementary("tanh", math.tanh, aliases=("hyperbolic tangent",), inverse="atanh"),
    _elementary("sec", _sec, inverse="asec"),
    _elementary("csc", _csc, inverse="acsc"),
    _elementary("cot", _cot, inverse="acot"),
    _elementary("asec", _asec, aliases=("arcsec",)),
    _elementary("acsc", _acsc, aliases=("arccsc",)),
    _elementary("acot", _acot, aliases=("arccot",)),
    _elementary("asinh", math.asinh),
    _elementary("acosh", math.acosh),
    _elementary("atanh", math.atanh),
    _elementary("exp", math.exp, aliases=("exponential",)),
    _elementary("abs", abs, aliases=("absolute",)),
    _F("pow", "pow", (2, 2), aliases=("power",), curve_safe=True, sympy=True),
    _F("bin", bin, _ONE, aliases=("binary",)),
    _F("det", "det", _ONE, aliases=("determinant",)),
    _F("arrangements", "arrangements", (2, 2), mathjs="permutations"),
    _F("permutations", "permutations", (1, 2)),
    _F("combinations", "combinations", (2, 2)),
    _F("limit", "limit", (3, 3), mathjs=None, aliases=("lim",), described=False),
    _F("derive", "derivative", (2, 2), mathjs=None, aliases=("derivative", "derivate"), described=False),
    _F("integrate", "integral", (2, 4), mathjs=None, aliases=("integral",), described=False),
    _F("simplify", "simplify", _ONE, described=False),
    _F("expand", "expand", _ONE, mathjs=None, described=False),
    _F("factor", "factor", _ONE, mathjs=None, described=False),
    _F("solve", "solve", (2, 2), mathjs=None, described=False),
    _F("random", "random", (0, 2), aliases=("rand",)),
    _F("round", "round", (1, 2), curve_safe=True),
    _F("gcd", "gcd", (1, None)),
    _F("lcm", "lcm", (1, None)),
    _F("is_prime", "is_prime", _ONE, mathjs=None, python_only=True),
    _F("prime_factors", "prime_factors", _ONE, mathjs=None, python_only=True),
    _F("mod_pow", "mod_pow", (3, 3), mathjs=None, python_only=True),
    _F("mod_inverse", "mod_inverse", (2, 2), mathjs=None, python_only=True),
    _F("next_prime", "next_prime", _ONE, mathjs=None, python_only=True),
    _F("prev_prime", "prev_prime", _ONE, mathjs=None, python_only=True),
    _F("totient", "totient", _ONE, mathjs=None, python_only=True),
    _F("divisors", "divisors", _ONE, mathjs=None, python_only=True),
    _F("mean", "mean", _ONE),
    _F("median", "median", _ONE),
    _F("mode", "mode", _ONE),
    _F("stdev", "stdev", _ONE, mathjs="std", aliases=("std",)),
    _F("variance", "variance", _ONE, aliases=("var",)),
    # math.js has std(L, "uncorrected") for the population SD; its "biased" divides by n + 1, so the
    # population figures get their own names and Python's routine (the statistics tool's)
    _F("pstdev", "pstdev", _ONE, mathjs=None, python_only=True),
    _F("pvariance", "pvariance", _ONE, mathjs=None, python_only=True),
    _F("ceil", math.ceil, _ONE, curve_safe=True, sympy=True),
    _F("floor", math.floor, _ONE, curve_safe=True, sympy=True),
    _F("trunc", math.trunc, _ONE, mathjs="fix", curve_safe=True),
    _F("max", max, (1, None), curve_safe=True, sympy=True),
    _F("min", min, (1, None), curve_safe=True, sympy=True),
    _F("sum", sum, (1, 2)),
    _F("mod", _mod, (2, 2), curve_safe=True, sympy=True),
    _F("nthroot", _nthroot, (2, 2), mathjs="nthRoot", aliases=("nthRoot",), curve_safe=True, sympy=True),
    _F("cbrt", math.cbrt, _ONE, curve_safe=True, sympy=True),
    _F("atan2", math.atan2, (2, 2), curve_safe=True, sympy=True),
    _F("sign", _sign, _ONE, aliases=("sgn",), curve_safe=True, sympy=True),
    _F("gamma", _gamma, _ONE, curve_safe=True, sympy=True),
    _F("erf", math.erf, _ONE, curve_safe=True, sympy=True),
    _F("re", _re, _ONE, aliases=("real",), sympy=True),
    _F("im", _im, _ONE, aliases=("imag",), sympy=True),
    _F("arg", _arg, _ONE, sympy=True),
    _F("conj", _conj, _ONE, aliases=("conjugate",), sympy=True),
    _F("randint", _randint, (2, 2), mathjs=None, python_only=True),
    _F("summation", "summation", (4, 4), mathjs=None, python_only=True),
    _F("product", "product", (4, 4), mathjs=None, python_only=True),
    _F("arithmetic_sum", "arithmetic_sum", (3, 3), mathjs=None, python_only=True),
    _F("geometric_sum", "geometric_sum", (3, 3), mathjs=None, python_only=True),
    _F("geometric_sum_infinite", "geometric_sum_infinite", (2, 2), mathjs=None, python_only=True),
    _F("ratio_test", "ratio_test", (2, 2), mathjs=None, python_only=True),
    _F("root_test", "root_test", (2, 2), mathjs=None, python_only=True),
    _F("p_series_test", "p_series_test", _ONE, mathjs=None, python_only=True),
)

BY_NAME: Dict[str, ExpressionFunction] = {row.name: row for row in FUNCTIONS}

# Constants in both evaluation namespaces (∞ is written inf for Python, Infinity by math.js)
CONSTANTS: Dict[str, float] = {"pi": math.pi, "e": math.e, "inf": math.inf, "Infinity": math.inf}

# The AST node types an expression may contain
ALLOWED_NODES: Tuple[Type[ast.AST], ...] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Constant,
    ast.Name,
    ast.BinOp,
    ast.UnaryOp,
    ast.Expression,
    ast.Call,
    ast.List,
)

# Names a call may name. pi and e are listed too, as before; only calls consult the set.
ALLOWED_FUNCTIONS: FrozenSet[str] = frozenset(BY_NAME) | frozenset(("pi", "e"))

# Functions whose superscript applies to the result: sin²(x) = sin(x)^2
SUPERSCRIPT_NAMES: FrozenSet[str] = frozenset(row.name for row in FUNCTIONS if row.superscript)

# Every spelling of those functions (names and call aliases, "hyperbolic sine" too) and
# the name it stands for, so sine²(x) is sin(x)^2 rather than sin(e^2)*(x)
SUPERSCRIPT_SPELLINGS: Dict[str, str] = {
    spelling: row.name for row in FUNCTIONS if row.superscript for spelling in (row.name,) + row.aliases
}

# A superscript ⁻¹ on these names the inverse function: sin⁻¹(x) = asin(x)
INVERSE_NAMES: Dict[str, str] = {row.name: row.inverse for row in FUNCTIONS if row.inverse is not None}

# Aliases and the names they stand for, only before "(" (sine -> sin); see replace_aliases
CALL_ALIASES: Dict[str, str] = {alias: row.name for row in FUNCTIONS for alias in row.aliases}

# Functions computed in Python because math.js lacks them
PYTHON_ONLY_NAMES: FrozenSet[str] = frozenset(row.name for row in FUNCTIONS if row.python_only)

# Names math.js knows under another name (arrangements -> permutations, stdev -> std, trunc -> fix,
# nthroot -> nthRoot)
MATHJS_RENAMES: Dict[str, str] = {
    row.name: row.mathjs for row in FUNCTIONS if row.mathjs is not None and row.mathjs != row.name
}

# Spellings the tools accept that math.js lacks, as calls (sgn(x) -> sign(x)): the CAS tools
# hand their input to math.js for the numeric checks without rewriting it
MATHJS_ALIASES: Dict[str, str] = {"sgn": "sign"}

# Functions allowed in parametric curves
CURVE_NAMES: FrozenSet[str] = frozenset(row.name for row in FUNCTIONS if row.curve_safe)

# The imaginary unit: fix_math_expression writes i as j for Python (2i -> 2j, i alone -> j)
IMAGINARY_UNITS: FrozenSet[str] = frozenset(("i", "j"))

# Names a variable (or, later, a parameter) may not take: function names, constants, the
# imaginary unit and Python keywords (2in becomes 2*in, a syntax error).
# Call-only aliases (power, binary, var, fact, rand, lim, std, sine...) stay free: they
# name a function only when "(" follows them.
RESERVED_NAMES: FrozenSet[str] = frozenset(BY_NAME) | frozenset(CONSTANTS) | IMAGINARY_UNITS | frozenset(keyword.kwlist)


def _resolve(row: ExpressionFunction) -> Callable[..., Any]:
    """The row's callable; a string names one in function_implementations (imported here, on first use)."""
    if isinstance(row.python, str):
        from expressions import function_implementations

        return cast(Callable[..., Any], getattr(function_implementations, row.python))
    return row.python


def _namespace(rows: Tuple[ExpressionFunction, ...]) -> Dict[str, Any]:
    namespace: Dict[str, Any] = {row.name: _resolve(row) for row in rows}
    namespace.update(CONSTANTS)
    return namespace


def build_python_namespace() -> Dict[str, Any]:
    """Every function and constant, for evaluating expressions in x (callers cache it)."""
    return _namespace(FUNCTIONS)


def build_curve_namespace() -> Dict[str, Any]:
    """The curve-safe functions and the constants, for parametric curves (callers cache it)."""
    return _namespace(tuple(row for row in FUNCTIONS if row.curve_safe))


_NAN = float("nan")


def _real_sqrt(value: float) -> float:
    return math.sqrt(value) if value >= 0 else _NAN


def _real_ln(value: float) -> float:
    return math.log(value) if value > 0 else _NAN


def _real_log(value: float, base: Optional[float] = None) -> float:
    if not value > 0:
        return _NAN
    if base is None:
        return math.log10(value)
    if not (base > 0 and base != 1):
        return _NAN
    return math.log(value, base)


def _real_log10(value: float) -> float:
    return math.log10(value) if value > 0 else _NAN


def _real_log2(value: float) -> float:
    return math.log2(value) if value > 0 else _NAN


def _real_asin(value: float) -> float:
    return math.asin(value) if -1 <= value <= 1 else _NAN


def _real_acos(value: float) -> float:
    return math.acos(value) if -1 <= value <= 1 else _NAN


def _real_acosh(value: float) -> float:
    return math.acosh(value) if value >= 1 else _NAN


def _real_atanh(value: float) -> float:
    return math.atanh(value) if -1 < value < 1 else _NAN


# Real versions of the curve functions that are undefined on part of the real line: NaN
# outside their domain instead of an exception (slow in Brython) or a complex value
_REAL_OVERRIDES: Dict[str, Callable[..., float]] = {
    "sqrt": _real_sqrt,
    "ln": _real_ln,
    "log": _real_log,
    "log10": _real_log10,
    "log2": _real_log2,
    "asin": _real_asin,
    "acos": _real_acos,
    "acosh": _real_acosh,
    "atanh": _real_atanh,
}


def build_real_namespace() -> Dict[str, Any]:
    """The curve namespace with real sqrt, ln, log, asin, acos, acosh and atanh that give NaN
    outside their domain, for evaluating on a grid (implicit curves and regions), where
    whole areas are undefined. Callers cache it."""
    namespace = build_curve_namespace()
    for name, function in _REAL_OVERRIDES.items():
        if name in namespace:
            namespace[name] = function
    return namespace


# ----- Rewrites by whole tokens -----
# Identifiers and number literals (with an optional exponent), matched whole from left to
# right, so a name inside a longer identifier (kiln, x2ln, artifact) is never a match while
# one after a number (2ln(x), 1e3sine(x), 2.5ln(x)) is.
# Note: "[-+]" rather than "[+-]" -- Brython's re fails to match "e-5" with the latter.
_TOKEN = r"[a-zA-Z_][a-zA-Z_0-9]*|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
# Call aliases with a space ("hyperbolic sine") are tried, with their "(" or "|", before any
# identifier, so they match only where they start a token: after a name such as x their
# first word joins it, and "sine(" is then matched as an alias on its own.
# The character class is written by hand, since re.escape would also escape the space
_SPACED_CALL_ALIASES = sorted((alias for alias in CALL_ALIASES if " " in alias), key=lambda a: (-len(a), a))
_ALIAS_PATTERN = re.compile("|".join([alias + "[(|]" for alias in _SPACED_CALL_ALIASES] + [_TOKEN]))


def _minimal_substrings(texts: List[str]) -> Tuple[str, ...]:
    """The texts that contain none of the others: any text occurs only where one of these does."""
    return tuple(text for text in texts if not any(other != text and other in text for other in texts))


# Text that must occur for replace_aliases to change anything ("sine(" also covers "cosine(")
_ALIAS_HINTS = _minimal_substrings(
    sorted([alias + "(" for alias in CALL_ALIASES] + [alias + "|" for alias in CALL_ALIASES])
)


def _calls_with_bars(text: str, alias: str, bar: int) -> bool:
    """True when the bar at text[bar] opens the argument of the one-argument alias before it.

    As replace_absolute_bars reads it (bars pair left to right, a function's last word is
    checked), so math.js text keeps the meaning fix_math_expression gives it in Python mode:
    cosine|x| -> cos|x|, while |sine| keeps its variable.
    """
    return alias.split()[-1] in _UNARY_SPELLINGS and text.count("|", 0, bar) % 2 == 0 and "|" in text[bar + 1 :]


def _replace_alias(match: re.Match[str]) -> str:
    token = match.group(0)
    text = match.string
    if token[-1] in "(|":  # a call alias with a space, matched with its "(" or "|"
        alias = token[:-1]
        if token[-1] == "(" or _calls_with_bars(text, alias, match.end() - 1):
            return CALL_ALIASES[alias] + token[-1]
        return token
    call_target = CALL_ALIASES.get(token)
    following = text[match.end() : match.end() + 1]
    if call_target is not None and (
        following == "(" or (following == "|" and _calls_with_bars(text, token, match.end()))
    ):
        return call_target
    return token


def replace_aliases(text: str) -> str:
    """Rewrite aliases as canonical names, each matched as a whole token.

    They change only when "(" follows, or the bar that opens the argument of a
    one-argument function: sine(x) -> sin(x), 2sine(x) -> 2sin(x), cosine|x| -> cos|x|.
    Names that merely contain an alias stay: artifact(3), myvar(2).
    """
    if not any(hint in text for hint in _ALIAS_HINTS):
        return text
    return _ALIAS_PATTERN.sub(_replace_alias, text)


# Identifiers and number literals, matched whole (also used for implicit multiplication)
TOKEN_PATTERN = re.compile(_TOKEN)
# Text that must occur for rename_for_mathjs or calls_python_only to find anything
_RENAME_HINTS = tuple(sorted(name + "(" for name in list(MATHJS_RENAMES) + list(MATHJS_ALIASES)))
_PYTHON_ONLY_HINTS = _minimal_substrings(sorted(PYTHON_ONLY_NAMES))


def _rename_call(match: re.Match[str]) -> str:
    token = match.group(0)
    target = MATHJS_RENAMES.get(token) or MATHJS_ALIASES.get(token)
    if target is not None and match.string[match.end() : match.end() + 1] == "(":
        return target
    return token


# The remainder operator with the spaces around it; math.js reads "mod" with the same precedence
_PERCENT = re.compile(r"\s*%\s*")
# Absolute value bars, paired left to right: |a|b|c| is abs(a)b abs(c)... as before
_ABSOLUTE_BARS = re.compile(r"\|(.*?)\|")
# Spellings of the functions that take one argument: a bar right after them is the argument
# (ln|x| is ln(abs(x))), not a product. mod, atan2, nthroot and pow are left out.
_UNARY_SPELLINGS: FrozenSet[str] = frozenset(
    spelling for row in FUNCTIONS if row.arity[0] == 1 for spelling in (row.name,) + row.aliases
)


# The trig, inverse trig and hyperbolic functions, logs, exp and roots: calculator keys a
# writer may use without parentheses (sin x, ln x), in every one-word spelling. The tools
# refuse that spelling with the call to write (cas_text.misspellings); they never rewrite it.
_TRIG_NAMES = ("sin", "cos", "tan", "sec", "csc", "cot")
_CALCULATOR_NAMES = (
    _TRIG_NAMES
    + tuple("a" + name for name in _TRIG_NAMES)
    + ("sinh", "cosh", "tanh", "asinh", "acosh", "atanh")
    + ("ln", "log", "log10", "log2", "exp", "sqrt", "cbrt", "abs")
)
# The reciprocal hyperbolic functions: math.js and SymPy know them, the expression table does not
_RECIPROCAL_HYPERBOLIC = ("sech", "csch", "coth")
CALCULATOR_SPELLINGS: FrozenSet[str] = frozenset(
    spelling for name in _CALCULATOR_NAMES for spelling in (name,) + BY_NAME[name].aliases if " " not in spelling
) | frozenset(_RECIPROCAL_HYPERBOLIC)
# Names either engine knows as a function: never taken for a glued call (sech is not sec(h))
ENGINE_FUNCTION_NAMES: FrozenSet[str] = (
    frozenset(BY_NAME)
    | frozenset(CALL_ALIASES)
    | frozenset(_RECIPROCAL_HYPERBOLIC + ("asech", "acsch", "acoth", "sinc", "sgn", "ceil", "nthroot"))
)
# The ones a writer may glue to a one-letter operand, with one letter before them: sinx, lnx,
# xlnx, sqrtx, sinhx, asinhx, sechx (refused with a hint, never rewritten)
GLUED_CALL_NAMES: FrozenSet[str] = frozenset(
    _TRIG_NAMES
    + tuple("a" + name for name in _TRIG_NAMES)
    + ("sinh", "cosh", "tanh", "asinh", "acosh", "atanh")
    + _RECIPROCAL_HYPERBOLIC
    + ("ln", "log", "exp", "sqrt")
)


def _absolute_value(match: re.Match[str]) -> str:
    before = match.string[: match.start()].rstrip()
    tokens = list(TOKEN_PATTERN.finditer(before))
    called = bool(tokens) and tokens[-1].end() == len(before) and tokens[-1].group(0) in _UNARY_SPELLINGS
    return f"(abs({match.group(1)}))" if called else f"abs({match.group(1)})"


def replace_absolute_bars(text: str) -> str:
    """Rewrite |a| as abs(a), and as the argument after a function: ln|x| -> ln(abs(x)).

    The function must be a whole token (2ln|x| -> 2ln(abs(x))); after anything else the
    output is as before: x|y| -> xabs(y), kiln|x| -> kilnabs(x). math.js cannot read bars.
    """
    if "|" not in text:
        return text
    return _ABSOLUTE_BARS.sub(_absolute_value, text)


def rename_for_mathjs(text: str) -> str:
    """Rewrite text for math.js: calls of functions it knows under another name (trunc(x) ->
    fix(x), sgn(x) -> sign(x)), |x| as abs(x) (math.js cannot read bars) and % as its mod
    operator. ln and log need no rewriting (static/mathjs_notation.js).

    Every place that hands expression text to math.js calls this. Names are matched as whole
    tokens followed by "(", like the aliases, so xtrunc(x) stays. % always means the remainder,
    as in Python: math.js would read 7 % -3 as (7%) - 3, a percentage, so it becomes 7 mod -3.
    """
    text = replace_absolute_bars(text)  # before %, so |x|%|y| stays an operator
    if "%" in text:
        text = _PERCENT.sub(" mod ", text)
    if not any(hint in text for hint in _RENAME_HINTS):
        return text
    return TOKEN_PATTERN.sub(_rename_call, text)


# ----- log read as the natural logarithm -----
# What may stand between log and its argument: spaces and a power (log^2(x), log**(-1)(x), log²(x))
_LOG_POWER = re.compile(r"\s*(?:(?:\^|\*\*)\s*(?:\d+|-\d+|\(\s*-?\d+\s*\))|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿⁱˣ]+)?\s*")
_OPENING, _CLOSING = "([", ")]"


def argument_count(text: str, start: int) -> int:
    """How many arguments the call whose "(" is text[start] has; 0 when it is never closed."""
    depth, count = 0, 1
    for char in text[start:]:
        if char in _OPENING:
            depth += 1
        elif char in _CLOSING:
            depth -= 1
            if depth == 0:
                return count
        elif char == "," and depth == 1:
            count += 1
    return 0


def with_natural_log(text: str) -> str:
    """Rewrite the logarithm without a base as the natural one: log(x) -> ln(x).

    log(x, b), log10 and log2 stay. log is matched as a whole token, in every spelling the
    parser reads: 2log(x), log (x), log|x|, log^2(x), log²(x), log²x, logθ, logarithm(x).
    """
    if "log" not in text:
        return text
    pieces: List[str] = []
    copied = 0
    for match in TOKEN_PATTERN.finditer(text):
        if match.group(0) not in ("log", "logarithm"):
            continue
        power = _LOG_POWER.match(text, match.end())
        argument = power.end() if power is not None else match.end()
        following = text[argument : argument + 1]
        if following == "(":
            without_base = argument_count(text, argument) == 1
        else:  # a bar, a Greek letter or √, or any operand after a raised exponent
            raised = any(ord(char) > 127 for char in text[match.end() : argument])
            without_base = following != "" and (following == "|" or ord(following) > 127 or raised)
        if without_base:
            pieces.extend((text[copied : match.start()], "ln"))
            copied = match.end()
    return "".join(pieces) + text[copied:]


def uses_base_ten_log(text: str) -> bool:
    """True when text holds a logarithm without a base, which is read to base 10."""
    return with_natural_log(text) != text


def calls_python_only(text: str) -> bool:
    """True when text calls a function that Python must compute.

    The name must be a whole token followed by "(" (spaces allowed): is_prime(7) and
    randint (1, 2) do; cross_product(a, b) and a variable named product do not.
    """
    if not any(name in text for name in _PYTHON_ONLY_HINTS):
        return False
    for match in TOKEN_PATTERN.finditer(text):
        if match.group(0) in PYTHON_ONLY_NAMES and text[match.end() :].lstrip()[:1] == "(":
            return True
    return False
