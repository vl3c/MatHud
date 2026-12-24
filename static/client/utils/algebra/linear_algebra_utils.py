"""
Linear Algebra Utility Helpers

Provides vector and matrix validation plus expression evaluation support
using the shared MathJS instance exposed through the browser window.

Responsibilities:
    - Normalize incoming vector and matrix definitions
    - Populate MathJS scope objects for safe expression evaluation
    - Convert MathJS results back into Python-native structures
    - Surface clear error messages for invalid definitions or operations
    - Provide rref(A) and rank(A), which math.js lacks, inside expressions
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from browser import window

from expressions.expression_validator import ExpressionValidator
from utils.algebra.matrix_rref import matrix_rank, rref


class LinearAlgebraObject(TypedDict):
    name: str
    value: Any


class LinearAlgebraResult(TypedDict):
    type: str
    value: Any


class LinearAlgebraUtils:
    """Helper utilities for evaluating linear algebra expressions via MathJS."""

    ALLOWED_FUNCTION_NAMES: Tuple[str, ...] = (
        "transpose",
        "inv",
        "det",
        "dot",
        "cross",
        "norm",
        "trace",
        "diag",
        "identity",
        "zeros",
        "ones",
        "reshape",
        "size",
    )

    # Helpers implemented here and bound into the expression scope (math.js has no rref/rank);
    # an object with the same name wins
    CUSTOM_FUNCTION_NAMES: Tuple[str, ...] = ("rref", "rank")

    ALLOWED_CONSTANT_NAMES: Tuple[str, ...] = ("pi", "e")

    ADDITIONAL_IDENTIFIER_ALLOWLIST: Tuple[str, ...] = (
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sqrt",
        "exp",
        "ln",
        "log",
        "abs",
        "pow",
    )

    # Identifiers: ASCII or Greek letters, then letters, digits and underscores
    _IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_Α-Ωα-ω][A-Za-z0-9_Α-Ωα-ω]*")

    # "×" between two operands that are names or numbers, not glued to other tokens
    _CROSS_OPERAND = r"[A-Za-z_Α-Ωα-ω][A-Za-z0-9_Α-Ωα-ω]*|\d+(?:\.\d*)?|\.\d+"
    _CROSS_PRODUCT_PATTERN = re.compile(
        rf"(?<![A-Za-z0-9_.Α-Ωα-ω])({_CROSS_OPERAND})\s*×\s*({_CROSS_OPERAND})(?![A-Za-z0-9_.Α-Ωα-ω])"
    )
    # Characters that may surround u×v when it is read as cross(u, v): the product must not
    # bind to a neighbouring *, /, ^ or another ×, whose precedence would change its meaning
    _CROSS_PRODUCT_BOUNDARIES: Tuple[str, ...] = ("", "(", ")", ",", "+", "-", "=")

    # math.js reads "20% + 3" as the remainder 20 mod +3, not as a percentage
    _PERCENT_THEN_SIGN = re.compile(r"%\s*[+\-−]")

    @staticmethod
    def evaluate_expression(objects: List[LinearAlgebraObject], expression: str) -> LinearAlgebraResult:
        """Evaluate a linear algebra expression with predefined objects.

        Unicode notation is rewritten first (A⁻¹ -> A^(-1), u·v -> u*v, π -> pi), and "×"
        between two named vectors is their cross product: u×v -> cross(u, v).
        """

        LinearAlgebraUtils._validate_expression(expression)
        expression = LinearAlgebraUtils._normalize_expression(expression)
        scope = LinearAlgebraUtils._build_scope(objects)
        LinearAlgebraUtils._validate_identifiers(expression, scope)

        try:
            result = window.math.evaluate(expression, scope)
        except Exception as exc:  # pragma: no cover - MathJS error message path
            return {"type": "error", "value": f"Error: {exc}"}

        return LinearAlgebraUtils._convert_result(result)

    @staticmethod
    def _validate_expression(expression: str) -> None:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Expression must be a non-empty string")
        if LinearAlgebraUtils._PERCENT_THEN_SIGN.search(expression):
            raise ValueError(
                "% before + or - can be a percentage or a remainder; "
                "write (20%) + 3 or, for 20% more than 100, (100 + 20%) + 3 for the percentage, "
                "and 20 % (-3) for the remainder"
            )

    @staticmethod
    def _normalize_expression(expression: str) -> str:
        """Rewrite "×" and other Unicode notation into the ASCII syntax math.js reads."""
        if "×" in expression:
            expression = LinearAlgebraUtils._CROSS_PRODUCT_PATTERN.sub(LinearAlgebraUtils._cross_product, expression)
            if "×" in expression:
                raise ValueError(
                    "'×' is read only between two names (u×v is cross(u, v)) or two numbers; "
                    "write cross(a, b) for other cross products or * for other products"
                )
        return str(ExpressionValidator.normalize_unicode_math(expression))

    @staticmethod
    def _cross_product(match: re.Match[str]) -> str:
        """Rewrite u×v as cross(u, v) and 2×3 as 2*3; leave other contexts unchanged."""
        left, right = match.group(1), match.group(2)
        if not (LinearAlgebraUtils._is_name(left) and LinearAlgebraUtils._is_name(right)):
            return f"{left}*{right}"  # a number on either side makes it a scalar product
        text = match.string
        before = text[: match.start()].rstrip()[-1:]
        after = text[match.end() :].lstrip()[:1]
        boundaries = LinearAlgebraUtils._CROSS_PRODUCT_BOUNDARIES
        if before in boundaries and after in boundaries:
            return f"cross({left}, {right})"
        return match.group(0)

    @staticmethod
    def _is_name(operand: str) -> bool:
        return operand[0].isalpha() or operand[0] == "_"

    @staticmethod
    def _build_scope(objects: List[LinearAlgebraObject]) -> Dict[str, Any]:
        if not isinstance(objects, list):
            raise ValueError("objects must be a list")

        scope: Dict[str, Any] = {}
        for entry in objects:
            name, value = LinearAlgebraUtils._extract_object(entry)
            if name in scope:
                raise ValueError(f"Duplicate object name detected: {name}")
            math_value = LinearAlgebraUtils._create_math_value(value)
            scope[name] = math_value

        LinearAlgebraUtils._attach_math_bindings(scope)
        return scope

    @staticmethod
    def _attach_math_bindings(scope: Dict[str, Any]) -> None:
        for func_name in LinearAlgebraUtils.ALLOWED_FUNCTION_NAMES:
            if hasattr(window.math, func_name):
                scope[func_name] = getattr(window.math, func_name)

        for constant_name in LinearAlgebraUtils.ALLOWED_CONSTANT_NAMES:
            if hasattr(window.math, constant_name):
                scope[constant_name] = getattr(window.math, constant_name)

        for custom_name in LinearAlgebraUtils.CUSTOM_FUNCTION_NAMES:
            scope.setdefault(custom_name, getattr(LinearAlgebraUtils, f"_{custom_name}_binding"))

    @staticmethod
    def _rref_binding(matrix: Any, tol: Any = None) -> Any:
        """rref(A) or rref(A, tol): reduced row echelon form as a math.js matrix."""
        reduced, _ = rref(LinearAlgebraUtils._to_rows(matrix), LinearAlgebraUtils._to_tolerance(tol))
        return window.math.matrix(reduced)

    @staticmethod
    def _rank_binding(matrix: Any, tol: Any = None) -> int:
        """rank(A) or rank(A, tol): number of pivots in the reduced row echelon form."""
        return int(matrix_rank(LinearAlgebraUtils._to_rows(matrix), LinearAlgebraUtils._to_tolerance(tol)))

    @staticmethod
    def _to_rows(matrix: Any) -> List[List[float]]:
        data = LinearAlgebraUtils._convert_js_value(matrix.toArray()) if hasattr(matrix, "toArray") else matrix
        if not isinstance(data, list) or not data or not all(isinstance(row, list) for row in data):
            raise ValueError("rref and rank need a matrix, not a vector or scalar")
        return data

    @staticmethod
    def _to_tolerance(tol: Any) -> Optional[float]:
        if tol is None:
            return None
        if hasattr(tol, "toNumber"):
            tol = tol.toNumber()
        if isinstance(tol, bool) or not isinstance(tol, (int, float)):
            raise ValueError("The tolerance of rref and rank must be a number")
        return float(tol)

    @staticmethod
    def _validate_identifiers(expression: str, scope: Dict[str, Any]) -> None:
        allowed_tokens = set(scope.keys()) | set(LinearAlgebraUtils.ADDITIONAL_IDENTIFIER_ALLOWLIST)
        tokens = set(LinearAlgebraUtils._IDENTIFIER_PATTERN.findall(expression))

        unknown_tokens = []
        for token in tokens:
            if token in allowed_tokens:
                continue
            if hasattr(window.math, token):
                continue
            unknown_tokens.append(token)

        unknown_tokens.sort()
        if unknown_tokens:
            raise ValueError("Unknown identifiers in expression: " + ", ".join(unknown_tokens))

    @staticmethod
    def _extract_object(entry: LinearAlgebraObject) -> Tuple[str, Any]:
        if not isinstance(entry, dict):
            raise ValueError("Each object definition must be a dictionary")
        if "name" not in entry or "value" not in entry:
            raise ValueError("Each object definition requires 'name' and 'value'")

        name = entry["name"]
        value = entry["value"]

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Object name must be a non-empty string")

        # Names match the normalised expression: an object named ϕ is looked up as φ
        return ExpressionValidator.normalize_unicode_name(name.strip()), value

    @staticmethod
    def _create_math_value(value: Any) -> Any:
        if isinstance(value, (int, float)):
            return float(value)

        if isinstance(value, list):
            normalized, is_matrix = LinearAlgebraUtils._normalize_array(value)
            if hasattr(window.math, "matrix"):
                if is_matrix or isinstance(normalized[0], list):
                    return window.math.matrix(normalized)

                return window.math.matrix(normalized)

            return normalized

        raise ValueError("Only numeric scalars, vectors, or matrices are supported")

    @staticmethod
    def _normalize_array(value: List[Any]) -> Tuple[List[Any], bool]:
        if not value:
            raise ValueError("Vectors and matrices cannot be empty")

        if all(isinstance(item, list) for item in value):
            return LinearAlgebraUtils._normalize_matrix(value), True

        if any(isinstance(item, list) for item in value):
            raise ValueError("Mixed dimensional arrays are not supported")

        return LinearAlgebraUtils._normalize_vector(value), False

    @staticmethod
    def _normalize_vector(items: List[Any]) -> List[float]:
        normalized: List[float] = []
        for item in items:
            if not isinstance(item, (int, float)):
                raise ValueError("Vector entries must be numeric")
            normalized.append(float(item))
        return normalized

    @staticmethod
    def _normalize_matrix(rows: List[List[Any]]) -> List[List[float]]:
        row_lengths = {len(row) for row in rows}
        if len(row_lengths) != 1:
            raise ValueError("All matrix rows must have the same length")

        normalized_rows: List[List[float]] = []
        for row in rows:
            normalized_row: List[float] = []
            for item in row:
                if not isinstance(item, (int, float)):
                    raise ValueError("Matrix entries must be numeric")
                normalized_row.append(float(item))
            normalized_rows.append(normalized_row)

        return normalized_rows

    @staticmethod
    def _convert_result(result: Any) -> LinearAlgebraResult:
        try:
            value_type = window.math.typeOf(result)
        except Exception:
            value_type = None

        if value_type == "Matrix":
            content = LinearAlgebraUtils._convert_js_value(result.toArray())
            return LinearAlgebraUtils._wrap_sequence(content)

        if value_type == "Complex":
            formatted = window.math.format(result)
            return {"type": "complex", "value": formatted}

        if value_type == "Object":
            # eigs -> {values, eigenvectors}, lup -> {L, U, p}, qr -> {Q, R}
            return {"type": "object", "value": LinearAlgebraUtils._convert_js_object(result)}

        if value_type in {"BigNumber", "Fraction"}:
            if hasattr(result, "toNumber"):
                return {"type": "scalar", "value": float(result.toNumber())}
            try:
                number_value = float(window.math.number(result))
                return {"type": "scalar", "value": number_value}
            except Exception:
                converted = LinearAlgebraUtils._convert_js_value(result)
                return {"type": "scalar", "value": converted}

        if value_type == "Array":
            content = LinearAlgebraUtils._convert_js_value(result)
            return LinearAlgebraUtils._wrap_sequence(content)

        if isinstance(result, (int, float)):
            return {"type": "scalar", "value": float(result)}

        if hasattr(result, "toArray"):
            content = LinearAlgebraUtils._convert_js_value(result.toArray())
            return LinearAlgebraUtils._wrap_sequence(content)

        if hasattr(result, "toNumber"):
            return {"type": "scalar", "value": float(result.toNumber())}

        if isinstance(result, str):
            return {"type": "string", "value": result}

        return {"type": "unknown", "value": result}

    @staticmethod
    def _convert_js_value(value: Any) -> Any:
        try:
            serialized = window.JSON.stringify(value)
        except Exception:
            return value

        try:
            return json.loads(serialized)
        except Exception:
            return value

    @staticmethod
    def _convert_js_object(result: Any) -> Any:
        """Turn a math.js object result into JSON-ready Python values.

        JSON.stringify tags math.js types ({"mathjs": "DenseMatrix", "data": ...}); matrices
        become nested lists and complex numbers formatted strings such as "1 + 2i".
        """
        try:
            parsed = json.loads(window.JSON.stringify(result))
        except Exception as exc:
            raise ValueError(f"Cannot convert the result to JSON: {exc}")
        return LinearAlgebraUtils._untag(parsed)

    @staticmethod
    def _untag(value: Any) -> Any:
        if isinstance(value, list):
            return [LinearAlgebraUtils._untag(item) for item in value]
        if not isinstance(value, dict):
            return value
        kind = value.get("mathjs")
        if kind in ("DenseMatrix", "SparseMatrix") and "data" in value:
            return LinearAlgebraUtils._untag(value["data"])
        if kind == "Complex":
            return LinearAlgebraUtils._format_complex(value.get("re", 0), value.get("im", 0))
        return {key: LinearAlgebraUtils._untag(item) for key, item in value.items()}

    @staticmethod
    def _format_complex(real: float, imag: float) -> str:
        sign = "-" if imag < 0 else "+"
        return f"{real:.12g} {sign} {abs(imag):.12g}i"

    @staticmethod
    def _wrap_sequence(sequence: Any) -> LinearAlgebraResult:
        if isinstance(sequence, list) and sequence and isinstance(sequence[0], list):
            return {"type": "matrix", "value": sequence}
        return {"type": "vector", "value": sequence}
