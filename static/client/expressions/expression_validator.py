"""
MatHud Mathematical Expression Validation and Evaluation System

Secure mathematical expression parser and evaluator that validates and processes user input
for function plotting and mathematical computation. Provides safe expression evaluation
with comprehensive mathematical function support and syntax validation.

Key Features:
    - AST-based expression validation for security
    - Safe mathematical function evaluation
    - Expression syntax correction and normalization
    - Mathematical notation conversion (degrees, symbols, operators)
    - Comprehensive mathematical function library support
    - Python and Math.js compatibility modes

Security Features:
    - Restricted execution environment using AST parsing
    - Whitelist-based function and operator validation
    - Prevention of dangerous operations (imports, assignments, etc.)
    - Input sanitization and validation
    - Safe evaluation with controlled variable scope

Mathematical Support:
    - Standard arithmetic operations (+, -, *, /, ^, **)
    - Trigonometric functions (sin, cos, tan, sec, csc, cot and their inverses asin ... acot)
    - Hyperbolic functions (sinh, cosh, tanh, asinh, acosh, atanh)
    - Logarithmic functions (log, log10, log2, ln)
    - Advanced functions (sqrt, exp, abs, factorial)
    - Statistical functions (mean, median, mode, variance, stdev)
    - Mathematical constants (pi, e)
    - Calculus operations (derivative, integral, limit)
    - Algebraic operations (simplify, expand, factor, solve)

Expression Processing:
    - Automatic syntax correction and normalization
    - Mathematical notation conversion (sqrt, degrees, pi, factorial)
    - Unicode math notation (× ÷ − ≤ ≥ ≠, x², sin⁻¹(x), π ℯ ∞, Greek letters, Unicode spaces)
    - Implicit multiplication insertion (2x -> 2*x)
    - Power operator conversion (^ <-> **)
    - Function name standardization

Dependencies:
    - ast: Abstract syntax tree parsing for security
    - math: Standard mathematical functions
    - re: Regular expression pattern matching
    - expression_functions: The function rows the whitelist, aliases and namespaces derive from
    - expressions.mathjs_evaluation: Fallback evaluation (imported on use)
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Callable, Dict, NoReturn, Optional, Set, Tuple, Type, cast

import expressions.expression_functions as ef
from expressions.syntax_hints import not_a_function_hint, syntax_hint


# The ExpressionValidator class is used to validate and evaluate mathematical expressions
class ExpressionValidator(ast.NodeVisitor):
    """
    Secure mathematical expression validator and evaluator using AST parsing.

    Validates mathematical expressions against a whitelist of allowed operations
    and functions, then provides safe evaluation capabilities. Uses abstract
    syntax tree (AST) parsing to ensure security by preventing dangerous
    operations like imports, assignments, and arbitrary code execution.

    Security Model:
        - AST-based validation prevents code injection
        - Whitelist approach for allowed functions and operations
        - Controlled variable scope during evaluation
        - Prevention of dangerous Python operations

    Mathematical Capabilities:
        - Full arithmetic operation support
        - Comprehensive mathematical function library
        - Advanced mathematical operations (calculus, algebra)
        - Statistical analysis functions
        - Mathematical constant access

    Attributes:
        ALLOWED_NODES (set): Whitelist of permitted AST node types
        ALLOWED_FUNCTIONS (set): Whitelist of permitted mathematical functions
    """

    # Both derive from the rows in expression_functions (kept mutable sets, as before)
    ALLOWED_NODES: Set[Type[ast.AST]] = set(ef.ALLOWED_NODES)
    ALLOWED_FUNCTIONS: Set[str] = set(ef.ALLOWED_FUNCTIONS)
    # Identifiers or number literals (with optional exponent), matched whole for implicit multiplication
    _IMPLICIT_MULTIPLICATION_TOKEN = ef.TOKEN_PATTERN

    # ----- Unicode math notation (typed by users or copied into tool arguments by models) -----
    _NON_ASCII = re.compile(r"[^\x00-\x7f]")
    # Replaced one-for-one before any other processing.
    _UNICODE_REPLACEMENTS: Dict[str, str] = {
        # Multiplication signs
        "×": "*",  # U+00D7 multiplication sign
        "⋅": "*",  # U+22C5 dot operator
        "·": "*",  # U+00B7 middle dot
        "∙": "*",  # U+2219 bullet operator
        "•": "*",  # U+2022 bullet
        "∗": "*",  # U+2217 asterisk operator
        # Division signs
        "÷": "/",  # U+00F7 division sign
        "∕": "/",  # U+2215 division slash
        # Minus signs
        "−": "-",  # U+2212 minus sign
        "–": "-",  # U+2013 en dash
        # Comparisons ("≠" becomes "!=" only after factorials are handled, see fix_math_expression)
        "≤": "<=",  # U+2264
        "≥": ">=",  # U+2265
        # Degree sign look-alikes
        "˚": "°",  # U+02DA ring above
        "º": "°",  # U+00BA masculine ordinal indicator
        # Greek look-alikes and variant forms. Python folds these into the plain letter
        # (identifiers are NFKC-normalised) but math.js and SymPy's parser would not.
        "µ": "μ",  # U+00B5 micro sign
        "ϕ": "φ",  # U+03D5 phi symbol
        "ϵ": "ε",  # U+03F5 lunate epsilon
        "ϑ": "θ",  # U+03D1 theta symbol
        "ϱ": "ρ",  # U+03F1 rho symbol
        "ϰ": "κ",  # U+03F0 kappa symbol
        # Spaces become plain spaces
        "\u00a0": " ",  # no-break space
        "\u1680": " ",  # ogham space mark
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",  # thin space
        "\u200a": " ",  # hair space
        "\u202f": " ",  # narrow no-break space
        "\u205f": " ",  # medium mathematical space
        "\u3000": " ",  # ideographic space
        # Invisible characters are dropped
        "\u00ad": "",  # soft hyphen
        "\u200b": "",  # zero-width space
        "\u200c": "",  # zero-width non-joiner
        "\u200d": "",  # zero-width joiner
        "\u2060": "",  # word joiner
        "\ufeff": "",  # byte order mark / zero-width no-break space
    }
    # Superscript characters and the ASCII they stand for in an exponent
    _SUPERSCRIPT_CHARACTERS: Dict[str, str] = {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁺": "+",  # U+207A
        "⁻": "-",  # U+207B
        "⁽": "(",  # U+207D
        "⁾": ")",  # U+207E
        "ⁿ": "n",  # U+207F
        "ⁱ": "i",  # U+2071
        "ˣ": "x",  # U+02E3
    }
    # A superscript exponent: a run of superscript characters (x², x⁻¹, xⁿ, e⁻ˣ, x⁽ⁿ⁺¹⁾)
    _SUPERSCRIPT_RUN = "[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿⁱˣ]+"
    _SUPERSCRIPT_POWER = re.compile(_SUPERSCRIPT_RUN)
    # Functions whose superscript applies to the result: sin²(x) = sin(x)^2
    _SUPERSCRIPT_FUNCTIONS: Set[str] = set(ef.SUPERSCRIPT_NAMES)
    # ...except a ⁻¹ on these, which names the inverse function: sin⁻¹(x) = asin(x)
    _INVERSE_FUNCTIONS: Dict[str, str] = dict(ef.INVERSE_NAMES)
    # Those names as a regex alternation, longest first so sinh is not read as sin
    _FUNCTION_NAMES = "(?:" + "|".join(sorted(_SUPERSCRIPT_FUNCTIONS, key=lambda name: (-len(name), name))) + ")"
    # Their spellings, aliases included, longest first so sine is not read as sin and
    # hyperbolic sine not as sine
    _FUNCTION_SPELLINGS = "(?:" + "|".join(sorted(ef.SUPERSCRIPT_SPELLINGS, key=lambda name: (-len(name), name))) + ")"
    # A known function spelling, an optional superscript and spaces: sin²(x), sine⁻¹ (x), sin²x, sinθ
    _FUNCTION_NOTATION = re.compile(f"(?<![A-Za-z_])({_FUNCTION_SPELLINGS})({_SUPERSCRIPT_RUN})?([ \\t]*)")
    # The operand of a function written without parentheses (group 1): an optional number and
    # factors (x, θ1, Δx, π, ωt) that stop before another function name (sin²x cos²x), then an
    # optional superscript (sin x² is sin(x²)) and degree sign (sin 30°)
    _NOT_A_FUNCTION = f"(?!{_FUNCTION_NAMES})"
    _OPERAND_FACTOR = (
        f"[Δδ](?:{_NOT_A_FUNCTION}[A-Za-z0-9_])*|[Α-Ωα-ω][0-9_]*|ℯ"
        f"|{_NOT_A_FUNCTION}[A-Za-z_](?:{_NOT_A_FUNCTION}[A-Za-z0-9_])*"
    )
    _FUNCTION_OPERAND = re.compile(
        f"((?:\\d+\\.?\\d*|\\.\\d+)?(?:{_OPERAND_FACTOR})*)((?:{_SUPERSCRIPT_RUN})?(?:[ \\t]*°)?)"
    )
    # After a function name: ^ or **, an integer exponent (2, -1, (-1)) and "(": sin^2(x), sin^(-1)(x)
    _CARET_POWER = re.compile(r"[ \t]*(?:\^|\*\*)[ \t]*(?:(-?\d+)|\([ \t]*(-?\d+)[ \t]*\))[ \t]*\(")
    _PI_SIGN = "π"  # U+03C0, rewritten to the constant name "pi"
    _SCRIPT_E = "ℯ"  # U+212F, rewritten to the constant name "e"
    _IMAGINARY_IOTA = "ί"  # U+03AF, GeoGebra's imaginary unit, rewritten to i (Python: 2j, or 1j alone)
    _INFINITY_SIGN = "∞"  # U+221E, rewritten to inf (Python) or Infinity (math.js and SymPy)
    _CONSTANT_SIGNS = _PI_SIGN + _SCRIPT_E + _INFINITY_SIGN + _IMAGINARY_IOTA
    _NOT_EQUAL_SIGN = "≠"  # U+2260
    # Δ and δ followed by ASCII letters or digits form one name (Δx, δt), not a product
    _DIFFERENCE_LETTERS = "Δδ"

    def _is_allowed_node_type(self, node: ast.AST) -> bool:
        """
        Check if the AST node type is in the allowed nodes whitelist.

        Args:
            node: AST node to validate

        Returns:
            bool: True if node type is allowed, False otherwise
        """
        return any(isinstance(node, node_type) for node_type in self.ALLOWED_NODES)

    def visit(self, node: ast.AST) -> Any:
        """
        Visit an AST node and validate it against security constraints.

        Args:
            node: AST node to visit

        Raises:
            ValueError: If node type is not in the allowed whitelist

        Returns:
            Result of visiting the node
        """
        if not self._is_allowed_node_type(node):
            raise ValueError(f"Disallowed node type: {type(node).__name__}")
        return super().visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        """
        Visit name nodes and ensure they're only used for loading (reading) values.

        Args:
            node: AST Name node representing a variable or function name

        Raises:
            ValueError: If name is used for assignment or deletion
        """
        # Only allow Load context (reading), not Store or Del
        if not isinstance(node.ctx, ast.Load):
            raise ValueError(f"Name '{node.id}' cannot be used for assignment or deletion")

    def visit_List(self, node: ast.List) -> None:
        """
        Visit list literal nodes and validate their elements.

        Args:
            node: AST List node representing a list literal
        """
        # Visit all elements in the list
        for elt in node.elts:
            self.visit(elt)

    def visit_Call(self, node: ast.Call) -> None:
        """
        Visit function call nodes and validate against allowed functions.

        Args:
            node: AST Call node representing a function call

        Raises:
            ValueError: If function is not in the allowed functions whitelist
        """
        if isinstance(node.func, ast.Name) and node.func.id in self.ALLOWED_FUNCTIONS:
            self._reject_normalization_argument(node.func.id, node)
            # Visit the children of the ast.Call node manually
            for arg in node.args:
                self.visit(arg)
            for keyword in node.keywords:
                self.visit(keyword)
        else:
            name = node.func.id if isinstance(node.func, ast.Name) else ""
            raise ValueError(f"Disallowed function: {not_a_function_hint(name)}")

    # math.js reads a string second argument of std and variance as the normalization, and its
    # names mislead: "biased" divides by n + 1, "uncorrected" by n. The aliases std and var are
    # rewritten to these names before validation.
    _SAMPLE_SPREAD_FUNCTIONS = frozenset({"stdev", "variance"})

    @classmethod
    def _reject_normalization_argument(cls, name: str, node: ast.Call) -> None:
        if name not in cls._SAMPLE_SPREAD_FUNCTIONS:
            return
        if any(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in node.args):
            raise ValueError(
                f"{name} takes no normalization argument: stdev and variance give the sample figures "
                "(dividing by n - 1); use pstdev or pvariance for the population figures (dividing by n)"
            )

    def visit_Import(self, node: ast.Import) -> None:
        raise ValueError("Import statements are not allowed")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        raise ValueError("Import statements are not allowed")

    def visit_Lambda(self, node: ast.Lambda) -> None:
        raise ValueError("Lambda expressions are not allowed")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        raise ValueError("Attribute access is not allowed")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        raise ValueError("Subscripting is not allowed")

    def visit_Assign(self, node: ast.Assign) -> None:
        raise ValueError("Assignment is not allowed")

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        raise ValueError("Augmented assignment is not allowed")

    # Note: ast.Exec was removed in Python 3.8+, so we skip defining visit_Exec
    # Exec statements would still be caught by the general visit method checking allowed nodes

    def visit_Global(self, node: ast.Global) -> None:
        raise ValueError("Global statements are not allowed")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        raise ValueError("Nonlocal statements are not allowed")

    @staticmethod
    def validate_expression_tree(expression: str) -> None:
        """
        Validate a mathematical expression using AST parsing.

        Parses the expression into an abstract syntax tree and validates
        all nodes against security constraints to ensure safe evaluation.

        Args:
            expression (str): Mathematical expression to validate

        Raises:
            ValueError: If expression contains disallowed operations or syntax errors
        """
        ExpressionValidator.parse_validated_tree(expression)

    @staticmethod
    def parse_validated_tree(expression: str) -> ast.Expression:
        """
        Parse and validate a mathematical expression, returning its syntax tree.

        The same checks and messages as validate_expression_tree; the tree can be compiled
        without parsing the text again.

        Args:
            expression (str): Mathematical expression to validate (Python form)

        Returns:
            ast.Expression: The validated tree (mode "eval")

        Raises:
            ValueError: If expression contains disallowed operations or syntax errors
        """
        ExpressionValidator._reject_folded_letters(expression)
        try:
            # Parse the expression into an abstract syntax tree
            tree = ast.parse(expression, mode="eval")
            validator = ExpressionValidator()
            validator.visit(tree)

        except SyntaxError as e:
            ExpressionValidator._handle_syntax_error(expression, e)
        except Exception as e:
            ExpressionValidator._handle_validation_error(expression, e)
        return tree

    @staticmethod
    def _reject_folded_letters(expression: str) -> None:
        """Reject letterlike symbols (U+2100-U+214F) such as ℝ, ℕ, ℤ, ℚ and ℂ.

        Python accepts them in names but folds them into Latin letters (ℝ becomes R), so the
        expression would otherwise fail later with a NameError about a name nobody wrote.
        """
        if not ExpressionValidator._NON_ASCII.search(expression):
            return
        for char in expression:
            if "\u2100" <= char <= "\u214f":  # the letterlike symbols block
                raise ValueError(f"Unsupported symbol '{char}' in expression '{expression}'")

    @staticmethod
    def _handle_syntax_error(expression: str, error: SyntaxError) -> NoReturn:
        """Handle syntax errors during expression validation"""
        print(f"Syntax error in expression: {expression}")
        hint = syntax_hint(expression)
        detail = f"{error.msg.rstrip('.?')}. {hint}" if hint else error.msg
        raise ValueError(f"Syntax error in expression '{expression}': {detail}") from error

    @staticmethod
    def _handle_validation_error(expression: str, error: Exception) -> NoReturn:
        """Handle general validation errors during expression validation"""
        print(f"Invalid expression: {expression}")
        raise ValueError(f"Error validating expression '{expression}': {str(error)}") from error

    @staticmethod
    def evaluate_expression(expression: str, x: float = 0, variables: Optional[Dict[str, Any]] = None) -> float:
        """
        Safely evaluate a mathematical expression with controlled variable scope.

        Args:
            expression (str): Mathematical expression to evaluate
            x (float, optional): Value for variable x. Defaults to 0.
            variables (dict, optional): Values of other variables (numbers only; names
                starting with "_" are ignored).

        Returns:
            float: Result of expression evaluation
        """
        variables_and_functions = ExpressionValidator._get_variables_and_functions(x)
        for name, value in (variables or {}).items():
            if isinstance(name, str) and not name.startswith("_") and isinstance(value, (int, float)):
                variables_and_functions[name] = value
        # Parse the expression into an abstract syntax tree
        tree = ast.parse(expression, mode="eval")
        # Evaluate the expression using the abstract syntax tree and the variables dictionary
        result = eval(compile(tree, "<string>", mode="eval"), variables_and_functions)
        return cast(float, result)

    @staticmethod
    def _get_variables_and_functions(x: float) -> Dict[str, Any]:
        """Create a dictionary with variables and functions for expression evaluation"""
        variables_and_functions = ExpressionValidator._build_functions()
        variables_and_functions["x"] = x
        return variables_and_functions

    @staticmethod
    def _build_functions() -> Dict[str, Any]:
        """A new dictionary of the functions and constants available to expressions"""
        return dict(compiled_expression.base_namespace(compiled_expression.FUNCTIONS_ALL))

    @staticmethod
    def fix_math_expression(expression: str, python_compatible: bool = False) -> str:
        """
        Automatically correct and normalize mathematical expression syntax.

        Converts mathematical notation to proper syntax, handles special symbols,
        inserts implicit multiplication operators, and normalizes function names.

        Args:
            expression (str): Mathematical expression to fix
            python_compatible (bool): Whether to use Python-compatible syntax

        Returns:
            str: Corrected and normalized expression
        """
        expression = ExpressionValidator._normalize_unicode_notation(expression, python_compatible)
        expression = ExpressionValidator._convert_degrees(expression)
        expression = ExpressionValidator._handle_special_symbols(expression, python_compatible)
        expression = ExpressionValidator._replace_function_names(expression)
        expression = ExpressionValidator.convert_caret_function_powers(expression)
        expression = ExpressionValidator._handle_power_and_imaginary(expression, python_compatible)
        expression = ExpressionValidator._insert_multiplication_operators(expression, python_compatible)
        # Only now, so the "!" of "!=" is not read as a factorial
        return expression.replace(ExpressionValidator._NOT_EQUAL_SIGN, "!=")

    @staticmethod
    def normalize_unicode_math(expression: str, python_compatible: bool = False) -> str:
        """
        Rewrite Unicode math notation as the ASCII syntax the math engines parse.

        Covers the operator signs (× ÷ − ≤ ≥ ≠), superscript powers (x², x⁻¹, xⁿ, sin²(x),
        sin⁻¹x), the constants π, ℯ, ∞ and ί, √, degrees (30° -> (30*pi/180)), Greek letter
        variants and Unicode spaces. Greek letters stay as they are: Python, math.js and
        SymPy all accept them as variable names. ASCII input is returned unchanged.

        fix_math_expression already does this; call it directly only for expressions that
        go to SymPy or math.js without passing through fix_math_expression.

        Args:
            expression (str): Expression that may contain Unicode math notation
            python_compatible (bool): Whether ∞ should become Python's inf (else Infinity)

        Returns:
            str: The expression in ASCII math syntax (Greek letters excepted)
        """
        expression = ExpressionValidator._normalize_unicode_notation(expression, python_compatible)
        expression = ExpressionValidator._convert_square_roots(expression)
        if "°" in expression:
            # Same numbers as _convert_degrees, kept exact for the symbolic engine: 30° -> (30*pi/180)
            expression = re.sub(r"(\d+(?:\.\d+)?)\s*°", r"(\1*pi/180)", expression)
        return expression.replace(ExpressionValidator._NOT_EQUAL_SIGN, "!=")

    @staticmethod
    def normalize_unicode_name(name: str) -> str:
        """
        Rewrite a variable name with the one-for-one character table only (ϕ -> φ, µ -> μ).

        Unlike normalize_unicode_math this never splits the name into factors or spells out
        constants, so it suits variable names passed next to an expression: the names in an
        evaluation scope or the variable of a derivative, integral, limit or solve.

        Args:
            name (str): Variable name that may contain Greek variant forms or Unicode spaces

        Returns:
            str: The name with the same characters the normalised expression uses
        """
        if not isinstance(name, str) or not ExpressionValidator._NON_ASCII.search(name):
            return name
        replacements = ExpressionValidator._UNICODE_REPLACEMENTS
        return "".join(replacements.get(char, char) for char in name)

    @staticmethod
    def _normalize_unicode_notation(expression: str, python_compatible: bool) -> str:
        """Rewrite Unicode math notation except "≠" (see normalize_unicode_math)."""
        if not ExpressionValidator._NON_ASCII.search(expression):
            return expression
        for symbol, replacement in ExpressionValidator._UNICODE_REPLACEMENTS.items():
            expression = expression.replace(symbol, replacement)
        expression = ExpressionValidator._convert_function_notation(expression)
        expression = ExpressionValidator._SUPERSCRIPT_POWER.sub(ExpressionValidator._superscript_power, expression)
        return ExpressionValidator._replace_unicode_symbols(expression, python_compatible)

    @staticmethod
    def _superscript_power(match: re.Match[str]) -> str:
        """Return "^exponent" for a superscript run, with a "*" when an operand follows: x²y -> x^2*y.

        A run of signs or parentheses alone (x⁻) has no exponent and is left as it is.
        """
        exponent = ExpressionValidator._superscript_exponent(match.group(0))
        if not any(char.isalnum() for char in exponent):
            return match.group(0)
        power = "^" + exponent
        following = match.string[match.end() : match.end() + 1]
        return power + "*" if ExpressionValidator._starts_operand(following) else power

    @staticmethod
    def _starts_operand(char: str) -> bool:
        """True when char can start a factor: an ASCII letter or digit, "(", "√", π, ℯ, ∞, ί or a Greek letter."""
        if char == "":
            return False
        is_ascii_alnum = "0" <= char <= "9" or "a" <= char <= "z" or "A" <= char <= "Z"
        return is_ascii_alnum or char in "(√" or ExpressionValidator._is_unicode_symbol(char)

    @staticmethod
    def _is_unicode_symbol(char: str) -> bool:
        """True for the single-letter tokens π, ℯ, ∞, ί and the Greek letters."""
        return char != "" and (
            char in ExpressionValidator._CONSTANT_SIGNS or ExpressionValidator._is_greek_letter(char)
        )

    @staticmethod
    def _superscript_exponent(superscript: str) -> str:
        """Return the ASCII exponent of a superscript run.

        Digits with an optional sign keep the short forms "²³" -> "23", "⁺²" -> "2" and
        "⁻¹" -> "(-1)"; any other run is parenthesised whole: "ⁿ⁺¹" -> "(n+1)", "⁻ˣ" -> "(-x)".
        Superscript letters are single-letter factors: "²ⁿ" -> "(2*n)", "ⁱˣ" -> "(i*x)".
        """
        characters = ExpressionValidator._SUPERSCRIPT_CHARACTERS
        exponent = ""
        for char in superscript:
            ascii_char = characters.get(char, "")
            previous = exponent[-1:]
            if previous.isalnum() and ascii_char.isalnum() and (previous.isalpha() or ascii_char.isalpha()):
                exponent += "*"
            exponent += ascii_char
        sign, digits = (exponent[0], exponent[1:]) if exponent[:1] in ("+", "-") else ("", exponent)
        if digits.isdigit():
            return f"(-{digits})" if sign == "-" else digits
        return f"({exponent})"

    @staticmethod
    def _convert_function_notation(expression: str, products: bool = True) -> str:
        """Rewrite known functions written with a superscript or without parentheses.

        A superscript moves after the call and ⁻¹ names the inverse: sin²(x) -> sin(x)^2,
        sin⁻¹ (x) -> asin(x). Aliases are spellings of the name: sine²(x) -> sin(x)^2. A single operand without parentheses is wrapped when the
        function has a superscript or the operand is Unicode: sin²x -> sin(x)^2,
        sin⁻¹x -> asin(x), sinθ -> sin(θ), sinπ -> sin(π), sin 30° -> sin(30°). ASCII such as
        sinx or sin (x) is left for the later steps, as before.
        """
        search_start = 0
        while True:
            match = ExpressionValidator._FUNCTION_NOTATION.search(expression, search_start)
            if match is None:
                return expression
            name, superscript = ef.SUPERSCRIPT_SPELLINGS[match.group(1)], match.group(2) or ""
            exponent = ExpressionValidator._superscript_exponent(superscript) if superscript else ""
            if superscript and not any(char.isalnum() for char in exponent):
                exponent = ""  # signs alone (sin⁻x) are not an exponent
            call = ExpressionValidator._function_call_after(expression, match.end(), exponent != "")
            if call is None:
                search_start = match.end()  # not a call: any superscript stays a plain power
                continue
            arguments, end = call
            if exponent == "(-1)" and name in ExpressionValidator._INVERSE_FUNCTIONS:
                replacement = ExpressionValidator._INVERSE_FUNCTIONS[name] + arguments
            elif exponent:
                replacement = f"{name}{arguments}^{exponent}"
            else:
                replacement = name + arguments
            if products and ExpressionValidator._starts_operand(expression[end : end + 1]):
                replacement += "*"  # sin²x cosθ -> sin(x)^2*cos(θ)
            expression = expression[: match.start()] + replacement + expression[end:]
            search_start = match.start() + 1  # nested calls such as sin²(cos²(x)) are handled next

    @staticmethod
    def _function_call_after(expression: str, start: int, has_exponent: bool) -> Optional[Tuple[str, int]]:
        """Return the parenthesised argument list at start and the index after it, or None.

        With an exponent, "(...)" is the argument list; otherwise, and for a bare operand, the
        operand is wrapped only when it is Unicode (see _convert_function_notation).
        """
        if expression[start : start + 1] == "(":
            if not has_exponent:
                return None
            close_index = ExpressionValidator._find_closing_parenthesis(expression, start)
            return None if close_index < 0 else (expression[start : close_index + 1], close_index + 1)
        operand = ExpressionValidator._FUNCTION_OPERAND.match(expression, start)
        if operand is None or not operand.group(1):
            return None
        text = operand.group(0)
        if not has_exponent and not ExpressionValidator._NON_ASCII.search(text):
            return None
        return f"({text})", operand.end()

    @staticmethod
    def _find_closing_parenthesis(expression: str, open_index: int) -> int:
        """Return the index of the ")" matching the "(" at open_index, or -1 when unbalanced."""
        depth = 0
        for index in range(open_index, len(expression)):
            if expression[index] == "(":
                depth += 1
            elif expression[index] == ")":
                depth -= 1
                if depth == 0:
                    return index
        return -1

    @staticmethod
    def _is_greek_letter(char: str) -> bool:
        """True for the Greek letters Α-Ω and α-ω, which are kept as variable names."""
        return "Α" <= char <= "Ω" or "α" <= char <= "ω"

    @staticmethod
    def _continues_greek_name(letter: str, following: str) -> bool:
        """True when following extends the name the Greek letter starts: θ1, θ_0, Δx, δt."""
        if "0" <= following <= "9" or following == "_":
            return True
        is_ascii_letter = "a" <= following <= "z" or "A" <= following <= "Z"
        return is_ascii_letter and letter in ExpressionValidator._DIFFERENCE_LETTERS

    @staticmethod
    def _replace_unicode_symbols(expression: str, python_compatible: bool) -> str:
        """Spell out π, ℯ, ∞ and ί and give them and Greek letters explicit multiplication.

        Each of these characters is a single-letter token, so "2πr" is 2*pi*r and "αβ" is α*β.
        A Greek letter may still start a name with digits or underscores (θ1, θ_0), and Δ or δ
        followed by ASCII letters or digits is one name, the usual notation for a change or a
        small quantity (Δx, δt, Δx1), whereas other letters are factors ("ωt" is ω*t).
        A "√" after an operand is a factor too: "x√y" is x*√y.
        """
        constants = {
            ExpressionValidator._PI_SIGN: "pi",
            ExpressionValidator._SCRIPT_E: "e",
            ExpressionValidator._INFINITY_SIGN: "inf" if python_compatible else "Infinity",
            ExpressionValidator._IMAGINARY_IOTA: "j" if python_compatible else "i",
        }
        parts = []
        previous = ""  # last character emitted
        for index, char in enumerate(expression):
            ends_operand = previous == ")" or (previous not in "(√" and ExpressionValidator._starts_operand(previous))
            if not ExpressionValidator._is_unicode_symbol(char):
                if char == "√" and ends_operand:
                    parts.append("*")  # x√y -> x*√y, which would otherwise become the name xsqrt
                parts.append(char)
                previous = char
                continue
            follows_number = "0" <= previous <= "9" or previous == "."
            imaginary_literal = char == ExpressionValidator._IMAGINARY_IOTA and follows_number  # 2ί -> 2i
            if ends_operand and not imaginary_literal:
                parts.append("*")
            token = constants.get(char, char)
            if char == ExpressionValidator._IMAGINARY_IOTA and python_compatible and not follows_number:
                token = "1j"  # a bare j is a name in Python; the unit alone is the literal 1j
            parts.append(token)
            following = expression[index + 1 : index + 2]
            continues_name = char not in constants and ExpressionValidator._continues_greek_name(char, following)
            if ExpressionValidator._starts_operand(following) and not continues_name:
                parts.append("*")
                previous = "*"
            else:
                previous = token[-1]
        return "".join(parts)

    @staticmethod
    def _convert_degrees(expression: str) -> str:
        """Convert degree symbols and text to radians"""
        expression = expression.replace("°", " deg")
        expression = expression.replace("degrees", " deg")
        expression = expression.replace("degree", " deg")
        expression = re.sub(
            r"(\d+(?:\.\d+)?)\s*deg", lambda match: str(float(match.group(1)) * math.pi / 180), expression
        )
        return expression

    @staticmethod
    def _handle_special_symbols(expression: str, python_compatible: bool) -> str:
        """Handle square roots, absolute values, and factorials"""
        expression = ExpressionValidator._convert_square_roots(expression)

        # Replace | | with the Python equivalent if needed (math.js text keeps the bars until
        # rename_for_mathjs, so stored function text reads as typed)
        if python_compatible:
            expression = ef.replace_absolute_bars(expression)

        # Handle factorials with balanced operand extraction
        expression = ExpressionValidator._replace_factorials(expression)
        return expression

    @staticmethod
    def _convert_square_roots(expression: str) -> str:
        """Replace √(...) and √x with sqrt() calls"""
        expression = re.sub(r"√\((.*?)\)", r"sqrt(\1)", expression)
        expression = re.sub(r"√([0-9a-zA-Z_Α-Ωα-ω]+)", r"sqrt(\1)", expression)
        return expression

    @staticmethod
    def _replace_factorials(expression: str) -> str:
        """Replace factorial shorthand (n!) with factorial() calls using balanced parsing."""
        if "!" not in expression:
            return expression

        def is_token_char(char: str) -> bool:
            return char.isalnum() or char in ["_", "."]

        matching_pairs = {")": "(", "]": "[", "}": "{"}

        index = expression.find("!")
        while index != -1:
            left = index - 1
            while left >= 0 and expression[left].isspace():
                left -= 1

            if left < 0:
                break

            start = left

            if expression[left] in matching_pairs:
                closing = expression[left]
                opening = matching_pairs[closing]
                depth = 1
                cursor = left - 1
                while cursor >= 0 and depth > 0:
                    char = expression[cursor]
                    if char == closing:
                        depth += 1
                    elif char == opening:
                        depth -= 1
                        if depth == 0:
                            break
                    cursor -= 1
                if depth != 0:
                    break
                start = cursor
                func_cursor = start - 1
                while func_cursor >= 0 and expression[func_cursor].isspace():
                    func_cursor -= 1
                while func_cursor >= 0 and is_token_char(expression[func_cursor]):
                    func_cursor -= 1
                start = func_cursor + 1
            else:
                while start >= 0 and is_token_char(expression[start]):
                    start -= 1
                start += 1

            operand = expression[start:index].strip()
            if not operand:
                break

            replacement = f"factorial({operand})"
            expression = expression[:start] + replacement + expression[index + 1 :]
            index = expression.find("!", start + len(replacement))

        return expression

    @staticmethod
    def _replace_function_names(expression: str) -> str:
        """Rewrite function aliases as the canonical names (sine( -> sin(, ln -> log).

        Each alias is matched as a whole token, so names that contain one (kiln, x2ln,
        artifact) are left alone. π was already spelled out by the Unicode step.
        """
        return cast(str, ef.replace_aliases(expression))

    @staticmethod
    def convert_caret_function_powers(expression: str) -> str:
        """Read a power written on a function name as calculators do, the ASCII form of sin²(x).

        sin^2(x) -> sin(x)^2 and sin**2(x) -> sin(x)^2; an exponent of -1 names the inverse
        where there is one: sin^-1(x) and sin^(-1)(x) -> asin(x), but log^-1(x) ->
        log(x)^(-1). Only integer exponents directly followed by "(" count, and the name must
        be a whole token: 2sin^2(x) changes, x2sin^2(x), e^2(x) and sin^2 x do not.
        fix_math_expression does this; the CAS tools call it on their raw input.
        """
        if "^" not in expression and "**" not in expression:
            return expression
        position = 0
        while True:
            match = ef.TOKEN_PATTERN.search(expression, position)
            if match is None:
                return expression
            position = match.end()
            name = ef.SUPERSCRIPT_SPELLINGS.get(match.group(0))
            power = ExpressionValidator._CARET_POWER.match(expression, match.end()) if name else None
            if name is None or power is None:
                continue
            open_index = power.end() - 1
            close_index = ExpressionValidator._find_closing_parenthesis(expression, open_index)
            if close_index < 0:
                continue
            exponent = int(power.group(1) or power.group(2))
            arguments = expression[open_index : close_index + 1]
            inverse = ExpressionValidator._INVERSE_FUNCTIONS.get(name) if exponent == -1 else None
            if inverse is not None:
                head, tail = inverse, ""
            else:
                head, tail = name, "^" + (str(exponent) if exponent >= 0 else f"({exponent})")
            expression = expression[: match.start()] + head + arguments + tail + expression[close_index + 1 :]
            position = match.start() + len(head)  # the arguments may hold more: sin^2(cos^2(x))

    @staticmethod
    def _handle_power_and_imaginary(expression: str, python_compatible: bool) -> str:
        """Handle power operators and imaginary numbers based on compatibility mode"""
        # Replace the power symbol with '**' if specified
        if python_compatible:
            expression = expression.replace("^", "**")
        else:
            expression = expression.replace("**", "^")

        # Replace 'i' with 'j' only in contexts likely to represent the imaginary unit
        imaginary_unit = "j" if python_compatible else "i"
        opposite_unit = "i" if python_compatible else "j"

        # Assuming it's used in the form of numbers like '2i' or standalone 'i'
        expression = re.sub(rf"(?<=\d){opposite_unit}\b", f"{imaginary_unit}", expression)  # For numbers like '2i'
        expression = re.sub(rf"\b{opposite_unit}\b", f"{imaginary_unit}", expression)  # For standalone 'i'

        return expression

    @staticmethod
    def _insert_multiplication_operators(expression: str, python_compatible: bool) -> str:
        """Insert multiplication operators where implicit multiplication is used"""
        imaginary_unit = "j" if python_compatible else "i"

        # Step 1: Protect "log" followed by any number from being altered
        expression = re.sub(r"log(\d+)", r"log[\1]", expression)

        # Step 2: Insert '*' between a number and a variable, function name, or parenthesis,
        # excluding 'i' or 'j' immediately after a number. Identifiers (atan2, x1) and number
        # literals with exponents (1e-5, 2.5E+3) are matched whole so they are never split.
        def insert_operator(match: re.Match[str]) -> str:
            token = match.group(0)
            next_char = expression[match.end() : match.end() + 1]
            is_number = token[0].isdigit() or token[0] == "."
            if is_number and next_char != imaginary_unit and re.match(r"[a-zA-Z_\(]", next_char):
                return token + "*"
            return token

        expression = re.sub(ExpressionValidator._IMPLICIT_MULTIPLICATION_TOKEN, insert_operator, expression)

        # Step 3: Revert "log" followed by any number back to its original form
        expression = re.sub(r"log\[(\d+)\]", r"log\1", expression)

        return expression

    @staticmethod
    def _parse_with_mathjs(function_string: str) -> Callable[[float], Any]:
        """Parse a function string using mathjs (slower but more powerful)"""
        from expressions.mathjs_evaluation import evaluate

        return lambda x: evaluate(function_string, {"x": x})

    @staticmethod
    def _parse_with_python(function_string: str) -> Callable[[float], float]:
        """Parse a function string using Python's built-in evaluation (faster).

        The callable reads the canvas's parameters (compiled_expression.set_parameter_values).
        """
        return cast(
            Callable[[float], float], compiled_expression.compile_expression(function_string).bind(parameters=True)
        )

    @staticmethod
    def parse_function_string(function_string: str, use_mathjs: bool = False) -> Callable[[float], Any]:
        """
        Parse a function string into a callable function object.

        Args:
            function_string (str): Mathematical function expression
            use_mathjs (bool): Whether to use Math.js parsing (slower but more powerful)

        Returns:
            callable: Function that can be called with x value
        """
        if use_mathjs:
            return ExpressionValidator._parse_with_mathjs(function_string)
        else:
            return ExpressionValidator._parse_with_python(function_string)

    @staticmethod
    def _get_variables_and_functions_parametric(t: float) -> Dict[str, Any]:
        """Create a dictionary with variables and functions for parametric expression evaluation.

        Similar to _get_variables_and_functions but uses 't' as the parameter variable
        instead of 'x', for parametric curves like x(t), y(t). Only the curve-safe functions
        of expression_functions are available.
        """
        variables_and_functions = dict(compiled_expression.base_namespace(compiled_expression.FUNCTIONS_CURVE))
        variables_and_functions["t"] = t
        return variables_and_functions

    @staticmethod
    def _parse_parametric_with_python(expression_string: str) -> Callable[[float], float]:
        """Parse a parametric expression string using Python's built-in evaluation.

        Uses 't' as the parameter variable instead of 'x', and only the curve-safe functions.
        The callable reads the canvas's parameters (compiled_expression.set_parameter_values).
        """
        compiled = compiled_expression.compile_expression(
            expression_string, ("t",), compiled_expression.FUNCTIONS_CURVE
        )
        return cast(Callable[[float], float], compiled.bind(parameters=True))

    @staticmethod
    def parse_parametric_expression(expression_string: str) -> Callable[[float], float]:
        """
        Parse a parametric expression string into a callable function object.

        The expression should use 't' as the parameter variable.
        Examples: "cos(t)", "t*sin(t)", "3*t + 1"

        Args:
            expression_string (str): Mathematical expression using 't' as parameter

        Returns:
            callable: Function that can be called with t value and returns a float
        """
        return ExpressionValidator._parse_parametric_with_python(expression_string)


# Imported last: compiled_expression imports ExpressionValidator from this module. One
# module-level import, not one per parse (parses run on every undo deep copy).
from expressions import compiled_expression  # noqa: E402
