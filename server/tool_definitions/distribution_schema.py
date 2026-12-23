"""The distribution_type and distribution_params schemas the distribution tools share."""

from __future__ import annotations

from typing import Any, Dict, List

DISTRIBUTION_TYPES: List[str] = [
    "binomial",
    "chi_squared",
    "exponential",
    "f",
    "geometric",
    "normal",
    "poisson",
    "t",
    "uniform",
]


def distribution_type_schema(action: str) -> Dict[str, Any]:
    return {
        "type": "string",
        "enum": list(DISTRIBUTION_TYPES),
        "description": (
            f"Distribution to {action}. Continuous: normal, uniform, exponential, t (Student's t), "
            "chi_squared, f. Discrete: binomial, poisson, geometric."
        ),
    }


def distribution_params_schema() -> Dict[str, Any]:
    """One flat object shared by every distribution: each reads its own keys and ignores the rest."""

    def number(description: str) -> Dict[str, Any]:
        return {"type": ["number", "null"], "description": description}

    return {
        "type": ["object", "null"],
        "description": (
            "Parameters; set only the selected distribution's keys and null the rest. normal: mean, sigma. "
            "uniform: lower, upper. exponential: rate. t, chi_squared: df. f: df, df2. binomial: n, p. "
            "poisson: rate. geometric: p."
        ),
        "properties": {
            "mean": number("normal: mean (mu). Default 0."),
            "sigma": number("normal: standard deviation, > 0. Default 1."),
            "lower": number("uniform: lower end of its support (not the drawing range). Default 0."),
            "upper": number("uniform: upper end of its support. Default 1."),
            "rate": number("exponential: rate λ = 1/mean, > 0, default 1. poisson: mean λ, > 0, needed."),
            "df": number("t, chi_squared: degrees of freedom; f: numerator df. > 0, needed."),
            "df2": number("f: denominator degrees of freedom, > 0, needed."),
            "n": number("binomial: number of trials, a whole number >= 1, needed."),
            "p": number(
                "binomial: success probability; geometric: success probability per trial. "
                "Strictly between 0 and 1, needed."
            ),
        },
        "required": ["mean", "sigma", "lower", "upper", "rate", "df", "df2", "n", "p"],
        "additionalProperties": False,
    }
