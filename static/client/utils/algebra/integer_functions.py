"""Number theory and counting functions that expressions may call.

They check their arguments (a float such as 4.0 counts as an integer, 4.5 does not) and use
the algorithms of ``utils.algebra.number_theory``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union, cast

from utils.algebra import number_theory

Number = Union[int, float]


def _ensure_non_negative_integer(value: Number, name: str) -> int:
    """Validate that a value is a non-negative integer and return it as int."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a non-negative integer")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def gcd(*values: Number) -> int:
    """Greatest common divisor; raises TypeError for a non-integer argument such as 4.5."""
    return cast(int, number_theory.gcd(values))


def lcm(*values: Number) -> int:
    """Least common multiple; raises TypeError for a non-integer argument such as 4.5."""
    return cast(int, number_theory.lcm(values))


def is_prime(n: Number) -> bool:
    """Check if a number is prime.

    Uses trial division by small primes, then a deterministic Miller-Rabin test
    (exact for n < 3.3e24; above that a composite passes with probability below 4^-25).

    Args:
        n: Integer to check for primality

    Returns:
        bool: True if n is prime, False otherwise

    Raises:
        ValueError: If n is negative
        TypeError: If n is not an integer
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("is_prime requires an integer argument")
    n = int(n)
    if n < 0:
        raise ValueError("is_prime requires a non-negative integer")
    return cast(bool, number_theory.is_prime(n))


def prime_factors(n: Number) -> List[int]:
    """Return the prime factorization of n with multiplicity.

    Trial division finds small factors and Pollard's rho the rest.

    Args:
        n: Positive integer to factorize

    Returns:
        list[int]: List of prime factors (with repetition for multiplicity)

    Raises:
        ValueError: If n is less than 1, above 10^30, or has only prime factors
            too large to find quickly
        TypeError: If n is not an integer

    Examples:
        prime_factors(12) -> [2, 2, 3]
        prime_factors(1) -> []
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("prime_factors requires an integer argument")
    n = int(n)
    if n < 1:
        raise ValueError("prime_factors requires a positive integer")
    return cast(List[int], number_theory.prime_factors(n))


def mod_pow(base: Number, exp: Number, mod: Number) -> int:
    """Compute modular exponentiation: (base^exp) mod mod.

    Args:
        base: Base of the exponentiation
        exp: Exponent (must be non-negative)
        mod: Modulus (must be positive)

    Returns:
        int: Result of (base^exp) mod mod

    Raises:
        ValueError: If exp is negative or mod is not positive
        TypeError: If arguments are not integers
    """
    for name, val in [("base", base), ("exp", exp), ("mod", mod)]:
        if not isinstance(val, (int, float)) or (isinstance(val, float) and not val.is_integer()):
            raise TypeError(f"mod_pow requires integer arguments, got non-integer for {name}")
    base, exp, mod = int(base), int(exp), int(mod)
    if exp < 0:
        raise ValueError("mod_pow requires a non-negative exponent")
    if mod <= 0:
        raise ValueError("mod_pow requires a positive modulus")
    return pow(base, exp, mod)


def mod_inverse(a: Number, mod: Number) -> int:
    """Compute the modular multiplicative inverse of a modulo mod.

    Finds x such that (a * x) % mod == 1.

    Args:
        a: Integer to find the inverse of
        mod: Modulus (must be positive)

    Returns:
        int: Modular inverse of a modulo mod

    Raises:
        ValueError: If inverse does not exist (gcd(a, mod) != 1) or mod is not positive
        TypeError: If arguments are not integers
    """
    for name, val in [("a", a), ("mod", mod)]:
        if not isinstance(val, (int, float)) or (isinstance(val, float) and not val.is_integer()):
            raise TypeError(f"mod_inverse requires integer arguments, got non-integer for {name}")
    a, mod = int(a), int(mod)
    if mod <= 0:
        raise ValueError("mod_inverse requires a positive modulus")

    # Extended Euclidean Algorithm
    def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
        if a == 0:
            return b, 0, 1
        gcd_val, x1, y1 = extended_gcd(b % a, a)
        x = y1 - (b // a) * x1
        y = x1
        return gcd_val, x, y

    gcd_val, x, _ = extended_gcd(a % mod, mod)
    if gcd_val != 1:
        raise ValueError(f"Modular inverse does not exist: gcd({a}, {mod}) = {gcd_val} != 1")
    return x % mod


def next_prime(n: Number) -> int:
    """Find the smallest prime number >= n.

    Args:
        n: Starting value

    Returns:
        int: Smallest prime >= n

    Raises:
        TypeError: If n is not an integer
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("next_prime requires an integer argument")
    n = int(n)
    if n <= 2:
        return 2
    candidate = n if n % 2 != 0 else n + 1
    while not is_prime(candidate):
        candidate += 2
    return candidate


def prev_prime(n: Number) -> int:
    """Find the largest prime number <= n.

    Args:
        n: Starting value

    Returns:
        int: Largest prime <= n

    Raises:
        ValueError: If n < 2 (no prime exists <= n)
        TypeError: If n is not an integer
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("prev_prime requires an integer argument")
    n = int(n)
    if n < 2:
        raise ValueError("No prime exists less than or equal to n (n must be >= 2)")
    if n == 2:
        return 2
    candidate = n if n % 2 != 0 else n - 1
    while candidate >= 2 and not is_prime(candidate):
        candidate -= 2
    if candidate < 2:
        return 2
    return candidate


def totient(n: Number) -> int:
    """Compute Euler's totient function φ(n).

    Returns the count of integers from 1 to n that are coprime with n.

    Args:
        n: Positive integer

    Returns:
        int: φ(n), the count of coprimes

    Raises:
        ValueError: If n < 1
        TypeError: If n is not an integer
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("totient requires an integer argument")
    n = int(n)
    if n < 1:
        raise ValueError("totient requires a positive integer")
    if n == 1:
        return 1
    # Use the formula: φ(n) = n * Π(1 - 1/p) for each prime p dividing n
    result = n
    temp = n
    p = 2
    while p * p <= temp:
        if temp % p == 0:
            while temp % p == 0:
                temp //= p
            result -= result // p
        p += 1
    if temp > 1:
        result -= result // temp
    return result


def divisors(n: Number) -> List[int]:
    """Return all positive divisors of n in sorted order.

    Args:
        n: Positive integer

    Returns:
        list[int]: Sorted list of all positive divisors

    Raises:
        ValueError: If n < 1
        TypeError: If n is not an integer
    """
    if not isinstance(n, (int, float)) or (isinstance(n, float) and not n.is_integer()):
        raise TypeError("divisors requires an integer argument")
    n = int(n)
    if n < 1:
        raise ValueError("divisors requires a positive integer")
    result = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            result.append(i)
            if i != n // i:
                result.append(n // i)
        i += 1
    return sorted(result)


def permutations(n: int, k: Optional[int] = None) -> int:
    """Calculate permutations of n items optionally taken k at a time."""
    n = _ensure_non_negative_integer(n, "n")
    if k is None:
        return math.factorial(n)
    k = _ensure_non_negative_integer(k, "k")
    if k > n:
        raise ValueError("k must be less than or equal to n for permutations")
    if hasattr(math, "perm"):
        return math.perm(n, k)
    return math.factorial(n) // math.factorial(n - k)


def arrangements(n: int, k: int) -> int:
    """Calculate arrangements (nPk) of n items taken k at a time."""
    return permutations(n, k)


def combinations(n: int, k: int) -> int:
    """Calculate combinations (nCk) of n items taken k at a time."""
    n = _ensure_non_negative_integer(n, "n")
    k = _ensure_non_negative_integer(k, "k")
    if k > n:
        raise ValueError("k must be less than or equal to n for combinations")
    if hasattr(math, "comb"):
        return math.comb(n, k)
    return math.factorial(n) // (math.factorial(k) * math.factorial(n - k))
