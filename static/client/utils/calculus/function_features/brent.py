"""Brent's root finder and minimiser."""

from __future__ import annotations

import math
from typing import Callable, Tuple

from utils.calculus.function_features.numeric_noise import EPS

SQRT_EPS = math.sqrt(EPS)
GOLDEN = 0.5 * (3.0 - math.sqrt(5.0))


def brent_root(
    f: Callable[[float], float], a: float, b: float, fa: float, fb: float, xtol: float, max_iter: int = 200
) -> Tuple[float, float]:
    """Brent's root finder on a sign-change bracket [a, b] (as in SciPy's brentq).

    Returns the last iterate and its value; a non-finite value means f is undefined
    somewhere inside the bracket.
    """
    x_pre, x_cur = a, b
    f_pre, f_cur = fa, fb
    x_blk, f_blk = 0.0, 0.0
    s_pre, s_cur = 0.0, 0.0
    for _ in range(max_iter):
        if f_pre != 0.0 and f_cur != 0.0 and (f_pre < 0.0) != (f_cur < 0.0):
            x_blk, f_blk = x_pre, f_pre
            s_pre = s_cur = x_cur - x_pre
        if abs(f_blk) < abs(f_cur):
            x_pre, x_cur, x_blk = x_cur, x_blk, x_cur
            f_pre, f_cur, f_blk = f_cur, f_blk, f_cur
        delta = (xtol + 4.0 * EPS * abs(x_cur)) / 2.0
        s_bis = (x_blk - x_cur) / 2.0
        if f_cur == 0.0 or abs(s_bis) < delta:
            return x_cur, f_cur
        if abs(s_pre) > delta and abs(f_cur) < abs(f_pre):
            try:
                if x_pre == x_blk:
                    s_try = -f_cur * (x_cur - x_pre) / (f_cur - f_pre)
                else:
                    d_pre = (f_pre - f_cur) / (x_pre - x_cur)
                    d_blk = (f_blk - f_cur) / (x_blk - x_cur)
                    s_try = -f_cur * (f_blk * d_blk - f_pre * d_pre) / (d_blk * d_pre * (f_blk - f_pre))
            except ZeroDivisionError:
                # Values so small their differences underflow: bisect instead
                s_try = math.inf
            if 2.0 * abs(s_try) < min(abs(s_pre), 3.0 * abs(s_bis) - delta):
                s_pre, s_cur = s_cur, s_try
            else:
                s_pre = s_cur = s_bis
        else:
            s_pre = s_cur = s_bis
        x_pre, f_pre = x_cur, f_cur
        x_cur += s_cur if abs(s_cur) > delta else (delta if s_bis > 0 else -delta)
        f_cur = f(x_cur)
        if not math.isfinite(f_cur):
            return x_cur, f_cur
    return x_cur, f_cur


def brent_minimize(
    f: Callable[[float], float], a: float, b: float, xatol: float, max_iter: int = 500
) -> Tuple[float, float]:
    """Brent's bounded minimizer on [a, b] (golden section plus parabolic steps, as in fminbound)."""
    fulc = nfc = xf = a + GOLDEN * (b - a)
    fx = f(xf)
    ffulc = fnfc = fx
    rat = e = 0.0
    xm = 0.5 * (a + b)
    tol1 = SQRT_EPS * abs(xf) + xatol / 3.0
    tol2 = 2.0 * tol1
    for _ in range(max_iter):
        if abs(xf - xm) <= tol2 - 0.5 * (b - a):
            break
        golden_step = True
        if abs(e) > tol1:
            golden_step = False
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r, e = e, rat
            if abs(p) < abs(0.5 * q * r) and q * (a - xf) < p < q * (b - xf):
                rat = p / q
                x = xf + rat
                if (x - a) < tol2 or (b - x) < tol2:
                    rat = tol1 if xm >= xf else -tol1
            else:
                golden_step = True
        if golden_step:
            e = (a - xf) if xf >= xm else (b - xf)
            rat = GOLDEN * e
        step = max(abs(rat), tol1)
        x = xf + (step if rat >= 0 else -step)
        fu = f(x)
        if fu <= fx:
            if x >= xf:
                a = xf
            else:
                b = xf
            fulc, ffulc = nfc, fnfc
            nfc, fnfc = xf, fx
            xf, fx = x, fu
        else:
            if x < xf:
                a = x
            else:
                b = x
            if fu <= fnfc or nfc == xf:
                fulc, ffulc = nfc, fnfc
                nfc, fnfc = x, fu
            elif fu <= ffulc or fulc == xf or fulc == nfc:
                fulc, ffulc = x, fu
        xm = 0.5 * (a + b)
        tol1 = SQRT_EPS * abs(xf) + xatol / 3.0
        tol2 = 2.0 * tol1
    return xf, fx
