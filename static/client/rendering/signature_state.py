"""Render state of drawables that read parameters: ``get_state()`` plus the parameter values read.

A function such as ``a*sin(x)`` keeps the same ``get_state()`` when the parameter ``a``
changes, yet its samples change. Render caches (plan signatures, area dependencies, the
function renderable's model signature) key on ``signature_state(drawable)`` instead, which
adds the current values of the parameters the drawable reads (``parameter_names()``)
and, for those, the derived ``corner_points`` (not in ``get_state()``).
"""

from __future__ import annotations

from typing import Any, Optional

from expressions import compiled_expression


def signature_state(drawable: Any) -> Optional[Any]:
    """``drawable.get_state()`` with ``"_parameters"`` added when it reads parameters; None on failure."""
    get_state = getattr(drawable, "get_state", None)
    if not callable(get_state):
        return None
    try:
        state = get_state()
    except Exception:
        return None
    drawn_state = getattr(drawable, "drawn_state", None)
    if callable(drawn_state) and isinstance(state, dict):
        state = {**state, "_drawn": drawn_state()}  # a path samples anew without any change of its state
    if not compiled_expression.has_parameters() or not isinstance(state, dict):
        return state
    names_of = getattr(drawable, "parameter_names", None)
    if not callable(names_of):
        return state
    try:
        names = names_of()
    except Exception:
        return state
    if not names:
        return state
    keyed = dict(state)
    keyed["_parameters"] = tuple((name, compiled_expression.parameter_value(name)) for name in names)
    # Corners are derived, not saved, and a live change analyses them at most every 100 ms in
    # the view only: the settle that recomputes them keeps the parameter values, so they are
    # keyed too, or the last live frame's paths would stay drawn
    corners = getattr(drawable, "corner_points", None)
    if corners:
        keyed["_corners"] = tuple(corners)
    return keyed
