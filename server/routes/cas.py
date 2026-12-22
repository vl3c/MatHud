"""The SymPy endpoint of the CAS tools."""

from __future__ import annotations

from typing import Dict, Optional, cast

from flask import request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.routes.auth import require_auth
from server.routes.responses import error_response


def register(app: MatHudFlask) -> None:
    @app.route("/api/cas", methods=["POST"])
    @require_auth
    def cas_route() -> ResponseReturnValue:
        """Run one SymPy computation for the CAS tools (server/sympy_cas.py).

        Request body:
            operation (str): limit, integrate, solve, solve_system, solve_inequality, simplify,
                expand, factor, derive, equivalent, taylor, apart or summation
            args (dict): the operation's arguments, all strings (or null for an absent bound)

        Returns:
            data {"result": ...} (null when SymPy has no answer; its numbers are text, so
            Brython's json.loads can read them), {"error": message} for an
            expression it refuses, {"timeout": true}, 503 when SymPy is not installed (the
            client then stops asking; its symbolic tools say so and its numeric ones still
            answer) or 502 when its worker did not answer.
        """
        from server.sympy_cas import MAX_EXPRESSION_LENGTH, MAX_SYSTEM_TEXT_LENGTH
        from server.sympy_engine import get_engine

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("operation"), str):
            return error_response("Invalid request body", 400)
        args = payload.get("args")
        if not isinstance(args, dict) or not all(isinstance(value, (str, type(None))) for value in args.values()):
            return error_response("args must map names to strings", 400)
        for name, value in args.items():
            limit = MAX_SYSTEM_TEXT_LENGTH if name == "equations" else MAX_EXPRESSION_LENGTH
            if value is not None and len(value) > limit:
                return error_response(f"The {name} argument is longer than {limit} characters", 400)
        response = get_engine().compute(payload["operation"], cast(Dict[str, Optional[str]], args))
        if response.get("installed") is False:
            return error_response("SymPy is not installed", 503)
        if response.get("unavailable"):
            # A worker that crashed or did not start: this request falls back, later ones retry
            return error_response("The SymPy worker did not answer", 502)
        return AppManager.make_response(data=cast(JsonValue, response))
