"""Logging in with the access code, and the check every other route makes."""

from __future__ import annotations

import functools
import hmac
import math
import time
from collections.abc import Callable
from typing import Any, TypeVar, cast

from flask import flash, redirect, render_template, request, session, url_for
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, MatHudFlask
from server.routes.login_limiter import login_limiter

F = TypeVar("F", bound=Callable[..., ResponseReturnValue])


def require_auth(f: F) -> F:
    """Decorator to require authentication for routes when deployed.

    Only enforces authentication when running in deployed environments.
    In development mode, allows unrestricted access.

    Args:
        f: The route function to protect

    Returns:
        Wrapped function that checks authentication before proceeding
    """

    @functools.wraps(f)
    def decorated_function(*args: Any, **kwargs: Any) -> ResponseReturnValue:
        # Require authentication when deployed or explicitly enabled
        if AppManager.requires_auth():
            if not session.get("authenticated"):
                return redirect(url_for("login"))
        return f(*args, **kwargs)

    return cast(F, decorated_function)


def register(app: MatHudFlask) -> None:
    @app.route("/login", methods=["GET", "POST"])
    def login() -> ResponseReturnValue:
        """Handle user authentication with access code."""
        if not AppManager.requires_auth():
            return redirect(url_for("get_index"))

        # If user is already authenticated, redirect to main page
        if session.get("authenticated"):
            return redirect(url_for("get_index"))

        if request.method == "POST":
            return _log_in(request.form.get("pin", ""))
        return render_template("login.html")

    @app.route("/logout")
    def logout() -> ResponseReturnValue:
        """Handle user logout and session cleanup."""
        session.pop("authenticated", None)
        if AppManager.requires_auth():
            return redirect(url_for("login"))
        return redirect(url_for("get_index"))

    @app.route("/auth_status")
    def auth_status() -> ResponseReturnValue:
        """Return authentication status information."""
        return AppManager.make_response(
            data={"auth_required": AppManager.requires_auth(), "authenticated": session.get("authenticated", False)}
        )


def _log_in(pin: str) -> ResponseReturnValue:
    """Answer a submitted access code: into the app, or back to the login page with the reason."""
    # Key per-IP limiting on the real socket peer. The X-Forwarded-For header
    # is client-controlled and MUST NOT be trusted for security decisions;
    # trusting it would let an attacker reset the limiter on every request.
    client_ip = request.remote_addr or "unknown"
    now = time.time()
    if login_limiter.is_locked_for_everyone(now):
        flash("Too many failed login attempts across all users. Please try again later.")
        return render_template("login.html"), 429

    auth_pin = AppManager.get_auth_pin()
    if not auth_pin:
        flash("Authentication not configured")
        return render_template("login.html")

    # As bytes: compare_digest refuses text with other than ASCII letters
    if hmac.compare_digest(pin.encode(), auth_pin.encode()):
        # A correct code logs in at once, also during the address's pause.
        session["authenticated"] = True
        login_limiter.forget(client_ip)
        return redirect(url_for("get_index"))

    seconds_left = login_limiter.record_failure(client_ip, now)
    if seconds_left is not None:
        flash(f"Too many attempts. Please wait {math.ceil(seconds_left)} seconds.")
        return render_template("login.html"), 429
    flash("Invalid access code")
    return render_template("login.html")
