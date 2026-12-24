"""Keeps other web sites away from the app: who may send requests, and what its pages may load.

A local app has no login, so the browser of its user is the way in. A page anywhere can send
requests to 127.0.0.1, and it can point its own domain at 127.0.0.1 (DNS rebinding) to read the
answers too, as if it were the app's own page.
"""

from __future__ import annotations

import mimetypes
import os
from collections.abc import Callable
from typing import FrozenSet, Optional
from urllib.parse import urlsplit

from flask import Flask, Response, request
from flask.typing import ResponseReturnValue

# Further host names a local app answers to, separated by commas (e.g. a name in the hosts file)
ALLOWED_HOSTS_ENV = "MATHUD_ALLOWED_HOSTS"
LOCAL_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))

_SAFE_METHODS = frozenset(("GET", "HEAD", "OPTIONS"))

# Brython compiles Python to JavaScript in the page and index.html has inline scripts, so script-src
# cannot stop an injected script. The rest keeps one from loading or sending anything elsewhere.
CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "media-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)
_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


def protect_requests(app: Flask, requires_auth: Callable[[], bool]) -> None:
    """Refuse other sites' requests and add the security headers to every answer.

    ``requires_auth`` tells whether visitors log in; then the host name may be any, since
    another domain's page does not have the login cookie.
    """
    _name_static_types()

    @app.before_request
    def refuse_other_sites() -> Optional[ResponseReturnValue]:
        if not requires_auth() and _host_name(request.host) not in _allowed_hosts():
            return _refusal(f"MatHud does not answer to this host name; add it to {ALLOWED_HOSTS_ENV} to allow it.")
        if request.method not in _SAFE_METHODS and _comes_from_another_site():
            return _refusal("Requests from other sites are not allowed.")
        return None

    @app.after_request
    def add_security_headers(response: Response) -> Response:
        for name, value in _HEADERS.items():
            response.headers.setdefault(name, value)
        return response


def _allowed_hosts() -> FrozenSet[str]:
    extra = (_host_name(host.strip()) for host in os.environ.get(ALLOWED_HOSTS_ENV, "").split(","))
    return LOCAL_HOSTS.union(host for host in extra if host)


def _host_name(host: str) -> str:
    """The name in ``name:port`` in lower case, without the brackets of an IPv6 address; empty when unreadable."""
    try:
        return urlsplit(f"//{host}").hostname or ""
    except ValueError:
        return ""


def _comes_from_another_site() -> bool:
    """What the browser says about the page that sent the request; programs such as the CLI say nothing."""
    site = request.headers.get("Sec-Fetch-Site")
    if site is not None:
        return site not in ("same-origin", "none")
    origin = request.headers.get("Origin")
    return origin is not None and origin.partition("://")[2] != request.host


def _refusal(message: str) -> ResponseReturnValue:
    return {"status": "error", "message": message, "data": None}, 403


def _name_static_types() -> None:
    """Windows can have other types for these registered, and with nosniff the browser refuses them then."""
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
