"""The Flask routes, one module per topic. They register on the app itself, so ``url_for`` names stay plain."""

from __future__ import annotations

from server.app_manager import MatHudFlask
from server.request_counter import RequestCounter
from server.routes import app_info, auth, cas, conversation, debug, messages, speech, tool_search, workspaces

_TOPICS = (auth, app_info, messages, conversation, workspaces, tool_search, cas, speech, debug)


def register_routes(app: MatHudFlask) -> None:
    """Register every route with the Flask application."""
    app.model_requests = RequestCounter()
    for topic in _TOPICS:
        topic.register(app)
