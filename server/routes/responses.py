"""Answers the routes share."""

from __future__ import annotations

from typing import Tuple

from flask import Response

from server.app_manager import AppManager


def error_response(message: str, code: int) -> Tuple[Response, int]:
    """The app's JSON error with an HTTP status code."""
    return AppManager.make_response(message=message, status="error", code=code)
