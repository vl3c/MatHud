"""The search_tools endpoint."""

from __future__ import annotations

from typing import cast

from flask import request
from flask.typing import ResponseReturnValue

from server.app_manager import AppManager, JsonValue, MatHudFlask
from server.provider_lookup import get_provider_for_model
from server.routes.auth import require_auth
from server.routes.responses import error_response
from server.tool_search_service import DEFAULT_SEARCH_RESULTS


def register(app: MatHudFlask) -> None:
    @app.route("/search_tools", methods=["POST"])
    @require_auth
    def search_tools_route() -> ResponseReturnValue:
        """Search for tools matching a query description.

        Uses AI-powered semantic matching to find the most relevant tools
        for a given task description.

        Request body:
            query (str): Description of what the user wants to accomplish
            max_results (int, optional): Maximum number of tools to return (default: 5, max: 6)

        Returns:
            JSON response with the names of the matching tools
        """
        from server.tool_search_service import ToolSearchService

        request_payload = request.get_json(silent=True)
        if not isinstance(request_payload, dict):
            return error_response("Invalid request body", 400)

        query = request_payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return error_response("Query is required", 400)

        max_results_raw = request_payload.get("max_results")
        max_results = DEFAULT_SEARCH_RESULTS
        if isinstance(max_results_raw, int):
            max_results = max_results_raw
        elif isinstance(max_results_raw, float):
            max_results = int(max_results_raw)

        # Get current model from request to use same provider for search
        ai_model_raw = request_payload.get("ai_model")
        ai_model = ai_model_raw if isinstance(ai_model_raw, str) else None

        try:
            # Use current provider's client/model if a local model is specified
            if ai_model:
                provider = get_provider_for_model(app, ai_model)
                service = ToolSearchService(
                    client=provider.client,
                    default_model=provider.get_model(),
                )
            else:
                service = ToolSearchService(client=app.ai_api.client)
            result = service.search_tools_formatted(
                query=query,
                max_results=max_results,
            )
            return AppManager.make_response(data=cast(JsonValue, result))
        except Exception as exc:
            return error_response(str(exc), 500)
