"""The page itself and what it asks about the app: models, settings, running requests."""

from __future__ import annotations

from collections.abc import Container
from typing import Any, Dict, List

from flask import jsonify, render_template
from flask.typing import ResponseReturnValue

from server.ai_model import AIModel, PROVIDER_LOCAL_AGENT, PROVIDER_OPENAI, PROVIDER_OPENROUTER
from server.app_manager import AppManager, MatHudFlask
from server.conversation.tool_set import get_configured_tool_mode
from server.providers import ProviderRegistry
from server.routes.auth import require_auth


def register(app: MatHudFlask) -> None:
    @app.route("/")
    @require_auth
    def get_index() -> ResponseReturnValue:
        return render_template("index.html")

    @app.route("/api/available_models", methods=["GET"])
    @require_auth
    def get_available_models() -> ResponseReturnValue:
        """Return models grouped by provider, only for available providers."""
        available = ProviderRegistry.get_available_providers()
        if PROVIDER_LOCAL_AGENT in available:
            _reread_local_models()
        return jsonify(_models_by_group(available))

    @app.route("/api/requests_in_flight", methods=["GET"])
    @require_auth
    def requests_in_flight_route() -> ResponseReturnValue:
        """How many model requests (/send_message, /send_message_stream) are still running.

        A stopped turn's request goes on until the model's reply arrives (or its next
        token, for the streaming providers, which then stop reading). The scenario
        harness waits for this to reach 0 before it starts the next turn, so a
        stopped request neither shares the model server with it nor skews its timing.
        """
        return AppManager.make_response(data={"requests_in_flight": app.model_requests.count})

    @app.route("/api/automation_settings", methods=["GET"])
    @require_auth
    def automation_settings_route() -> ResponseReturnValue:
        """The server's effective settings that bear on what an automated run may send.

        The CLI's desktop automation (``desktop prompt``, ``test scenarios
        --attach-desktop``) drives a server it did not start and cannot pin, so
        it reads these and refuses a paid provider unless tool searches stay
        local and OpenRouter does not retry (both would send requests its
        request cap cannot count).
        """
        from server.providers.openrouter_api import OpenRouterAPI, configured_max_retries
        from server.tool_search_service import configured_search_mode

        return AppManager.make_response(
            data={
                "tool_search_mode": configured_search_mode(),
                "openrouter_max_retries": configured_max_retries(OpenRouterAPI.MAX_RETRIES),
                "tool_exposure": get_configured_tool_mode(),
            }
        )


def _reread_local_models() -> None:
    """Re-read the local provider's models: the server hosts one at a time, so an earlier list may be stale.

    Stale entries are dropped only once a refresh has returned replacements,
    because an unregistered id falls back to the OpenAI provider and a request
    still naming it would be sent to OpenAI instead of failing.
    """
    refreshed = AIModel.refresh_local_models(PROVIDER_LOCAL_AGENT)
    if refreshed:
        AIModel.unregister_local_models(PROVIDER_LOCAL_AGENT, keep=refreshed)


def _models_by_group(available: Container[str]) -> Dict[str, List[Dict[str, Any]]]:
    """The models of the available providers, under the headings of the model dropdown."""
    groups: Dict[str, List[Dict[str, Any]]] = {
        "local_agent": [],
        "openai": [],
        "anthropic": [],
        "openrouter_paid": [],
        "openrouter_free": [],
    }
    for model_id, config in list(AIModel.MODEL_CONFIGS.items()):
        provider = config.get("provider", PROVIDER_OPENAI)
        group = _model_group(provider, model_id)
        if provider in available and group in groups:
            groups[group].append(
                {
                    "id": model_id,
                    "has_vision": config.get("has_vision", False),
                    "display_name": config.get("display_name", model_id),
                }
            )
    return groups


def _model_group(provider: str, model_id: str) -> str:
    if provider == PROVIDER_OPENROUTER:
        return "openrouter_free" if model_id.endswith(":free") else "openrouter_paid"
    return provider
