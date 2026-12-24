"""Which provider instance answers a request: by model, and all that keep a conversation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from server.ai_model import AIModel, PROVIDER_OPENAI
from server.conversation.tool_set import get_configured_tool_mode
from server.conversation.transcript import chat_record_of
from server.openai_api_base import OpenAIAPIBase
from server.providers import create_provider_instance, is_local_provider
from server.workspace_chat import build_restored_history

if TYPE_CHECKING:
    from server.app_manager import MatHudFlask


def get_provider_for_model(app: MatHudFlask, model_id: str) -> OpenAIAPIBase:
    """Get or create the appropriate provider instance for a model.

    Args:
        app: The Flask application instance
        model_id: The model identifier

    Returns:
        The API provider instance for the model
    """
    model = AIModel.from_identifier(model_id)
    provider_name = model.provider

    # For OpenAI, use the existing api instances
    if provider_name == PROVIDER_OPENAI:
        if model.is_reasoning_model:
            return app.responses_api
        return app.ai_api

    # For other providers, use lazy-loaded instances
    if provider_name not in app.providers:
        create_kwargs: Dict[str, Any] = {"model": model}
        # Keep providers in search-first mode by default to reduce initial tool payload
        # (MATHUD_TOOL_EXPOSURE=full exposes every tool). Local providers read the
        # setting themselves and take no tool_mode argument.
        if not is_local_provider(provider_name):
            create_kwargs["tool_mode"] = get_configured_tool_mode()

        provider_instance = create_provider_instance(provider_name, **create_kwargs)
        if provider_instance is None:
            raise ValueError(
                f"Provider '{provider_name}' is not available. Check that the API key is configured in .env."
            )
        app.providers[provider_name] = provider_instance

    # Update the model on the cached provider instance
    provider = app.providers[provider_name]
    provider.set_model(model_id)
    return provider


def update_all_provider_models(app: MatHudFlask, model_id: str) -> None:
    """Synchronize the model selection across the built-in OpenAI providers.

    Both ``app.ai_api`` and ``app.responses_api`` are updated so that
    whichever one handles the next request uses the correct model.

    Args:
        app: The Flask application instance.
        model_id: The model identifier string (e.g. ``"gpt-6-sol"``).
    """
    app.ai_api.set_model(model_id)
    app.responses_api.set_model(model_id)


def get_active_provider(app: MatHudFlask, model_id: Optional[str]) -> OpenAIAPIBase:
    """Return the correct provider for a given model, updating built-in APIs.

    When *model_id* is provided the built-in OpenAI providers are
    synchronized via :func:`update_all_provider_models` and the
    appropriate provider instance is resolved (creating one lazily if
    needed).  When *model_id* is ``None`` the default ``app.ai_api``
    provider is returned.

    Args:
        app: The Flask application instance.
        model_id: The model identifier, or ``None`` for the default.

    Returns:
        The provider instance that should handle the current request.
    """
    if model_id:
        update_all_provider_models(app, model_id)
        return get_provider_for_model(app, model_id)

    return app.ai_api


def conversation_apis(app: MatHudFlask, model_id: Optional[str] = None) -> List[OpenAIAPIBase]:
    """Return every provider instance that keeps conversation history.

    That is the two built-in OpenAI APIs, the providers created so far and, when
    *model_id* is given, the provider for that model (created if needed), so a
    restored conversation reaches the model the user continues with. A model
    whose provider cannot be created (no API key, for instance) is skipped.
    """
    apis: List[OpenAIAPIBase] = [app.ai_api, app.responses_api]
    apis.extend(app.providers.values())
    if model_id:
        try:
            apis.append(get_active_provider(app, model_id))
        except Exception:
            pass
    unique: List[OpenAIAPIBase] = []
    for api in apis:
        if all(api is not seen for seen in unique):
            unique.append(api)
    return unique


def hand_over_conversation(app: MatHudFlask, api: OpenAIAPIBase) -> None:
    """Make *api* the one that answers from now on, with the conversation so far.

    Every provider instance keeps its own history. When the user switches to a model
    of another one, the new instance gets the conversation as plain text (with the
    limits of a chat restored from a workspace), and a request the old one still runs
    is abandoned. The images attached last go along with the user's next message.
    """
    previous = app.conversation_api
    app.conversation_api = api
    if previous is None or previous is api:
        return
    with previous.conversation.lock:
        previous.conversation.abandon_requests_in_flight()
        images = previous.conversation.attached_images
        chat = chat_record_of(previous.messages, sent_again=images if api.model.has_vision else ())
    with api.conversation.lock:
        api.restore_conversation(build_restored_history(chat, keep_unanswered=True))
        api.conversation.attached_images = images
