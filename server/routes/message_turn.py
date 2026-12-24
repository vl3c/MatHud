"""One request to the model on behalf of a chat route: claiming its turn and finishing its reply."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

from server.ai_model import PROVIDER_OPENAI
from server.app_manager import MatHudFlask
from server.openai_api_base import OpenAIAPIBase
from server.provider_lookup import get_active_provider, hand_over_conversation
from server.routes.message_request import MessageRequest
from server.tool_loading import inject_searched_tools, load_tool, prepare_tool_calls, unload_tools_after_error

_logger = logging.getLogger(__name__)


@dataclass
class MessageTurn:
    """The running request, the provider that answers it and the conversation generation it runs under.

    A stop, a client timeout, a new user message or a new conversation abandons the generation: from
    then on nothing more of the request is streamed, logged or acted on.
    """

    app: MatHudFlask
    request: MessageRequest
    provider: OpenAIAPIBase
    api: OpenAIAPIBase  # the provider, or the Responses API for OpenAI's reasoning models
    generation: int

    @property
    def token(self) -> str:
        """Names the turn; the client sends it back with tool results and with a stop."""
        return self.api.conversation.turn_token_of(self.generation)

    @property
    def is_abandoned(self) -> bool:
        return self.api.conversation.is_abandoned(self.generation)

    @property
    def uses_responses_api(self) -> bool:
        return self.api is self.app.responses_api

    def open_stream(self) -> Iterator[Any]:
        """The provider's event stream. The prompt joins the history now; the model is called when it is read."""
        if self.uses_responses_api:
            return self.app.responses_api.create_response_stream(self.request.message, generation=self.generation)
        return self.provider.create_chat_completion_stream(self.request.message, generation=self.generation)

    def prepare_tool_calls(self, tool_calls: Any) -> List[Dict[str, Any]]:
        """The reply's tool calls as the client gets them (see ``tool_loading.prepare_tool_calls``)."""
        calls = [cast(Dict[str, Any], call) for call in tool_calls if isinstance(call, dict)]
        return prepare_tool_calls(self.app, calls, self.provider) if calls else []

    def record_metrics(self, metrics: Any) -> Optional[Dict[str, Any]]:
        """Tag the request's metrics with what started it and log them as a JSON line.

        ``request_kind`` is ``user_message`` for the first request of a turn and
        ``tool_results`` for the follow-up requests that answer tool calls, so the
        log can be grouped into turns. Returns the tagged metrics, or None.
        """
        if not isinstance(metrics, dict):
            return None
        metrics["request_kind"] = "tool_results" if self.request.has_tool_results else "user_message"
        try:
            self.app.log_manager.log_response_metrics(metrics)
        except Exception:
            _logger.exception("Failed to log response metrics")
        return cast(Dict[str, Any], metrics)

    def unload_tools_after_error(self) -> None:
        unload_tools_after_error(self.app, self.provider)


def start_turn(app: MatHudFlask, message_request: MessageRequest) -> Optional[MessageTurn]:
    """Claim a turn for a request and log it, or None when the turn its tool results continue has ended."""
    provider = get_active_provider(app, message_request.ai_model)
    model = provider.get_model()
    api = app.responses_api if model.provider == PROVIDER_OPENAI and model.is_reasoning_model else provider
    if not message_request.has_tool_results:
        hand_over_conversation(app, api)
    generation = _claim_generation(api, message_request)
    if generation is None:
        _logger.info("Dropped the tool results of a turn that was stopped or whose conversation was reset")
        return None

    app.log_manager.log_user_message(message_request.message)
    if isinstance(message_request.action_trace, dict):
        app.log_manager.log_action_trace(message_request.action_trace)
    inject_searched_tools(app, provider, message_request.tool_call_results)
    if message_request.asks_to_be_shown:
        load_tool(app, provider, "show_explanation")
    app.current_attached_images = message_request.attached_images
    return MessageTurn(app, message_request, provider, api, generation)


def _claim_generation(api: OpenAIAPIBase, message_request: MessageRequest) -> Optional[int]:
    """The conversation generation a request runs under, or None when its turn already ended.

    A request with a new user message starts a new turn: whatever an earlier turn
    still runs is abandoned (tools its ``search_tools`` calls loaded stay loaded for
    the rest of the conversation). A request with tool results continues the turn it
    names (the client sends the turn it got from the server); once a stop, a timeout
    or a new conversation has ended that turn, the request is dropped. The provider is
    handed the generation claimed here, so the route and the provider never disagree
    about it.
    """
    if not message_request.has_tool_results:
        return api.conversation.begin_turn()
    turn = message_request.turn
    return api.conversation.continue_turn(turn if isinstance(turn, str) and turn else None)
