"""Chat UI manager for the AI interface.

Manages message rendering, streaming token display, markdown parsing,
and MathJax rendering for the chat interface. Owns all DOM manipulation
for chat messages (user, AI, system) and the streaming response lifecycle.
Keeps the conversation's ``ChatTranscript`` (saved with workspaces) and
rebuilds the chat from a saved one.

Extracted from ``AIInterface`` to reduce god-class complexity while
preserving the identical public behaviour.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple, cast

from browser import document, html, window

from chat.chat_transcript import ChatTranscript
from chat.explanation_entry import copied_text, create_explanation_entry
from chat.markdown_parser import MarkdownParser
from chat.message_menu_manager import MessageMenuManager
from chat.tool_call_log_manager import ToolCallLogManager
from chat.turn_metrics import format_metrics_details, format_metrics_footer

# What the server sends when a model starts to reason before (or without) any summary text
REASONING_PLACEHOLDER = "(Reasoning in progress...)"


class ChatUIManager:
    """Manages chat message rendering, streaming display, and markdown formatting.

    Attributes:
        markdown_parser: Converts markdown text to HTML for rich formatting.
    """

    def __init__(
        self,
        message_menu: MessageMenuManager,
        tool_call_log: ToolCallLogManager,
        on_image_click: Optional[Callable[[str], None]] = None,
        on_start_timeout: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._message_menu = message_menu
        self._tool_call_log = tool_call_log
        self._on_image_click = on_image_click
        self._on_start_timeout = on_start_timeout

        # Markdown parser
        self.markdown_parser: MarkdownParser = MarkdownParser()

        # User/assistant messages of the conversation, saved with workspaces
        self.transcript: ChatTranscript = ChatTranscript()

        # Streaming state
        self._stream_buffer: str = ""
        self._stream_content_element: Optional[Any] = None  # DOMNode
        self._stream_message_container: Optional[Any] = None  # DOMNode

        # Reasoning streaming state
        self._reasoning_buffer: str = ""
        self._reasoning_element: Optional[Any] = None  # DOMNode
        self._reasoning_details: Optional[Any] = None  # DOMNode (details element)
        self._reasoning_summary: Optional[Any] = None  # DOMNode (summary element)
        self._is_reasoning: bool = False

        self._request_start_time: Optional[float] = None  # Timestamp when user request started
        self._needs_continuation_separator: bool = False  # Add newline before next text after tool calls
        # Turn summary shown as a footer by the next finalize_stream (see turn_metrics.py)
        self._pending_turn_metrics: Optional[Dict[str, Any]] = None
        # What was shown over the canvas in this turn, in words, and how to show it again
        self._pending_explanation: Optional[Tuple[Dict[str, Any], Callable[[], None]]] = None
        self._progress_line: Optional[Any] = None  # DOMNode, see show_progress
        self._show_me_button: Optional[Any] = None  # DOMNode, see offer_show_me
        self._last_answer: Optional[Any] = None  # DOMNode of the latest AI message with text

    # ── Read-only properties for AIInterface access ──────────────

    @property
    def stream_buffer(self) -> str:
        """Return the current streaming text buffer."""
        return self._stream_buffer

    @stream_buffer.setter
    def stream_buffer(self, value: str) -> None:
        """Set the streaming text buffer."""
        self._stream_buffer = value

    @property
    def stream_container(self) -> Optional[Any]:
        """Return the current streaming message container DOM element."""
        return self._stream_message_container

    @property
    def stream_content(self) -> Optional[Any]:
        """Return the current streaming content DOM element."""
        return self._stream_content_element

    @property
    def needs_continuation_separator(self) -> bool:
        """Return whether a continuation separator is needed before next text."""
        return self._needs_continuation_separator

    @needs_continuation_separator.setter
    def needs_continuation_separator(self, value: bool) -> None:
        """Set the continuation separator flag."""
        self._needs_continuation_separator = value

    def unsaved_reply_text(self) -> str:
        """The reply text streamed since the last final event: what a stop or timeout saves.

        After a tool batch the buffer still holds the previous request's text until
        the next request's first token replaces it. The server already keeps that
        text with its tool calls, so it is not sent again.
        """
        return "" if self._needs_continuation_separator else self._stream_buffer

    @property
    def request_start_time(self) -> Optional[float]:
        """Return the timestamp when the current request started."""
        return self._request_start_time

    @request_start_time.setter
    def request_start_time(self, value: Optional[float]) -> None:
        """Set the timestamp when the current request started."""
        self._request_start_time = value

    @property
    def pending_turn_metrics(self) -> Optional[Dict[str, Any]]:
        """Return the turn summary the next finalize_stream shows as a footer."""
        return self._pending_turn_metrics

    @pending_turn_metrics.setter
    def pending_turn_metrics(self, value: Optional[Dict[str, Any]]) -> None:
        """Set the turn summary the next finalize_stream shows as a footer."""
        self._pending_turn_metrics = value

    # ── Markdown / rendering ─────────────────────────────────────

    def parse_markdown(self, text: str) -> str:
        """Parse markdown text to HTML using the dedicated markdown parser."""
        return cast(str, self.markdown_parser.parse(text))

    def render_math(self, root: Optional[Any] = None) -> Optional[Any]:
        """Typeset math in ``root`` (a message just added; default: the whole chat).

        Typesetting only the new message keeps the cost per message flat in long chats.
        Chat math is untrusted. The sanitiser (static/math_output_sanitizer.js) strips
        links, overlays and foreign ids/classes from MathJax's output; it runs as a
        MathJax render action on every render and re-render, and
        ``window.MatHudMathSafety.typesetAndSanitize`` runs it again over ``root`` after
        this typeset. If the sanitiser is missing, math is left as plain TeX text rather
        than typeset without it.

        Typesets are queued, so the math is in place only once the returned promise
        resolves (it never rejects). Returns None when nothing was typeset.
        """
        try:
            safety = getattr(window, "MatHudMathSafety", None)
            if safety is None or not hasattr(window, "MathJax"):
                return None
            return safety.typesetAndSanitize(root if root is not None else self._chat_history_element())
        except Exception:
            # MathJax not available or error occurred, continue silently
            return None

    def _render_math_and_scroll(self, root: Optional[Any] = None) -> None:
        """Typeset ``root`` and keep the chat scrolled to the end.

        The typeset finishes after this returns and display math makes a message taller,
        so the chat scrolls again once it is done, unless the user has scrolled up since.
        """
        typeset = self.render_math(root)
        self._scroll_to_bottom()
        if typeset is not None:
            try:
                top = self._chat_history_element().scrollTop
                typeset.then(lambda _count: self._scroll_to_bottom_unless_scrolled_up(top))
            except Exception:
                pass

    def _forget_chat_math(self, history: Any) -> None:
        """Drop MathJax's records of the chat's formulas before the chat is emptied."""
        try:
            mathjax = getattr(window, "MathJax", None)
            if mathjax is not None and hasattr(mathjax, "typesetClear"):
                mathjax.typesetClear([history])
        except Exception:
            pass

    # ── Message element creation ─────────────────────────────────

    def create_message_element(
        self,
        sender: str,
        message: str,
        message_type: str = "normal",
        images: Optional[list[str]] = None,
    ) -> Any:  # DOMNode
        """Create a styled message element with markdown support and optional images.

        Args:
            sender: The message sender ("User" or "AI")
            message: The message text content
            message_type: CSS class for message styling ("normal", "system")
            images: Optional list of image data URLs to display with the message

        Returns:
            DOM element for the message
        """
        try:
            # Create message container
            message_container = html.DIV(Class=f"chat-message {message_type}")

            # Create sender label
            sender_label = html.SPAN(f"{sender}: ", Class=f"chat-sender {sender.lower()}")

            # Parse markdown and create content element
            if sender == "AI":
                parsed_content = self.parse_markdown(message)
                content_element = html.DIV(Class="chat-content markdown")
                content_element.innerHTML = parsed_content
            else:
                # User messages are plain text. Set .text: Brython's html.SPAN(str) parses
                # the string as HTML, which would run markup from a message or a loaded chat.
                content_element = self._text_element(html.SPAN, message, "chat-content")

            # Assemble the message
            message_container <= sender_label
            message_container <= content_element

            # Add images if provided
            if images:
                images_container = html.DIV(Class="chat-message-images")
                for data_url in images:
                    img = html.IMG(src=data_url, Class="chat-message-image")
                    img.attrs["alt"] = "Attached image"

                    # Bind click to show modal
                    def make_image_click_handler(url: str) -> Any:
                        def handler(event: Any) -> None:
                            if self._on_image_click is not None:
                                self._on_image_click(url)

                        return handler

                    img.bind("click", make_image_click_handler(data_url))
                    images_container <= img
                message_container <= images_container

            # Store the raw source text for copy actions (do not rely on rendered HTML)
            self._message_menu.set_raw_text(message_container, message)
            self._message_menu.attach(message_container, is_ai_message=(sender == "AI"))

            return message_container

        except Exception as e:
            print(f"Error creating message element: {e}")
            # Fall back to simple paragraph. Escape sender/content before
            # interpolating into innerHTML so raw HTML never executes here.
            content = self._escape_html(message).replace("\n", "<br>")
            safe_sender = self._escape_html(sender)
            return html.P(f"<strong>{safe_sender}:</strong> {content}", innerHTML=True)

    @staticmethod
    def _text_element(factory: Callable[..., Any], text: str, class_name: str) -> Any:
        """Create an element showing ``text`` literally (never parsed as HTML)."""
        element = factory(Class=class_name)
        element.text = text
        return element

    def print_ai_message(
        self,
        ai_message: str,
        turn_metrics: Optional[Dict[str, Any]] = None,
        record: bool = False,
    ) -> None:
        """Print an AI message to the chat history with markdown support and scroll to bottom.

        Args:
            ai_message: The message text (markdown).
            turn_metrics: Optional turn summary shown as a metrics footer (see turn_metrics.py).
            record: Whether the message is an AI reply to keep in the transcript
                (not a local notice such as test results or a timeout).
        """
        if ai_message:
            message_element = self.create_message_element("AI", ai_message)
            if record:
                self.transcript.record_assistant(ai_message, explanation=self._pending_words())
                self._append_explanation(message_element)
                self._last_answer = message_element
            self.append_metrics_footer(message_element, turn_metrics)
            self._chat_history_element() <= message_element
            # Typeset the new message's math and scroll the chat history to the bottom
            self._render_math_and_scroll(message_element)

    def print_user_message(
        self,
        user_message: str,
        images: Optional[list[str]] = None,
        record: bool = False,
    ) -> None:
        """Print a user message to the chat history and scroll to bottom.

        Args:
            user_message: The text message from the user
            images: Optional list of image data URLs to display with the message
            record: Whether the message goes to the AI and belongs in the transcript
                (slash commands do not)
        """
        if record:
            self.withdraw_show_me()
            self.transcript.record_user(user_message, len(images) if images else 0)
        # Add the user's message to the chat history with markdown support
        message_element = self.create_message_element("User", user_message, images=images)
        self._chat_history_element() <= message_element
        # Typeset the new message's math and scroll the chat history to the bottom
        self._render_math_and_scroll(message_element)

    def print_notice(self, message: str, actions: Sequence[Tuple[str, Callable[[], None]]] = ()) -> None:
        """Print a notice as plain text, with buttons under it.

        The text may quote what a person's file holds, so it is never read as markdown or HTML.
        """
        notice = html.DIV(Class="chat-message system")
        notice <= html.SPAN("System: ", Class="chat-sender system")
        content = html.DIV(Class="chat-content")
        content.text = message
        notice <= content
        if actions:
            buttons = html.DIV(Class="chat-actions")
            for label, action in actions:
                buttons <= self._action_button(label, action)
            notice <= buttons
        self._message_menu.set_raw_text(notice, message)
        self._message_menu.attach(notice)
        history = self._chat_history_element()
        history <= notice
        history.scrollTop = history.scrollHeight

    # ── Explanations over the canvas ─────────────────────────────

    def keep_explanation(self, words: Dict[str, Any], on_replay: Callable[[], None]) -> None:
        """Put an explanation that was shown under the turn's answer (see explanation_entry.py)."""
        self._pending_explanation = (words, on_replay)

    def print_kept_explanation(self) -> None:
        """Give an explanation a message of its own when the turn ended without an answer to put it under."""
        words = self._pending_words()
        if words is None:
            return
        self.transcript.record_assistant("", explanation=words)
        message = html.DIV(Class="chat-message normal")
        message <= html.SPAN("AI: ", Class="chat-sender ai")
        self._append_explanation(message)
        self._message_menu.set_raw_text(message, copied_text(words))
        self._message_menu.attach(message)
        self._chat_history_element() <= message
        self._scroll_to_bottom()

    def _pending_words(self) -> Optional[Dict[str, Any]]:
        return self._pending_explanation[0] if self._pending_explanation is not None else None

    def _append_explanation(self, container: Any) -> None:
        if self._pending_explanation is not None:
            container <= create_explanation_entry(*self._pending_explanation)
            self._pending_explanation = None

    def offer_show_me(self, on_press: Callable[[], None]) -> None:
        """Put a button under the latest answer that asks for it to be shown on the canvas."""
        self.withdraw_show_me()
        if self._last_answer is None:
            return
        self._show_me_button = self._action_button("Show me", on_press)
        self._show_me_button.classList.add("chat-show-me")
        self._show_me_button.attrs["title"] = "Explain it step by step on the canvas"
        self._last_answer <= self._show_me_button
        self._scroll_to_bottom()

    def withdraw_show_me(self) -> None:
        """Take the button away: it belongs to the latest answer only."""
        if self._show_me_button is not None:
            self._show_me_button.remove()
            self._show_me_button = None

    def show_progress(self, text: str) -> None:
        """Say in the reply that is being made what takes so long, until ``clear_progress``."""
        if self._progress_line is not None:
            return
        self.ensure_stream_element()
        if self._stream_message_container is not None:
            self._progress_line = self._text_element(html.DIV, text, "chat-progress")
            self._stream_message_container <= self._progress_line
            self._scroll_to_bottom()

    def clear_progress(self) -> None:
        if self._progress_line is not None:
            self._progress_line.remove()
            self._progress_line = None
            self.remove_empty_container()

    @staticmethod
    def _action_button(label: str, action: Callable[[], None]) -> Any:
        button = html.BUTTON(label, type="button", Class="chat-action")
        button.bind("click", lambda _event: action())
        return button

    def print_system_message(self, message: str) -> None:
        """Print a system/command response to the chat history.

        Used for slash command responses that don't come from AI.

        Args:
            message: The message to display (supports markdown)
        """
        try:
            # Create message container with system styling
            message_container = html.DIV(Class="chat-message system")

            # Create sender label
            sender_label = html.SPAN("System: ", Class="chat-sender system")

            # Check if message is long and needs expandable display
            line_count = message.count("\n")
            is_long_message = len(message) > 800 or line_count > 20

            if is_long_message:
                # Create expandable content with details/summary
                content_element = self._create_expandable_content(message)
            else:
                # Parse markdown and create content element
                parsed_content = self.parse_markdown(message)
                content_element = html.DIV(Class="chat-content markdown")
                content_element.innerHTML = parsed_content

            # Assemble the message
            message_container <= sender_label
            message_container <= content_element

            # Store raw text for copy actions
            self._message_menu.set_raw_text(message_container, message)
            self._message_menu.attach(message_container)

            # Add to chat history
            self._chat_history_element() <= message_container

            # Typeset the new message's math and scroll to bottom
            self._render_math_and_scroll(message_container)
        except Exception as e:
            print(f"Error printing system message: {e}")
            # Fallback to simple paragraph
            fallback = html.P()
            fallback.text = f"System: {message}"
            self._chat_history_element() <= fallback

    def _create_expandable_content(self, message: str) -> Any:
        """Create an expandable content element for long messages.

        Args:
            message: The full message content

        Returns:
            A DOM element with expandable content
        """
        # Create preview (first ~500 chars or 10 lines)
        lines = message.split("\n")
        if len(lines) > 10:
            preview_text = "\n".join(lines[:10]) + "\n..."
        elif len(message) > 500:
            preview_text = message[:500] + "..."
        else:
            preview_text = message

        # Create container
        container = html.DIV(Class="chat-content expandable-content")

        # Create preview section
        preview = html.DIV(Class="content-preview")
        preview.innerHTML = f"<pre>{self._escape_html(preview_text)}</pre>"

        # Create full content section (hidden initially)
        full_content = html.DIV(Class="content-full", style={"display": "none"})
        full_content.innerHTML = f"<pre>{self._escape_html(message)}</pre>"

        # Create toggle button
        toggle_btn = html.BUTTON("Show more", Class="expand-toggle-btn")

        def toggle_content(event: Any) -> None:
            try:
                if full_content.style.display == "none":
                    preview.style.display = "none"
                    full_content.style.display = "block"
                    toggle_btn.text = "Show less"
                else:
                    preview.style.display = "block"
                    full_content.style.display = "none"
                    toggle_btn.text = "Show more"
            except Exception:
                pass

        toggle_btn.bind("click", toggle_content)

        container <= preview
        container <= full_content
        container <= toggle_btn

        return container

    def append_metrics_footer(self, container: Optional[Any], turn_metrics: Optional[Dict[str, Any]]) -> None:
        """Append the muted metrics footer (details in its tooltip) to an AI message container."""
        if container is None or not turn_metrics:
            return
        try:
            footer_text = format_metrics_footer(turn_metrics)
            if not footer_text:
                return
            footer = self._text_element(html.DIV, footer_text, "chat-metrics-footer")
            footer.attrs["title"] = format_metrics_details(turn_metrics)
            container <= footer
        except Exception as e:
            print(f"Error adding metrics footer: {e}")

    def _escape_html(self, text: str) -> str:
        """Escape HTML special characters.

        Args:
            text: Text to escape

        Returns:
            Escaped text safe for HTML
        """
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#x27;")
        )

    # ── Streaming container management ───────────────────────────

    def ensure_stream_element(self) -> None:
        """Create the streaming AI message element if it does not exist yet."""
        if self._stream_content_element is None:
            try:
                container = html.DIV(Class="chat-message normal")
                label = html.SPAN("AI: ", Class="chat-sender ai")
                content = html.DIV(Class="chat-content")
                content.text = ""
                container <= label
                container <= content
                self._chat_history_element() <= container
                self._stream_message_container = container
                self._stream_content_element = content
                # Initialize raw text storage for streaming content
                self._message_menu.set_raw_text(container, "")
                self._message_menu.attach(container, is_ai_message=True)
            except Exception as e:
                print(f"Error creating streaming element: {e}")

    def ensure_reasoning_element(self) -> None:
        """Create the reasoning dropdown element inside the AI message box."""
        if self._reasoning_element is None:
            try:
                container = html.DIV(Class="chat-message normal")
                label = html.SPAN("AI: ", Class="chat-sender ai")

                # Collapsible dropdown for reasoning
                details = html.DETAILS(Class="reasoning-dropdown")
                # Start collapsed by default (user can expand if curious)
                summary = html.SUMMARY("Thinking...", Class="reasoning-summary")
                reasoning_content = html.DIV(Class="reasoning-content")
                reasoning_content.text = ""
                details <= summary
                details <= reasoning_content

                # Content area for the actual response (hidden initially)
                response_content = html.DIV(Class="chat-content")
                response_content.text = ""

                container <= label
                container <= details
                container <= response_content
                self._chat_history_element() <= container

                self._reasoning_element = reasoning_content
                self._reasoning_details = details
                self._reasoning_summary = summary
                self._stream_message_container = container
                self._stream_content_element = response_content
                # Initialize raw text storage for reasoning responses
                self._message_menu.set_raw_text(container, "")
                self._message_menu.attach(container, is_ai_message=True)
            except Exception as e:
                print(f"Error creating reasoning element: {e}")

    # ── Streaming token handlers ─────────────────────────────────

    def on_stream_token(self, text: str) -> None:
        """Handle a streamed token: append to buffer and update the UI element."""
        try:
            # Reset timeout since we're receiving data (use normal timeout for response)
            if self._on_start_timeout is not None:
                self._on_start_timeout(False)

            # If we were in reasoning phase, collapse the reasoning dropdown
            if self._is_reasoning and self._reasoning_details is not None:
                try:
                    del self._reasoning_details.attrs["open"]
                except Exception:
                    try:
                        self._reasoning_details.attrs["open"] = False
                    except Exception:
                        pass
                self._is_reasoning = False

            # When continuing after tool calls, clear the buffer and start fresh
            # The AI will re-state any necessary context in its new response
            # This prevents duplication when AI restates previous confirmations
            if self._needs_continuation_separator:
                self._stream_buffer = ""
                self._needs_continuation_separator = False

            self._stream_buffer += text
            # Use reasoning element's response area if it exists, otherwise create normal element
            if self._stream_content_element is None and self._reasoning_element is None:
                self.ensure_stream_element()
            if self._stream_content_element is not None:
                self._stream_content_element.text = self._stream_buffer
            if self._stream_message_container is not None:
                self._message_menu.set_raw_text(self._stream_message_container, self._stream_buffer)
            self._scroll_to_bottom()
        except Exception as e:
            print(f"Error handling stream token: {e}")

    def on_stream_reasoning(self, text: str) -> None:
        """Handle a reasoning token: append to reasoning buffer and update UI."""
        try:
            # Use extended timeout for reasoning phase
            if self._on_start_timeout is not None:
                self._on_start_timeout(True)
            self._is_reasoning = True

            # The placeholder only stands in for text: not repeated, nor added after some
            if REASONING_PLACEHOLDER in text and self._reasoning_buffer.strip():
                return
            if self._reasoning_buffer.strip() == REASONING_PLACEHOLDER:
                self._reasoning_buffer = ""  # the real reasoning replaces it

            self._reasoning_buffer += text
            self.ensure_reasoning_element()
            if self._reasoning_element is not None:
                self._reasoning_element.text = self._reasoning_buffer
            self._scroll_to_bottom()
        except Exception as e:
            print(f"Error handling reasoning token: {e}")

    # ── Stream finalization ──────────────────────────────────────

    def finalize_stream(
        self,
        final_message: Optional[str] = None,
        turn_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Convert the streamed plain text to parsed markdown and render math.

        Args:
            final_message: Fallback text when nothing was streamed.
            turn_metrics: Optional turn summary shown as a metrics footer under the
                final message (see turn_metrics.py); defaults to ``pending_turn_metrics``.
        """
        if turn_metrics is None:
            turn_metrics = self._pending_turn_metrics
        final_container: Optional[Any] = None
        self._last_answer = None
        self.clear_progress()
        try:
            self._tool_call_log.finalize()

            # Prefer the accumulated buffer (contains all text across tool calls)
            # Only use final_message as fallback if buffer is empty
            text_to_render = self._stream_buffer if self._stream_buffer.strip() else (final_message or "")
            has_answer = bool(text_to_render.strip())
            # A container with a tool-call log stays also without an answer
            has_place = has_answer or bool(self._tool_call_log.entries and self._stream_message_container is not None)
            words = self._pending_words() if has_place else None
            self.transcript.record_assistant(text_to_render, self._tool_call_log.entries, words)

            # If we have reasoning content and actual text, create a combined element
            if self._reasoning_buffer and self._stream_message_container is not None:
                # Preserve raw source for copy actions
                self._message_menu.set_raw_text(self._stream_message_container, text_to_render)
                if text_to_render and self._stream_content_element is not None:
                    # Update the response content with parsed markdown
                    parsed_content = self.parse_markdown(text_to_render)
                    self._stream_content_element.innerHTML = parsed_content
                    self._stream_content_element.classList.add("markdown")

                    # Update summary to show elapsed time and ensure dropdown stays closed
                    if self._reasoning_summary is not None and self._request_start_time is not None:
                        try:
                            elapsed_ms = window.Date.now() - self._request_start_time
                            elapsed_seconds = int(elapsed_ms / 1000)
                            self._reasoning_summary.text = f"Thought for {elapsed_seconds} seconds"
                        except Exception:
                            pass

                    # Ensure dropdown is closed
                    if self._reasoning_details is not None:
                        try:
                            del self._reasoning_details.attrs["open"]
                        except Exception:
                            try:
                                self._reasoning_details.attrs["open"] = False
                            except Exception:
                                pass

                    self._render_math_and_scroll(self._stream_message_container)
                else:
                    # Reasoning but no text content - remove the empty container
                    self.remove_empty_container()
            elif text_to_render:
                if self._tool_call_log.element is not None and self._stream_message_container is not None:
                    # Tool call log exists — update the container in place to preserve the dropdown
                    self._message_menu.set_raw_text(self._stream_message_container, text_to_render)
                    if self._stream_content_element is not None:
                        parsed_content = self.parse_markdown(text_to_render)
                        self._stream_content_element.innerHTML = parsed_content
                        self._stream_content_element.classList.add("markdown")
                    self._render_math_and_scroll(self._stream_message_container)
                else:
                    # No reasoning or tool log, use standard finalization
                    final_element = self.create_message_element("AI", text_to_render)
                    final_container = final_element

                    history = self._chat_history_element()
                    if self._stream_message_container is not None:
                        try:
                            history.replaceChild(final_element, self._stream_message_container)
                        except Exception:
                            history <= final_element
                    else:
                        history <= final_element

                    self._render_math_and_scroll(final_element)
            else:
                # No text content at all - remove any empty container
                self.remove_empty_container()

            # The streaming container stays in place unless it was replaced or removed above.
            if final_container is None:
                final_container = self._stream_message_container
            if has_place and final_container is not None:
                self._append_explanation(final_container)
                self._last_answer = final_container if has_answer else None
            self.append_metrics_footer(final_container, turn_metrics)
        except Exception as e:
            print(f"Error finalizing stream message: {e}")
        finally:
            self._stream_buffer = ""
            self._stream_content_element = None
            self._stream_message_container = None
            self._reasoning_buffer = ""
            self._reasoning_element = None
            self._reasoning_details = None
            self._reasoning_summary = None
            self._is_reasoning = False
            self._request_start_time = None
            self._pending_turn_metrics = None
            self._tool_call_log.reset()

    def remove_empty_container(self) -> None:
        """Remove the current response container if it has no actual text content.

        This cleans up "Thinking..." boxes when the AI only performs tool calls
        without providing a text response. Never removes a container with actual text.
        """
        try:
            # Check if there's actual text content in buffer or visible in the element
            has_buffer_text = bool(self._stream_buffer.strip())
            has_element_text = False
            if self._stream_content_element is not None:
                try:
                    element_text = self._stream_content_element.text or self._stream_content_element.innerHTML or ""
                    has_element_text = bool(element_text.strip())
                except Exception:
                    pass
            has_tool_call_log = bool(self._tool_call_log.entries)

            # Only remove if there's NO actual text content anywhere and no tool call log
            if (
                self._stream_message_container is not None
                and not has_buffer_text
                and not has_element_text
                and not has_tool_call_log
            ):
                history = self._chat_history_element()
                try:
                    history.removeChild(self._stream_message_container)
                except Exception:
                    pass
                # Reset state
                self._stream_message_container = None
                self._stream_content_element = None
                self._reasoning_element = None
                self._reasoning_details = None
                self._reasoning_summary = None
                self._reasoning_buffer = ""
                self._is_reasoning = False
                self._tool_call_log.reset()
                # Don't reset _request_start_time here - we want to keep timing across tool calls
        except Exception as e:
            print(f"Error removing empty container: {e}")

    # ── Saved chat restore ───────────────────────────────────────

    def clear_chat(self) -> None:
        """Remove every chat message and forget the transcript (a new conversation)."""
        self.reset_streaming_state()
        self.transcript.clear()
        history = self._chat_history_element()
        self._forget_chat_math(history)
        history.clear()

    def restore_transcript(self, chat_state: Any) -> int:
        """Replace the chat with a saved transcript and return how many messages it shows.

        Anything that is not a saved chat (``None`` for a workspace saved without
        one) leaves the chat empty. Images were not saved: a note stands in for them.
        """
        self.reset_streaming_state()
        self.transcript.load_state(chat_state)
        history = self._chat_history_element()
        self._forget_chat_math(history)
        history.clear()
        if self.transcript.truncated:
            history <= self._create_restored_note(self._omitted_messages_text(self.transcript.truncated))
        messages = self.transcript.messages
        for message in messages:
            history <= self._create_restored_message_element(message)
        self._render_math_and_scroll()
        return len(messages)

    def _scroll_to_bottom(self) -> None:
        history = self._chat_history_element()
        history.scrollTop = history.scrollHeight

    def _scroll_to_bottom_unless_scrolled_up(self, top: float) -> None:
        """Scroll to the end if the chat is still at or below ``top``.

        Runs from a promise callback, where an error would go unhandled. A chat that
        got shorter (typeset TeX is often shorter than its source) may have been pulled
        above ``top``; it is then at the end already.
        """
        try:
            history = self._chat_history_element()
            at_end = history.scrollHeight - history.scrollTop - history.clientHeight <= 2
            if history.scrollTop >= top - 2 or at_end:
                self._scroll_to_bottom()
        except Exception:
            pass

    def _chat_history_element(self) -> Any:
        """Return the chat history container (tests substitute a detached element)."""
        return document["chat-history"]

    def _create_restored_message_element(self, message: Dict[str, Any]) -> Any:
        is_user = message.get("role") == "user"
        element = self.create_message_element("User" if is_user else "AI", message.get("text", ""))
        images = message.get("images", 0)
        if images:
            element <= self._create_restored_note(self._images_not_saved_text(images))
        tools = message.get("tools")
        if tools:
            self._insert_restored_tool_log(element, tools)
        explanation = message.get("explanation")
        if explanation:
            element <= create_explanation_entry(explanation)
        return element

    def _insert_restored_tool_log(self, element: Any, tools: list[Dict[str, Any]]) -> None:
        """Add a collapsed tool-call log before the message text, as a live turn shows it."""
        details = html.DETAILS(Class="tool-call-log-dropdown")
        details <= self._text_element(html.SUMMARY, self._tool_log_summary_text(tools), "tool-call-log-summary")
        content = html.DIV(Class="tool-call-log-content")
        for tool in tools:
            args = tool.get("args", "")
            content <= self._tool_call_log.create_entry_element(
                {"name": tool.get("name", ""), "args_display": args, "args_full": args, "is_error": tool.get("error")}
            )
        details <= content
        content_element = self._find_child_with_class(element, "chat-content")
        if content_element is not None:
            element.insertBefore(details, content_element)
        else:
            element <= details

    @staticmethod
    def _find_child_with_class(parent: Any, class_name: str) -> Optional[Any]:
        for child in parent.children:
            try:
                if child.classList.contains(class_name):
                    return child
            except Exception:
                continue
        return None

    def _create_restored_note(self, text: str) -> Any:
        return self._text_element(html.DIV, text, "chat-restored-note")

    @staticmethod
    def _tool_log_summary_text(tools: list[Dict[str, Any]]) -> str:
        count = len(tools)
        label = f"Used {count} tool" if count == 1 else f"Used {count} tools"
        failed = sum(1 for tool in tools if tool.get("error"))
        return f"{label} ({failed} failed)" if failed else label

    @staticmethod
    def _images_not_saved_text(count: int) -> str:
        noun = "image" if count == 1 else "images"
        return f"{count} attached {noun} (not saved with the workspace)"

    @staticmethod
    def _omitted_messages_text(count: int) -> str:
        noun = "message was" if count == 1 else "messages were"
        return f"{count} earlier {noun} not saved with the workspace."

    # ── State reset ──────────────────────────────────────────────

    def reset_streaming_state(self) -> None:
        """Reset all streaming state for a new conversation turn."""
        self._stream_buffer = ""
        self._stream_content_element = None
        self._stream_message_container = None
        self._reasoning_buffer = ""
        self._reasoning_element = None
        self._reasoning_details = None
        self._reasoning_summary = None
        self._is_reasoning = False
        self._needs_continuation_separator = False
        self._pending_turn_metrics = None
        self._pending_explanation = None
        self._progress_line = None
        self._last_answer = None
        self._tool_call_log.reset()
