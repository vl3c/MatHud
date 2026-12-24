"""What the chat keeps of an explanation: its title with the sentences folded under it, and Replay."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from browser import html


def explanation_words(explanation: Any) -> Dict[str, Any]:
    """The part of an explanation that is saved with the chat."""
    return {"title": explanation.title, "steps": [step.say for step in explanation.steps]}


def create_explanation_entry(words: Dict[str, Any], on_replay: Optional[Callable[[], None]] = None) -> Any:
    """Build the entry for ``explanation_words``; without ``on_replay`` it is only text, as in a loaded chat."""
    entry = html.DIV(Class="chat-explanation")
    details = html.DETAILS()
    summary = html.SUMMARY()
    count = len(words["steps"])
    summary.text = f"Explanation: {words['title']} ({count} step{'s' if count != 1 else ''})"
    details <= summary
    steps = html.OL()
    for sentence in words["steps"]:
        item = html.LI()
        item.text = sentence
        steps <= item
    details <= steps
    entry <= details
    if on_replay is not None:
        button = html.BUTTON("Replay", type="button", title="Show it on the canvas again", Class="chat-action")
        button.bind("click", lambda _event: on_replay())
        entry <= button
    return entry


def copied_text(words: Dict[str, Any]) -> str:
    """The entry as plain text, for the copy button of a message that holds nothing else."""
    lines = [f"{number}. {sentence}" for number, sentence in enumerate(words["steps"], 1)]
    return "\n".join([f"Explanation: {words['title']}", *lines])
