"""Keeps code and formulas out of the way while the rest of a message is read as markdown.

Code blocks, inline code and LaTeX are turned into their final HTML first and replaced by
placeholders, so no star, underscore or pipe in them is taken for formatting.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

_FENCE = "```"
# Private-use characters, which no message contains
_OPEN, _CLOSE = "\ue000", "\ue001"

# Where a span starts and ends in the text, and its HTML
Span = Tuple[int, int, str]


def _display_math(content: str) -> str:
    return f'<div class="math-block">$${content}$$</div>'


def _bracket_math(content: str) -> str:
    return _display_math(content.strip())


def _inline_math(content: str) -> str:
    return f'<span class="math-inline">\\({content}\\)</span>'


_MATH_SPANS: Tuple[Tuple[str, str, Callable[[str], str]], ...] = (
    ("$$", "$$", _display_math),
    ("\\[", "\\]", _bracket_math),
    ("\\(", "\\)", _inline_math),
)


class ProtectedSpans:
    """The finished pieces of one message, and the placeholders that stand for them."""

    def __init__(self) -> None:
        self._pieces: List[str] = []

    def protect(self, text: str) -> str:
        """``text`` (already HTML-escaped) with a placeholder for each code block, code span and formula."""
        return self._protect_spans(self._protect_code_blocks(text))

    def restore(self, html: str) -> str:
        """Put the pieces back; the last first, since a formula can enclose an earlier code block."""
        for number in range(len(self._pieces) - 1, -1, -1):
            html = html.replace(f"{_OPEN}{number}{_CLOSE}", self._pieces[number])
        return html

    @staticmethod
    def has_placeholder(text: str) -> bool:
        return _OPEN in text or _CLOSE in text

    def _placeholder(self, piece: str) -> str:
        self._pieces.append(piece)
        return f"{_OPEN}{len(self._pieces) - 1}{_CLOSE}"

    def _protect_code_blocks(self, text: str) -> str:
        """A block without a closing fence (an answer cut off, or still streaming) runs to the end."""
        kept: List[str] = []
        block: List[str] = []
        in_block = False
        for line in text.split("\n"):
            if not in_block and not _opens_code_block(line):
                kept.append(line)
            elif not in_block:
                in_block, block = True, []
            elif line.strip().startswith(_FENCE):
                in_block = False
                kept.append(self._code_block(block))
            else:
                block.append(line)
        if in_block:
            kept.append(self._code_block(block))
        return "\n".join(kept)

    def _code_block(self, lines: List[str]) -> str:
        return self._placeholder("<pre><code>" + "\n".join(lines) + "</code></pre>")

    def _protect_spans(self, text: str) -> str:
        """Replace code spans and formulas from the left; one inside another belongs to the outer one."""
        done: List[str] = []
        position = 0
        while True:
            span = _next_span(text, position)
            if span is None:
                done.append(text[position:])
                return "".join(done)
            start, end, html = span
            done.append(text[position:start])
            done.append(self._placeholder(html))
            position = end


def _opens_code_block(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(_FENCE) and _FENCE not in stripped[len(_FENCE) :]


def _next_span(text: str, position: int) -> Optional[Span]:
    """The first complete code span or formula from ``position`` on."""
    spans = [_next_code_span(text, position)]
    spans += [_next_math_span(text, position, *kind) for kind in _MATH_SPANS]
    found = [span for span in spans if span is not None]
    return min(found, key=lambda span: span[0]) if found else None


def _next_code_span(text: str, position: int) -> Optional[Span]:
    """A code span stays on one line and ends with as many backticks as it starts with."""
    start = text.find("`", position)
    while start != -1:
        inside = start
        while text[inside : inside + 1] == "`":
            inside += 1
        ticks = text[start:inside]
        end = text.find(ticks, inside)
        if end != -1 and "\n" not in text[inside:end]:
            return start, end + len(ticks), f"<code>{text[inside:end]}</code>"
        start = text.find("`", inside)
    return None


def _next_math_span(
    text: str, position: int, opening: str, closing: str, to_html: Callable[[str], str]
) -> Optional[Span]:
    start = text.find(opening, position)
    end = text.find(closing, start + len(opening)) if start != -1 else -1
    if end == -1:
        return None
    return start, end + len(closing), to_html(text[start + len(opening) : end])
