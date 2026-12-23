"""A tool search's text, read once for all scoring steps."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import FrozenSet, List, Tuple

from server.retired_tools import RETIRED_DELETE_TOOLS
from server.tool_search.destructive_tools import fold_destructive_verbs

_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i", "if", "in"}
    | {"is", "it", "me", "of", "on", "or", "please", "the", "to", "up", "with", "you"}
)

# "delete_circle", a tool that delete_object replaced, asks to delete a circle
_RETIRED_TOOL_RE = re.compile(rf"\b(?:{'|'.join(RETIRED_DELETE_TOOLS)})\b")
# "take away the circle"; "take away 3 from 8" subtracts
_TAKE_AWAY_RE = re.compile(r"\btake\s+away\b(?!\s+[\d-])")


def _as_words(name: re.Match[str]) -> str:
    return name.group().replace("_", " ")


def tokenize(text: str) -> List[str]:
    """The lowercase words of a text, without stopwords and single letters."""
    # "limaçon" is one word, as "limacon"
    lower = _TAKE_AWAY_RE.sub("remove", _RETIRED_TOOL_RE.sub(_as_words, text.lower().replace("ç", "c")))
    tokens = re.findall(r"[a-z0-9_]+", lower)
    return [token for token in tokens if token not in _STOPWORDS and len(token) > 1]


@dataclass(frozen=True)
class SearchQuery:
    """What a search asks for: the text as typed, in lowercase, and its words."""

    raw: str
    lower: str
    tokens: Tuple[str, ...]
    words: FrozenSet[str]

    @classmethod
    def parse(cls, text: str) -> SearchQuery:
        """Split a text into words, with destructive verbs in their base form."""
        tokens = tuple(fold_destructive_verbs(tokenize(text)))
        return cls(raw=text, lower=text.lower(), tokens=tokens, words=frozenset(tokens))
