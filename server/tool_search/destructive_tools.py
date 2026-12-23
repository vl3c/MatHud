"""Tools that delete, clear or reset, and the words that ask for them."""

from __future__ import annotations

import re
from typing import List

# Destructive tools (delete_*/clear_*/reset_*) rank below every other match unless
# the query contains one of these words.
DESTRUCTIVE_TOOL_PREFIXES = ("delete_", "clear_", "reset_")
DESTRUCTIVE_QUERY_WORDS = frozenset(
    {"delete", "remove", "erase", "clear", "reset", "wipe", "rid", "destroy", "clean", "fresh"}
)
# Inflected destructive verbs ("deletes", "deleting", "erased", "clearing", ...) are
# folded to their base form before scoring so they count like the plain verb.
_DESTRUCTIVE_INFLECTION_RE = re.compile(
    r"^(?:(delet|remov|eras|wip)(?:es|ed|ing)"
    r"|(clear|reset|destroy)(?:s|ed|ing|ting)"
    r"|(drop)(?:s|ped|ping)?)$"
)
# "drop" means delete, except in "drop a perpendicular/altitude".
_DROP_CONSTRUCTION_WORDS = frozenset({"perpendicular", "altitude", "height", "normal", "foot"})


def fold_destructive_verbs(tokens: List[str]) -> List[str]:
    """Map inflected destructive verbs to their base form ("deleting" -> "delete")."""
    token_set = set(tokens)
    folded: List[str] = []
    for token in tokens:
        match = _DESTRUCTIVE_INFLECTION_RE.match(token)
        if match is None:
            folded.append(token)
        elif match.group(1):
            folded.append(match.group(1) + "e")
        elif match.group(2):
            folded.append(match.group(2))
        elif token_set & _DROP_CONSTRUCTION_WORDS:
            folded.append(token)
        else:
            folded.append("delete")
    return folded
