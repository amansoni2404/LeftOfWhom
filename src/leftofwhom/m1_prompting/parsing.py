"""Parse a short free-text answer into left/right/front/back (M1 free-text check)."""

from __future__ import annotations

import re

UNPARSED = "unparsed"
_SYNONYM = {"behind": "back"}


def parse_free_text(text: str) -> str:
    """The single direction word in `text`; UNPARSED if there is none or several different ones.

    Case-insensitive; "behind" counts as "back". Deliberately strict: no guessing between words.
    """
    words = re.findall(r"\b(left|right|front|back|behind)\b", text.lower())
    found = {_SYNONYM.get(w, w) for w in words}
    return found.pop() if len(found) == 1 else UNPARSED
