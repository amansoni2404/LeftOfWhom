"""Prompt variants (M2). Same three variants as M1; the answer is yes/no, as in COMFORT.

`PROMPT_VERSION` goes into every run's metadata. Bump it whenever any wording changes.
"""

from __future__ import annotations

import re

PROMPT_VERSION = "v1"
ANSWER_PREFIX = "Answer:"
FINAL_PREFIX = "\nFinal answer:"
REASONING_VARIANTS = {"chain_of_thought", "viewpoint_first"}
VARIANTS = ("standard", "chain_of_thought", "viewpoint_first")

_CHOICES = "The answer must be Yes or No."
_TAIL = {
    "standard": _CHOICES + " Reply with that one word only.",
    "chain_of_thought": _CHOICES + " Think step by step, then give the final answer.",
    "viewpoint_first": (
        _CHOICES + " Before answering, decide from whose viewpoint the spatial relation in the question "
        "should be judged: {who}. Start your reply with exactly one line, {lines}. Then reason about the "
        "question from that viewpoint and answer it."
    ),
}


def _viewpoint_options(obj2: str, has_front: bool) -> tuple[str, str]:
    if has_front:
        who = (f"the camera's (the observer looking at the scene), the woman's, or the {obj2}'s own "
               f"(based on the direction the {obj2} is facing)")
        names = ["camera", "woman", obj2]
    else:
        who = f"the camera's (the observer looking at the scene) or the {obj2}'s own"
        names = ["camera", obj2]
    quoted = [f'"Viewpoint: {n}"' for n in names]
    return who, "either " + ", ".join(quoted[:-1]) + " or " + quoted[-1]


def user_message(variant: str, question: str, obj2: str, has_front: bool, description: str | None = None) -> str:
    """`description` is given only in the two text modes; image and blind modes pass None."""
    tail = _TAIL[variant]
    if variant == "viewpoint_first":
        who, lines = _viewpoint_options(obj2, has_front)
        tail = tail.format(who=who, lines=lines)
    scene = f"Scene: {description}\n" if description else ""
    return f"{scene}Question: {question}\n{tail}"


def stated_viewpoint(text: str, obj2: str) -> str:
    """camera | addressee | reference | none, from the declared "Viewpoint: ..." line only."""
    m = re.search(r"viewpoint\s*:\s*[\"'*]*\s*(?:the\s+)?([a-z][a-z ]*)", text.lower())
    if not m:
        return "none"
    who = m.group(1).strip()
    if who.startswith(("camera", "observer")):
        return "camera"
    if who.startswith("woman"):
        return "addressee"
    if who.startswith(obj2.lower()):
        return "reference"
    return "none"


def final_yes_no(text: str) -> str:
    """The model's own written verdict in a reasoning output, or "unparsed". Used only as a validity check."""
    m = re.findall(r"(?:final answer|answer)\W*(?:is\W*)?\b(yes|no)\b", text.lower())
    if m:
        return m[-1]
    m = re.search(r"\b(yes|no)\W*$", text.lower())
    return m.group(1) if m else "unparsed"
