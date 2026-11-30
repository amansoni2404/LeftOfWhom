"""Prompt variants (M1).

Freeze the wording before the final runs; every result row records `prompt_variant`, and
`PROMPT_VERSION` goes into the run metadata. Bump it whenever any wording changes.

- standard:         answer directly.
- chain_of_thought: reason step by step, then answer.
- viewpoint_first:  first state whose perspective the context's relation is described from and
                    which frame that is, then answer (project definition, PROJECT_CONTEXT.md sec. 6).

For every variant the final answer is read by forced-choice scoring after ANSWER_PREFIX
(see models.TextLLM.score_options).
"""

from __future__ import annotations

import re

# v1 -> v2 (Nov 30, after the 50-item dev check on Qwen): viewpoint_first no longer asks for the
# words "relative"/"intrinsic" (models used them loosely, e.g. "the car's own frame, which is a
# relative frame") and instead asks for a fixed "Perspective: ..." first line. Other variants unchanged.
PROMPT_VERSION = "v2"
OPTIONS = ("left", "right", "front", "back")
ANSWER_PREFIX = "Answer:"
FINAL_PREFIX = "\nFinal answer:"

_BASE = "Context: {context}\nQuestion: {question}\n"
_CHOICES = "The answer must be one of: left, right, front, back."

USER_TEMPLATES = {
    "standard": _BASE + _CHOICES + " Reply with that one word only.",
    "chain_of_thought": _BASE + _CHOICES + " Think step by step, then give the final answer.",
    "viewpoint_first": (
        _BASE + _CHOICES + " Before answering, decide from whose viewpoint the spatial relation "
        "in the context is described: the camera's (the observer looking at the scene) or the "
        "{obj2}'s own (based on the direction the {obj2} is facing). Start your reply with exactly "
        "one line, either \"Perspective: camera\" or \"Perspective: {obj2}\". Then reason about the "
        "question and answer it."
    ),
}

REASONING_VARIANTS = {"chain_of_thought", "viewpoint_first"}


def user_message(variant: str, context: str, question: str, obj2: str) -> str:
    if variant not in USER_TEMPLATES:
        raise KeyError(f"unknown prompt variant {variant!r}; choose from {list(USER_TEMPLATES)}")
    return USER_TEMPLATES[variant].format(context=context, question=question, obj2=obj2)


def stated_frame(text: str, obj2: str) -> str:
    """Frame the model commits to in its "Perspective: ..." line.

    camera/observer -> 'relative'; the relatum (obj2) -> 'intrinsic'; otherwise 'none'.
    Only the declared line is parsed, never free-text uses of the words "relative"/"intrinsic".
    """
    m = re.search(r"perspective\s*:\s*\**\s*(?:the\s+)?([a-z][a-z ]*)", text.lower())
    if not m:
        return "none"
    who = m.group(1).strip()
    if who.startswith(("camera", "observer")):
        return "relative"
    if who.startswith(obj2.lower()):
        return "intrinsic"
    return "none"
