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

PROMPT_VERSION = "v1"
OPTIONS = ("left", "right", "front", "back")
ANSWER_PREFIX = "Answer:"
FINAL_PREFIX = "\nFinal answer:"

_BASE = "Context: {context}\nQuestion: {question}\n"
_CHOICES = "The answer must be one of: left, right, front, back."

USER_TEMPLATES = {
    "standard": _BASE + _CHOICES + " Reply with that one word only.",
    "chain_of_thought": _BASE + _CHOICES + " Think step by step, then give the final answer.",
    "viewpoint_first": (
        _BASE + _CHOICES + " Before answering, first state from whose perspective the spatial "
        "relation in the context is described (the camera/observer's, or the {obj2}'s own), and "
        "whether that is a relative or an intrinsic frame of reference. Then answer the question."
    ),
}

REASONING_VARIANTS = {"chain_of_thought", "viewpoint_first"}


def user_message(variant: str, context: str, question: str, obj2: str) -> str:
    if variant not in USER_TEMPLATES:
        raise KeyError(f"unknown prompt variant {variant!r}; choose from {list(USER_TEMPLATES)}")
    return USER_TEMPLATES[variant].format(context=context, question=question, obj2=obj2)


def stated_frame(text: str) -> str:
    """First frame word the model states in its reasoning ('relative', 'intrinsic' or 'none')."""
    m = re.search(r"\b(relative|intrinsic)\b", text.lower())
    return m.group(1) if m else "none"
