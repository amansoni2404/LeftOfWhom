"""Prompt variants (M1), layered on the shared base template in configs/shared.yaml.

The wording below is a DRAFT placeholder; finalize it, then commit it and never change it silently
between runs (results record `prompt_variant`).
"""

from __future__ import annotations

VARIANTS = {
    "standard": "{context}\n\nQuestion: {question}\nAnswer:",
    "chain_of_thought": "{context}\n\nQuestion: {question}\nLet's think step by step.",
    "viewpoint_first": (
        "{context}\n\nQuestion: {question}\n"
        "First state whose viewpoint and which frame of reference (relative, intrinsic or absolute) "
        "you are using, then give the answer."
    ),
}


def build_prompt(variant: str, context: str, question: str) -> str:
    if variant not in VARIANTS:
        raise KeyError(f"unknown prompt variant {variant!r}; choose from {list(VARIANTS)}")
    return VARIANTS[variant].format(context=context, question=question)
