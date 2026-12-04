"""Held-out spatial and general QA items for measuring steering side effects."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ..m1_prompting import prompts as P
from ..m1_prompting.forest import load_forest

ARC_OPTIONS = ("A", "B", "C", "D")
_NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D"}


@dataclass(frozen=True)
class SideEffectItem:
    item_id: str
    source: str
    split: str
    prompt_user: str
    options: tuple[str, ...]
    gold: str
    object_type: str
    frame: str


def build_spatial_nofront_items(
    split: str,
    max_items: int,
    seed: int,
) -> list[SideEffectItem]:
    """Sample FoREST items whose relatum has no intrinsic front."""
    items = [
        it
        for it in load_forest(split)
        if it.object_type == "without_intrinsic_front"
    ]
    if max_items < len(items):
        items = random.Random(seed).sample(items, max_items)
    return [
        SideEffectItem(
            item_id=it.item_id,
            source="spatial_nofront",
            split=split,
            prompt_user=P.user_message("standard", it.context, it.question, it.obj2),
            options=P.OPTIONS,
            gold="|".join(it.gold_answers),
            object_type=it.object_type,
            frame=it.frame,
        )
        for it in items
    ]


def _format_arc_prompt(question: str, labels: Sequence[str], texts: Sequence[str]) -> str:
    lines = [f"Question: {question}"]
    for lab, txt in zip(labels, texts):
        lines.append(f"{lab}. {txt}")
    lines.append("The answer must be one of: A, B, C, D. Reply with that one letter only.")
    return "\n".join(lines)


def build_general_qa_items(
    split: str,
    max_items: int,
    seed: int,
    dataset_name: str = "allenai/ai2_arc",
    config_name: str = "ARC-Easy",
) -> list[SideEffectItem]:
    """Sample 4-way multiple-choice items from ARC-Easy."""
    from datasets import load_dataset

    hf_split = "validation" if split == "dev" else split
    ds = load_dataset(dataset_name, config_name, split=hf_split)
    candidates: list[SideEffectItem] = []
    for row in ds:
        raw_labels = [_NUM_TO_LETTER.get(str(l), str(l)) for l in row["choices"]["label"]]
        raw_texts = row["choices"]["text"]
        ans = _NUM_TO_LETTER.get(str(row["answerKey"]), str(row["answerKey"]))
        if tuple(raw_labels) != ARC_OPTIONS or ans not in ARC_OPTIONS:
            continue
        candidates.append(
            SideEffectItem(
                item_id=f"arc_{split}_{row['id']}",
                source="general_qa",
                split=split,
                prompt_user=_format_arc_prompt(row["question"], raw_labels, raw_texts),
                options=ARC_OPTIONS,
                gold=ans,
                object_type="none",
                frame="none",
            )
        )
    if max_items < len(candidates):
        candidates = random.Random(seed).sample(candidates, max_items)
    return candidates


def build_side_effect_set(
    split: str,
    n_spatial: int,
    n_general: int,
    seed: int,
    dataset_name: str = "allenai/ai2_arc",
    config_name: str = "ARC-Easy",
) -> list[SideEffectItem]:
    """Build combined spatial and general QA items for one split."""
    spatial = build_spatial_nofront_items(split, n_spatial, seed)
    general = build_general_qa_items(
        split, n_general, seed, dataset_name=dataset_name, config_name=config_name
    )
    return spatial + general


def save_side_effects(items: Sequence[SideEffectItem], path: str | Path) -> Path:
    """Write side-effect items to JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it)) + "\n")
    return out


def load_side_effects(path: str | Path) -> list[SideEffectItem]:
    """Read side-effect items from JSONL."""
    items: list[SideEffectItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            d["options"] = tuple(d["options"])
            items.append(SideEffectItem(**d))
    return items
