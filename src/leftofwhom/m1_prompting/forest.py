"""FoREST loader (M1).

TODO: read the actual FoREST dataset card / repo (Premsri and Kordjamshidi, EMNLP 2025) and map
its real field names onto `ForestItem`. Do not guess field names; record the source and version in
data/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ForestItem:
    item_id: str
    context: str          # scene description
    question: str
    gold: str             # gold answer
    frame: str            # one of common.labels.FRAMES
    object_type: str      # one of common.labels.OBJECT_TYPES
    split: str = ""


def load_forest(split: str, subset_size: int | None = None) -> list[ForestItem]:
    raise NotImplementedError("Map real FoREST fields here after checking the dataset card.")
