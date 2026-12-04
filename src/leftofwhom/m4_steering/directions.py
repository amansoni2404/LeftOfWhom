"""Difference-of-means steering directions from FoREST hidden states."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..m1_prompting import prompts as P
from ..m1_prompting.forest import ForestItem

FRAMES = ("relative", "intrinsic")


def decoder_layers(model):
    """Return the transformer decoder block list."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("could not locate transformer decoder layers on model")


def eligible_direction_items(items: Sequence[ForestItem]) -> list[ForestItem]:
    """Keep clear FoREST items whose relatum has an intrinsic front."""
    return [
        it
        for it in items
        if it.object_type == "with_intrinsic_front" and it.frame in FRAMES
    ]


def _encode_standard(llm, items: Sequence[ForestItem]) -> list[list[int]]:
    return [
        llm._encode(
            llm.format_chat(
                P.user_message("standard", it.context, it.question, it.obj2),
                P.ANSWER_PREFIX,
            )
        )
        for it in items
    ]


def extract_diff_means(
    llm,
    items: Sequence[ForestItem],
    batch_size: int = 32,
) -> dict[str, np.ndarray | int]:
    """Compute per-layer intrinsic-minus-relative mean hidden states at the answer token."""
    import torch

    filtered = eligible_direction_items(items)
    if not filtered:
        raise ValueError("no eligible items for direction extraction")

    enc_ids = _encode_standard(llm, filtered)
    order = sorted(range(len(filtered)), key=lambda i: len(enc_ids[i]))

    pad_id = llm.tok.pad_token_id
    dev = llm.model.device

    sum_int: np.ndarray | None = None
    sum_rel: np.ndarray | None = None
    norm_sum: np.ndarray | None = None
    n_int = 0
    n_rel = 0

    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        seqs = [enc_ids[i] for i in batch_idx]
        width = max(len(s) for s in seqs)
        n = len(seqs)

        ids = torch.full((n, width), pad_id, dtype=torch.long)
        mask = torch.zeros((n, width), dtype=torch.long)
        for row_i, s in enumerate(seqs):
            ids[row_i, width - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[row_i, width - len(s) :] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)

        with torch.no_grad():
            out = llm.model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                position_ids=pos.to(dev),
                output_hidden_states=True,
                use_cache=False,
            )

        layer_states = torch.stack(
            [h[:, -1, :].detach().cpu().to(torch.float64) for h in out.hidden_states[1:]],
            dim=1,
        ).numpy()

        if sum_int is None:
            _, n_layers, hidden = layer_states.shape
            sum_int = np.zeros((n_layers, hidden), dtype=np.float64)
            sum_rel = np.zeros((n_layers, hidden), dtype=np.float64)
            norm_sum = np.zeros(n_layers, dtype=np.float64)

        is_int = np.array([filtered[i].frame == "intrinsic" for i in batch_idx], dtype=bool)
        if is_int.any():
            sum_int += layer_states[is_int].sum(axis=0)
            n_int += int(is_int.sum())
        if (~is_int).any():
            sum_rel += layer_states[~is_int].sum(axis=0)
            n_rel += int((~is_int).sum())
        norm_sum += np.linalg.norm(layer_states, axis=-1).sum(axis=0)

    if n_int == 0 or n_rel == 0:
        raise ValueError(f"need both frames, got intrinsic={n_int}, relative={n_rel}")

    mean_int = (sum_int / n_int).astype(np.float32)
    mean_rel = (sum_rel / n_rel).astype(np.float32)
    diff_means = (mean_int - mean_rel).astype(np.float32)
    diff_norms = np.linalg.norm(diff_means, axis=-1).astype(np.float32)
    act_norms = (norm_sum / (n_int + n_rel)).astype(np.float32)

    return {
        "layers": np.arange(diff_means.shape[0], dtype=np.int32),
        "diff_means": diff_means,
        "mean_intrinsic": mean_int,
        "mean_relative": mean_rel,
        "diff_norms": diff_norms,
        "activation_norms": act_norms,
        "n_intrinsic": np.int32(n_int),
        "n_relative": np.int32(n_rel),
    }


def save_directions(path: str | Path, data: dict[str, np.ndarray | int]) -> Path:
    """Save computed steering directions to an npz file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        layers=data["layers"],
        diff_means=data["diff_means"],
        mean_intrinsic=data["mean_intrinsic"],
        mean_relative=data["mean_relative"],
        diff_norms=data["diff_norms"],
        activation_norms=data["activation_norms"],
        n_intrinsic=data["n_intrinsic"],
        n_relative=data["n_relative"],
        label_1="intrinsic",
        label_0="relative",
    )
    return out


def load_directions(path: str | Path) -> dict[str, np.ndarray]:
    """Load steering directions saved by save_directions."""
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def direction_vector(
    directions: dict[str, np.ndarray],
    layer: int,
    normalize: bool = False,
) -> np.ndarray:
    """Return the steering vector at `layer`, optionally scaled to unit L2 norm."""
    vec = directions["diff_means"][layer].astype(np.float32)
    if normalize:
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
    return vec
