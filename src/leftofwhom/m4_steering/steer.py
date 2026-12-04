"""Hook-based residual-stream steering and evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ..m1_prompting import prompts as P
from ..m1_prompting.forest import ForestItem
from .directions import decoder_layers
from .side_effects import SideEffectItem


class SteeringHook:
    """Context manager adding alpha * direction to a decoder layer output."""

    def __init__(
        self,
        model,
        layer_idx: int,
        direction: np.ndarray,
        alphas: Sequence[float] | float,
        position_mode: str = "answer",
        target_positions: Sequence[int] | None = None,
    ):
        self.model = model
        self.layer_idx = layer_idx
        self.direction = direction
        self.alphas = alphas
        self.position_mode = position_mode
        self.target_positions = target_positions
        self._handle = None

    def _hook(self, _module, _inputs, output):
        import torch

        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output

        if isinstance(self.alphas, (int, float)):
            if float(self.alphas) == 0.0:
                return output
            alpha_t = torch.full((h.shape[0], 1), float(self.alphas), device=h.device, dtype=h.dtype)
        else:
            alpha_t = torch.tensor(list(self.alphas), device=h.device, dtype=h.dtype).unsqueeze(1)
            if torch.all(alpha_t == 0):
                return output

        vec = torch.as_tensor(self.direction, device=h.device, dtype=h.dtype).unsqueeze(0)
        delta = alpha_t * vec

        if self.position_mode == "all":
            h_new = h + delta.unsqueeze(1)
        elif self.position_mode == "answer":
            h_new = h.clone()
            if self.target_positions is None:
                h_new[:, -1, :] = h_new[:, -1, :] + delta
            else:
                rows = torch.arange(h.shape[0], device=h.device)
                pos = torch.tensor(list(self.target_positions), device=h.device, dtype=torch.long)
                h_new[rows, pos, :] = h_new[rows, pos, :] + delta
        else:
            raise ValueError(f"unknown position_mode: {self.position_mode!r}")

        if is_tuple:
            return (h_new,) + output[1:]
        return h_new

    def __enter__(self):
        layers = decoder_layers(self.model)
        self._handle = layers[self.layer_idx].register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _score_single_token_batch(
    llm,
    prefix_ids: list[list[int]],
    option_ids: list[list[list[int]]],
    layer_idx: int | None,
    direction: np.ndarray | None,
    alphas: Sequence[float] | float,
    position_mode: str,
) -> list[list[float]]:
    import torch

    n = len(prefix_ids)
    width = max(len(p) for p in prefix_ids)
    pad_id = llm.tok.pad_token_id
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    for i, p in enumerate(prefix_ids):
        ids[i, width - len(p) :] = torch.tensor(p, dtype=torch.long)
        mask[i, width - len(p) :] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    dev = llm.model.device

    use_hook = layer_idx is not None and direction is not None
    if use_hook:
        ctx = SteeringHook(
            llm.model,
            layer_idx,
            direction,
            alphas,
            position_mode=position_mode,
            target_positions=None,
        )
        with ctx, torch.no_grad():
            logits = llm.model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                position_ids=pos.to(dev),
                use_cache=False,
            ).logits[:, -1, :].float()
    else:
        with torch.no_grad():
            logits = llm.model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                position_ids=pos.to(dev),
                use_cache=False,
            ).logits[:, -1, :].float()

    logp = torch.log_softmax(logits, dim=-1)
    return [[logp[i, o[0]].item() for o in option_ids[i]] for i in range(n)]


def _score_multi_token_batch(
    llm,
    prefix_ids: list[list[int]],
    option_ids: list[list[list[int]]],
    layer_idx: int | None,
    direction: np.ndarray | None,
    alphas: Sequence[float] | float,
    position_mode: str,
) -> list[list[float]]:
    import torch

    n_opts = len(option_ids[0])
    if isinstance(alphas, (int, float)):
        alpha_seq: Sequence[float] | float = float(alphas)
    else:
        alpha_seq = [a for a in alphas for _ in range(n_opts)]

    seqs: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    target_pos: list[int] = []
    for pid, opts in zip(prefix_ids, option_ids):
        for oid in opts:
            seqs.append(pid + oid)
            spans.append((len(pid), len(oid)))
            target_pos.append(len(pid) - 1)

    pad_id = llm.tok.pad_token_id
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    dev = llm.model.device

    use_hook = layer_idx is not None and direction is not None
    if use_hook:
        ctx = SteeringHook(
            llm.model,
            layer_idx,
            direction,
            alpha_seq,
            position_mode=position_mode,
            target_positions=target_pos,
        )
        with ctx, torch.no_grad():
            logits = llm.model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                use_cache=False,
            ).logits.float()
    else:
        with torch.no_grad():
            logits = llm.model(
                input_ids=ids.to(dev),
                attention_mask=mask.to(dev),
                use_cache=False,
            ).logits.float()

    logp = torch.log_softmax(logits, dim=-1)
    scores: list[float] = []
    for i, (start, length) in enumerate(spans):
        pos_idx = torch.arange(start - 1, start - 1 + length, device=logp.device)
        tgt = ids[i, start : start + length].to(logp.device)
        scores.append(logp[i, pos_idx, tgt].sum().item())
    return [scores[j : j + n_opts] for j in range(0, len(scores), n_opts)]


def score_choices(
    llm,
    prompts: Sequence[str],
    options: Sequence[str],
    layer_idx: int | None = None,
    direction: np.ndarray | None = None,
    alphas: Sequence[float] | float = 0.0,
    position_mode: str = "answer",
) -> list[list[float]]:
    """Score candidate continuations with optional residual-stream steering."""
    prefix_ids = [llm._encode(p) for p in prompts]
    option_ids = [
        [llm.option_ids(p, pid, o) for o in options]
        for p, pid in zip(prompts, prefix_ids)
    ]
    all_single = all(len(oid) == 1 for opts in option_ids for oid in opts)
    if all_single:
        return _score_single_token_batch(
            llm, prefix_ids, option_ids, layer_idx, direction, alphas, position_mode
        )
    return _score_multi_token_batch(
        llm, prefix_ids, option_ids, layer_idx, direction, alphas, position_mode
    )


def _item_alphas(
    batch: Sequence[ForestItem],
    alpha: float,
    steering_mode: str,
) -> list[float]:
    if steering_mode == "uniform":
        return [float(alpha)] * len(batch)
    if steering_mode == "targeted":
        out = []
        for it in batch:
            if it.frame == "intrinsic":
                out.append(float(alpha))
            elif it.frame == "relative":
                out.append(-float(alpha))
            else:
                out.append(0.0)
        return out
    raise ValueError(f"unknown steering_mode: {steering_mode!r}")


def _mean_correct(rows: Sequence[dict]) -> float:
    return round(sum(int(r["correct"]) for r in rows) / len(rows), 4) if rows else float("nan")


def summarize_forest_rows(rows: Sequence[dict]) -> dict[str, float | int]:
    """Compute overall, per-frame, and conversion accuracy metrics."""
    clear = [r for r in rows if r["cue"] == "clear"]
    ambig = [r for r in rows if r["cue"] == "ambiguous"]
    rel = [r for r in clear if r["frame"] == "relative"]
    intr = [r for r in clear if r["frame"] == "intrinsic"]
    trans = [r for r in clear if r["needs_transform"] == "transform"]
    no_trans = [r for r in clear if r["needs_transform"] == "no_transform"]
    with_front = [r for r in rows if r["object_type"] == "with_intrinsic_front"]
    no_front = [r for r in rows if r["object_type"] == "without_intrinsic_front"]
    echo = round(sum(r["prediction"] == r["relation"] for r in rows) / len(rows), 4) if rows else float("nan")
    return {
        "n_items": len(rows),
        "accuracy": _mean_correct(rows),
        "echo_rate": echo,
        "acc_clear": _mean_correct(clear),
        "acc_ambiguous": _mean_correct(ambig),
        "acc_relative": _mean_correct(rel),
        "acc_intrinsic": _mean_correct(intr),
        "acc_transform": _mean_correct(trans),
        "acc_no_transform": _mean_correct(no_trans),
        "acc_with_front": _mean_correct(with_front),
        "acc_without_front": _mean_correct(no_front),
    }


def evaluate_forest(
    llm,
    items: Sequence[ForestItem],
    layer_idx: int | None,
    direction: np.ndarray | None,
    alpha: float,
    split: str,
    seed: int,
    batch_size: int = 32,
    position_mode: str = "answer",
    steering_mode: str = "uniform",
) -> tuple[list[dict], dict[str, float | int]]:
    """Run steered forced-choice evaluation on FoREST items."""
    rows: list[dict] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [
            llm.format_chat(
                P.user_message("standard", it.context, it.question, it.obj2),
                P.ANSWER_PREFIX,
            )
            for it in batch
        ]
        batch_alphas = _item_alphas(batch, alpha, steering_mode)
        scores = score_choices(
            llm,
            prompts,
            P.OPTIONS,
            layer_idx=layer_idx,
            direction=direction,
            alphas=batch_alphas,
            position_mode=position_mode,
        )
        for it, sc, a_used in zip(batch, scores, batch_alphas):
            pred = P.OPTIONS[max(range(len(sc)), key=sc.__getitem__)]
            gold_str = "|".join(it.gold_answers)
            if it.cue == "clear":
                needs_transform = "transform" if pred_diff_rel(gold_str, it.relation) else "no_transform"
            else:
                needs_transform = "n/a (ambiguous)"
            rows.append(
                {
                    "model": llm.model_id,
                    "item_id": it.item_id,
                    "frame": it.frame,
                    "object_type": it.object_type,
                    "prediction": pred,
                    "gold": gold_str,
                    "split": split,
                    "prompt_variant": "standard",
                    "seed": seed,
                    "correct": int(pred in it.gold_answers),
                    "implied_frame": it.implied_frame(pred),
                    "cue": it.cue,
                    "perspective": it.perspective,
                    "obj2_dir": it.obj2_dir,
                    "relation": it.relation,
                    "needs_transform": needs_transform,
                    "steering_layer": -1 if layer_idx is None else int(layer_idx),
                    "alpha": float(a_used),
                    "alpha_config": float(alpha),
                    "steering_mode": steering_mode,
                    "position_mode": position_mode,
                    "option_logprobs": json.dumps(dict(zip(P.OPTIONS, (round(s, 4) for s in sc)))),
                }
            )
    return rows, summarize_forest_rows(rows)


def pred_diff_rel(gold_str: str, relation: str) -> bool:
    """Return True when the gold answer requires transforming the relation word."""
    return gold_str != relation


def evaluate_side_effects(
    llm,
    items: Sequence[SideEffectItem],
    layer_idx: int | None,
    direction: np.ndarray | None,
    alpha: float,
    seed: int,
    batch_size: int = 32,
    position_mode: str = "answer",
) -> tuple[list[dict], dict[str, float | int]]:
    """Evaluate steering side effects on unrelated spatial and general QA items."""
    by_options: dict[tuple[str, ...], list[SideEffectItem]] = defaultdict(list)
    for it in items:
        by_options[it.options].append(it)

    rows: list[dict] = []
    for opts, group_items in by_options.items():
        for start in range(0, len(group_items), batch_size):
            batch = group_items[start : start + batch_size]
            prompts = [llm.format_chat(it.prompt_user, P.ANSWER_PREFIX) for it in batch]
            scores = score_choices(
                llm,
                prompts,
                opts,
                layer_idx=layer_idx,
                direction=direction,
                alphas=float(alpha),
                position_mode=position_mode,
            )
            for it, sc in zip(batch, scores):
                pred = opts[max(range(len(sc)), key=sc.__getitem__)]
                gold_set = it.gold.split("|")
                rows.append(
                    {
                        "model": llm.model_id,
                        "item_id": it.item_id,
                        "frame": it.frame,
                        "object_type": it.object_type,
                        "prediction": pred,
                        "gold": it.gold,
                        "split": it.split,
                        "prompt_variant": "standard",
                        "seed": seed,
                        "source": it.source,
                        "correct": int(pred in gold_set),
                        "steering_layer": -1 if layer_idx is None else int(layer_idx),
                        "alpha": float(alpha),
                        "position_mode": position_mode,
                    }
                )

    spatial = [r for r in rows if r["source"] == "spatial_nofront"]
    general = [r for r in rows if r["source"] == "general_qa"]
    summary: dict[str, float | int] = {
        "n_side_effect": len(rows),
        "acc_side_effect": _mean_correct(rows),
        "acc_spatial_nofront": _mean_correct(spatial),
        "acc_general_qa": _mean_correct(general),
    }
    return rows, summary
