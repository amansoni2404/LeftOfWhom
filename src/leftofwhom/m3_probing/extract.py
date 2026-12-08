"""Hidden-state extraction (M3, RQ3).

One forward pass per item with M1's `standard` prompt (model chat template + "Answer:"), so the
model's behaviour here is comparable with M1's. For every layer (embeddings + each decoder layer,
`output_hidden_states`) we keep the residual-stream vector at three positions:

- answer:       the last prompt token (end of "Answer:"), where the model predicts its answer.
- context_end:  the last token of the context, before the question is read.
- question_end: the last token of the question text, after the question (and its perspective) has been
                read but before the answer-format instruction and "Answer:". Added after the first
                extraction (scripts/m3/extract.py --add-position question_end).

The model's answer is chosen exactly as in M1 (highest log-prob of " left/right/front/back" after
"Answer:"), read from the same forward pass when every option is a single token, otherwise by M1's
`TextLLM.score_options`.

Batches are left-padded with explicit position ids, so the answer position is the last column.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..m1_prompting import prompts as P

POSITIONS = ("answer", "context_end", "question_end")
PROMPT_VARIANT = "standard"


def user_message(context: str, question: str, obj2: str) -> str:
    return P.user_message(PROMPT_VARIANT, context, question, obj2)


def context_end_char(prompt: str, context: str) -> int:
    """Character offset just past the context inside the formatted prompt."""
    needle = "Context: " + context
    start = prompt.find(needle)
    if start < 0 or prompt.find(needle, start + 1) >= 0:
        raise ValueError("context must appear exactly once in the prompt")
    return start + len(needle)


def question_end_char(prompt: str, question: str) -> int:
    """Character offset just past the question text inside the formatted prompt."""
    needle = "Question: " + question
    start = prompt.find(needle)
    if start < 0 or prompt.find(needle, start + 1) >= 0:
        raise ValueError("question must appear exactly once in the prompt")
    return start + len(needle)


def last_token_before(offsets: Sequence[tuple[int, int]], end_char: int) -> int:
    """Index of the last token whose span starts before `end_char`.

    Tokens with an empty span (special tokens in some tokenizers) are skipped. A token that straddles
    `end_char` (e.g. ".\\n" merged into one token) counts, since it contains the context's last character.
    """
    idx = None
    for i, (s, e) in enumerate(offsets):
        if e > s and s < end_char:
            idx = i
    if idx is None:
        raise ValueError("no token before end_char")
    return idx


@dataclass
class Encoded:
    prompt: str
    ids: list[int]
    context_end: int                 # token index of the context's last token
    question_end: int                # token index of the question's last token
    option_ids: list[list[int]]      # token ids of each " <option>" after the prompt


def encode(llm, context: str, question: str, obj2: str) -> Encoded:
    """Format and tokenize one item the way M1 does (`format_chat` + `ANSWER_PREFIX`)."""
    prompt = llm.format_chat(user_message(context, question, obj2), P.ANSWER_PREFIX)
    enc = llm.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    ctx = last_token_before(enc["offset_mapping"], context_end_char(prompt, context))
    qst = last_token_before(enc["offset_mapping"], question_end_char(prompt, question))
    opts = [llm.option_ids(prompt, ids, o) for o in P.OPTIONS]
    return Encoded(prompt, ids, ctx, qst, opts)


def run_batch(llm, batch: Sequence[Encoded], positions: Sequence[str] = POSITIONS):
    """Forward one batch. Returns ({position: states}, option_logprobs, n_fallback).

    states: float16 numpy arrays [batch, n_layers + 1, hidden] for each requested position.
    option_logprobs: list of [len(OPTIONS)] summed log-probs, as in M1.
    """
    import torch

    n, width = len(batch), max(len(e.ids) for e in batch)
    pad = llm.tok.pad_token_id
    ids = torch.full((n, width), pad, dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    for i, e in enumerate(batch):
        ids[i, width - len(e.ids):] = torch.tensor(e.ids)
        mask[i, width - len(e.ids):] = 1
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    dev = llm.model.device
    ids, mask, pos = ids.to(dev), mask.to(dev), pos.to(dev)

    with torch.no_grad():
        out = llm.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                        output_hidden_states=True, logits_to_keep=1)
    hs = out.hidden_states  # tuple(n_layers + 1) of [n, width, hidden]; layers may sit on different GPUs
    rows = torch.arange(n)
    states = {}
    for name in positions:
        if name == "answer":
            states[name] = torch.stack([h[:, -1, :].cpu() for h in hs], dim=1)
            continue
        attr = {"context_end": "context_end", "question_end": "question_end"}[name]
        cols = torch.tensor([width - len(e.ids) + getattr(e, attr) for e in batch])
        states[name] = torch.stack([h[rows.to(h.device), cols.to(h.device), :].cpu() for h in hs], dim=1)

    logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
    scores: list[list[float] | None] = []
    fallback = []
    for i, e in enumerate(batch):
        if all(len(o) == 1 for o in e.option_ids):
            scores.append([logp[i, o[0]].item() for o in e.option_ids])
        else:  # multi-token option: score exactly like M1 (separate passes)
            scores.append(None)
            fallback.append(i)
    if fallback:
        extra = llm.score_options([batch[i].prompt for i in fallback], P.OPTIONS)
        for i, sc in zip(fallback, extra):
            scores[i] = sc

    return {k: v.to(torch.float16).numpy() for k, v in states.items()}, scores, len(fallback)
