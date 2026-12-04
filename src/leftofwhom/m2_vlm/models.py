"""VLM inference (M2): batched greedy generation + P(yes) after an answer prefix.

As in COMFORT, the answer is read from next-token probabilities: the mass of yes-tokens against the mass
of no-tokens. `option_mass` (their sum) is stored so runs whose answers are doubtful can be flagged.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

YES, NO = ("Yes", "yes", "YES"), ("No", "no", "NO")


class VLM:
    def __init__(self, model_id: str, revision: str | None = None, dtype: str = "bfloat16"):
        self.model_id, self.revision, self.dtype = model_id, revision, dtype
        self._pool = ThreadPoolExecutor(8)
        self._ids: dict[str, tuple[list[int], list[int]]] = {}

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=self.revision, dtype=getattr(torch, self.dtype), device_map="auto"
        ).eval()

    def metadata(self) -> dict:
        import torch
        import transformers

        return {
            "model_id": self.model_id, "requested_revision": self.revision,
            "resolved_commit": getattr(self.model.config, "_commit_hash", None) or self.revision,
            "dtype": self.dtype, "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }

    # ------------------------------------------------------------- inputs
    def format_chat(self, user: str, with_image: bool, assistant_prefix: str = "") -> str:
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": user}]
        text = self.proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        if assistant_prefix and not text.endswith((" ", "\n")) and not assistant_prefix.startswith((" ", "\n")):
            text += " "
        return text + assistant_prefix

    @staticmethod
    def _open(path: Path):
        from PIL import Image

        with Image.open(path) as im:
            return im.convert("RGB")

    def _inputs(self, texts: Sequence[str], images: Sequence[Path] | None):
        kw = {}
        if images is not None:
            kw["images"] = [[im] for im in self._pool.map(self._open, images)]
        enc = self.proc(text=list(texts), padding=True, return_tensors="pt", **kw).to(self.model.device)
        if "pixel_values" in enc:
            enc["pixel_values"] = enc["pixel_values"].to(self.model.dtype)
        return enc

    # ------------------------------------------------------------- generation
    def generate(self, texts: Sequence[str], images: Sequence[Path] | None, max_new_tokens: int) -> tuple[list[str], list[bool]]:
        """Greedy continuations and whether each one hit the token limit."""
        import torch

        enc = self._inputs(texts, images)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        stop = self.model.generation_config.eos_token_id
        stop = set(stop if isinstance(stop, (list, tuple)) else [stop]) | {self.tok.eos_token_id}
        ended = [any(t in stop for t in row.tolist()) for row in new]
        return self.tok.batch_decode(new, skip_special_tokens=True), [not e for e in ended]

    # ------------------------------------------------------------- scoring
    def answer_ids(self, prefix: str) -> tuple[list[int], list[int]]:
        """Single-token ids of " Yes"-like and " No"-like words right after `prefix` (tokenizer-boundary safe)."""
        if prefix not in self._ids:
            base = self.tok(prefix, add_special_tokens=False)["input_ids"]

            def ids(words):
                found = set()
                for w in words:
                    full = self.tok(prefix + " " + w, add_special_tokens=False)["input_ids"]
                    if full[: len(base)] == base and len(full) == len(base) + 1:
                        found.add(full[-1])
                return sorted(found)

            y, n = ids(YES), ids(NO)
            if not y or not n or set(y) & set(n):
                raise RuntimeError(f"cannot read yes/no as single tokens for {self.model_id}: {y} {n}")
            self._ids[prefix] = (y, n)
        return self._ids[prefix]

    def score_yes(self, texts: Sequence[str], images: Sequence[Path] | None, prefix: str) -> list[tuple[float, float]]:
        """(P(yes) / (P(yes)+P(no)), P(yes)+P(no)) for each text; every text must end with `prefix`."""
        import torch

        y, n = self.answer_ids(prefix)
        enc = self._inputs(texts, images)
        with torch.inference_mode():
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"non-finite logits from {self.model_id} in {self.dtype}")
        p = logits.softmax(-1)
        py, pn = p[:, y].sum(-1), p[:, n].sum(-1)
        return [(a / (a + b) if a + b > 0 else 0.5, a + b) for a, b in zip(py.tolist(), pn.tolist())]
