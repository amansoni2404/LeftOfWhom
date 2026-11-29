"""Text LLM inference (M1): batched greedy generation + forced-choice scoring over answer options.

The final answer is always the option (left/right/front/back) with the highest summed log-prob
after the answer prefix, so there is no free-text parsing step. For reasoning variants the model
first generates its reasoning, then we append "Final answer:" and score the options.
"""

from __future__ import annotations

from collections.abc import Sequence


class TextLLM:
    def __init__(self, model_id: str, revision: str | None = None, dtype: str = "float16"):
        self.model_id = model_id
        self.revision = revision
        self.dtype = dtype
        self.model = None
        self.tok = None

    # ---------------------------------------------------------------- setup
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, revision=self.revision, dtype=getattr(torch, self.dtype), device_map="auto"
        )
        self.model.eval()

    def metadata(self) -> dict:
        import torch
        import transformers

        commit = getattr(self.model.config, "_commit_hash", None)
        if commit is None:
            try:  # works offline: the cached snapshot directory is named by its commit hash
                from pathlib import Path

                from huggingface_hub import snapshot_download

                commit = Path(snapshot_download(self.model_id, revision=self.revision, local_files_only=True)).name
            except Exception:
                commit = None
        return {
            "model_id": self.model_id,
            "requested_revision": self.revision,
            "resolved_commit": commit,
            "dtype": self.dtype,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "has_chat_template": self.tok.chat_template is not None,
        }

    # ------------------------------------------------------------- prompting
    def format_chat(self, user: str, assistant_prefix: str = "") -> str:
        """Apply the model's own chat template (if any) and open the assistant turn."""
        if self.tok.chat_template:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
            )
        else:
            text = (self.tok.bos_token or "") + user + "\n"
        return text + assistant_prefix

    def _encode(self, text: str) -> list[int]:
        # Chat template already inserts BOS/special tokens.
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ------------------------------------------------------------ generation
    def generate(self, prompts: Sequence[str], max_new_tokens: int) -> list[str]:
        """Greedy generation for already-formatted prompts (left-padded batch)."""
        import torch

        self.tok.padding_side = "left"
        enc = self.tok(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.device
        )
        with torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                temperature=None, top_p=None, pad_token_id=self.tok.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new, skip_special_tokens=True)

    # --------------------------------------------------------------- scoring
    def option_ids(self, prefix: str, prefix_ids: list[int], option: str) -> list[int]:
        """Token ids of " <option>" as they appear right after `prefix`.

        Encoding " left" on its own is wrong for SentencePiece tokenizers (Mistral), which add an
        extra word-start marker. So encode prefix + " " + option and take the tokens after the
        prefix; fall back to the stand-alone encoding only if the boundary merged with the prefix.
        """
        full = self._encode(prefix + " " + option)
        if full[: len(prefix_ids)] == prefix_ids and len(full) > len(prefix_ids):
            return full[len(prefix_ids):]
        return self.tok(" " + option, add_special_tokens=False)["input_ids"]

    def score_options(self, prefixes: Sequence[str], options: Sequence[str]) -> list[list[float]]:
        """Summed log-prob of each " <option>" continuation, per prefix. Shape [len(prefixes)][len(options)]."""
        import torch

        seqs, spans = [], []
        for p in prefixes:
            pid = self._encode(p)
            for o in options:
                oid = self.option_ids(p, pid, o)
                seqs.append(pid + oid)
                spans.append((len(pid), len(oid)))

        pad = self.tok.pad_token_id
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):  # right padding keeps positions simple
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        ids, mask = ids.to(self.model.device), mask.to(self.model.device)

        with torch.no_grad():
            logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
        logp = torch.log_softmax(logits, dim=-1)

        scores = []
        for i, (start, n) in enumerate(spans):
            pos = torch.arange(start - 1, start - 1 + n, device=logp.device)
            tgt = ids[i, start : start + n]
            scores.append(logp[i, pos, tgt].sum().item())
        k = len(options)
        return [scores[j : j + k] for j in range(0, len(scores), k)]
