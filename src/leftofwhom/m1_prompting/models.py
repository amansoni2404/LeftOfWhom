"""Text LLM inference wrapper (M1). Model ids come from configs/shared.yaml (still TBD)."""

from __future__ import annotations


class TextLLM:
    def __init__(self, model_id: str, revision: str | None = None, dtype: str = "float16"):
        self.model_id = model_id
        self.revision = revision  # log exact revision for reproducibility
        self.dtype = dtype
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, revision=self.revision, torch_dtype=getattr(torch, self.dtype), device_map="auto"
        )
        self._model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 64, do_sample: bool = False) -> str:
        import torch

        if self._model is None:
            self.load()
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample)
        return self._tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
