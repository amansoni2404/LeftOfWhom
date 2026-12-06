import os
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from leftofwhom.common.results import read_results, write_results
from leftofwhom.m1_prompting.forest import ForestItem
from leftofwhom.m4_steering.directions import (
    direction_vector,
    eligible_direction_items,
    extract_diff_means,
    load_directions,
    save_directions,
)
from leftofwhom.m4_steering.env import load_env
from leftofwhom.m4_steering.m3_cross import (
    cosine_curve,
    load_m3_direction,
    matched_direction,
    model_defaults,
)
from leftofwhom.m4_steering.side_effects import (
    SideEffectItem,
    load_side_effects,
    save_side_effects,
)
from leftofwhom.m4_steering.steer import (
    _score_multi_token_batch,
    _score_single_token_batch,
    evaluate_forest,
    evaluate_side_effects,
    score_choices,
)


@dataclass
class _DummyTok:
    vocab: dict[str, int]
    pad_token_id: int = 0
    eos_token_id: int = 0
    chat_template: None = None
    bos_token: str = ""

    def __call__(self, text: str, add_special_tokens: bool = False):
        tokens = text.split()
        ids = [self.vocab.setdefault(t, len(self.vocab) + 1) for t in tokens]
        return {"input_ids": ids}


class _DummyLLM:
    def __init__(self, multi_token_option: bool = False):
        torch.manual_seed(0)
        cfg = GPT2Config(
            vocab_size=256,
            n_positions=128,
            n_ctx=128,
            n_embd=16,
            n_layer=2,
            n_head=2,
        )
        self.model_id = "dummy/gpt2"
        self.model = GPT2LMHeadModel(cfg).eval()
        self.tok = _DummyTok(vocab={"<pad>": 0})
        self.multi_token_option = multi_token_option

    def format_chat(self, user: str, assistant_prefix: str = "") -> str:
        return user + "\n" + assistant_prefix

    def _encode(self, text: str) -> list[int]:
        return self.tok(text)["input_ids"]

    def option_ids(self, prefix: str, prefix_ids: list[int], option: str) -> list[int]:
        if self.multi_token_option and option == "left":
            return [
                self.tok.vocab.setdefault("le", len(self.tok.vocab) + 1),
                self.tok.vocab.setdefault("ft", len(self.tok.vocab) + 1),
            ]
        return [self.tok.vocab.setdefault(option, len(self.tok.vocab) + 1)]


def _forest_item(idx: int, frame: str, cue: str = "clear", obj2_dir: str = "front") -> ForestItem:
    labels = ["external " + frame] if cue == "clear" else ["external relative", "external intrinsic"]
    return ForestItem(
        item_id=f"C-camera-{idx}",
        scenario_id=f"C-{idx}",
        context=f"The cup {idx} is to the left of the car.",
        question="Where is the cup from the camera?",
        obj1="cup",
        obj2="car",
        obj2_dir=obj2_dir,
        relation="left",
        cue=cue,
        perspective="camera",
        forest_labels=labels,
        gold_answers=["left"],
        frame_answers={"relative": "left", "intrinsic": "right" if obj2_dir != "nan" else None},
    )


def test_load_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('M4_TEST_A=hello\nM4_TEST_B="world"\nM4_EMPTY=\n', encoding="utf-8")
    monkeypatch.setenv("M4_TEST_B", "existing")
    monkeypatch.delenv("M4_TEST_A", raising=False)
    monkeypatch.delenv("M4_EMPTY", raising=False)

    load_env(env_file)
    assert os.environ["M4_TEST_A"] == "hello"
    assert os.environ["M4_TEST_B"] == "existing"
    assert "M4_EMPTY" not in os.environ


def test_eligible_direction_items():
    items = [
        _forest_item(1, "relative", "clear", "front"),
        _forest_item(2, "intrinsic", "clear", "back"),
        _forest_item(3, "ambiguous", "ambiguous", "front"),
        _forest_item(4, "relative", "clear", "nan"),
    ]
    kept = eligible_direction_items(items)
    assert [it.item_id for it in kept] == ["C-camera-1", "C-camera-2"]


def test_extract_save_load_directions(tmp_path):
    llm = _DummyLLM()
    items = [
        _forest_item(1, "intrinsic", "clear", "front"),
        _forest_item(2, "intrinsic", "clear", "back"),
        _forest_item(3, "relative", "clear", "front"),
        _forest_item(4, "relative", "clear", "left"),
    ]
    dirs = extract_diff_means(llm, items, batch_size=2)
    assert dirs["diff_means"].shape == (2, 16)
    assert int(dirs["n_intrinsic"]) == 2
    assert int(dirs["n_relative"]) == 2
    assert np.allclose(dirs["diff_means"], dirs["mean_intrinsic"] - dirs["mean_relative"])

    path = save_directions(tmp_path / "dirs.npz", dirs)
    loaded = load_directions(path)
    assert np.allclose(loaded["diff_means"], dirs["diff_means"])
    unit = direction_vector(loaded, layer=1, normalize=True)
    assert np.isclose(np.linalg.norm(unit), 1.0, atol=1e-5)


def test_steering_equivalence_and_effect():
    llm = _DummyLLM()
    prompts = ["Context: A is left of B. Question: Where? Answer:", "Context: C is right of D. Answer:"]
    options = ("left", "right", "front", "back")
    vec = np.linspace(-1.0, 1.0, 16, dtype=np.float32)

    base = score_choices(llm, prompts, options, layer_idx=None, direction=None, alphas=0.0)
    zero_steered = score_choices(llm, prompts, options, layer_idx=1, direction=vec, alphas=0.0)
    assert np.allclose(base, zero_steered, atol=1e-5)

    p_ids = [llm._encode(p) for p in prompts]
    o_ids = [[llm.option_ids(p, pid, o) for o in options] for p, pid in zip(prompts, p_ids)]
    single = _score_single_token_batch(llm, p_ids, o_ids, layer_idx=1, direction=vec, alphas=2.5, position_mode="answer")
    multi = _score_multi_token_batch(llm, p_ids, o_ids, layer_idx=1, direction=vec, alphas=2.5, position_mode="answer")
    assert np.allclose(single, multi, atol=1e-4)
    assert not np.allclose(base, single, atol=1e-3)


def test_evaluate_forest_and_side_effects(tmp_path):
    llm = _DummyLLM(multi_token_option=True)
    items = [
        _forest_item(1, "intrinsic", "clear", "front"),
        _forest_item(2, "relative", "clear", "back"),
        _forest_item(3, "ambiguous", "ambiguous", "front"),
    ]
    vec = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    rows, summary = evaluate_forest(
        llm,
        items,
        layer_idx=1,
        direction=vec,
        alpha=1.5,
        split="dev",
        seed=595,
        batch_size=2,
        steering_mode="targeted",
    )
    assert [r["alpha"] for r in rows] == [1.5, -1.5, 0.0]
    assert summary["n_items"] == 3
    assert "echo_rate" in summary
    csv_path = write_results(rows, tmp_path / "m4_forest.csv")
    assert len(read_results(csv_path)) == 3

    se = [
        SideEffectItem("sp_1", "spatial_nofront", "dev", "A is left of ball.", ("left", "right", "front", "back"), "left", "without_intrinsic_front", "relative"),
        SideEffectItem("arc_1", "general_qa", "dev", "Question: Sky color? A. blue B. red C. green D. black", ("A", "B", "C", "D"), "A", "none", "none"),
    ]
    se_path = save_side_effects(se, tmp_path / "se.jsonl")
    loaded_se = load_side_effects(se_path)
    assert loaded_se == se

    se_rows, se_summary = evaluate_side_effects(llm, loaded_se, layer_idx=1, direction=vec, alpha=1.0, seed=595, batch_size=2)
    assert se_summary["n_side_effect"] == 2
    se_csv = write_results(se_rows, tmp_path / "m4_se.csv")
    assert len(read_results(se_csv)) == 2


def test_m3_cross_helpers(tmp_path):
    a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    b = np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    cos = cosine_curve(a, b)
    assert np.allclose(cos, [1.0, 0.0], atol=1e-6)

    scaled = matched_direction(np.array([3.0, 4.0], dtype=np.float32), target_norm=10.0)
    assert np.allclose(scaled, [6.0, 8.0], atol=1e-5)

    cfg = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "rev_q",
        "models": {"meta-llama/Llama-3.1-8B-Instruct": {"revision": "rev_l", "layers": [12, 14]}},
        "sweep": {"layers": [8, 12]},
    }
    rev, layers = model_defaults(cfg, "meta-llama/Llama-3.1-8B-Instruct")
    assert rev == "rev_l" and layers == [12, 14]

    npz = tmp_path / "Dummy_forest_intended_answer.npz"
    np.savez(npz, W=a, diff_means=b, m3_layer=np.array([1, 2]))
    loaded = load_m3_direction("Dummy", "forest", "intended", m3_dir=tmp_path)
    assert np.allclose(loaded["W"], a)
