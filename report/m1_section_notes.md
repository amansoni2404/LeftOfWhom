# M1 behavioral section: outline and verified facts

Working notes, not report text. Numbers: `results/m1_analysis.md` (test split, 5,182 items per run).
**†** Mistral + standard under forced choice: depends on the answer format. Always give the free-text
number with it (section 5).

## 1. Setup
- FoREST QA, commit 05d9e78. A-split = ambiguous context (1,656 test items); C-split = clear (3,526).
- Four FoREST classes mapped to relative / intrinsic. **No absolute frame in FoREST.** `frame` is
  `ambiguous` for A-split items with both readings.
- Splits: 60/20/20 by scene id, seed 595 (made by us; FoREST files used here have no dev split).
- Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3; fp16; greedy.
  Exact commits are in each `results/*.meta.json`.
- Prompts (`prompts.py`, v2): standard, chain-of-thought, viewpoint-first (first line "Perspective: ...").
  Viewpoint-first wording was revised once, after a 50-item dev check on Qwen.
- Answer: highest-probability option of left/right/front/back (forced choice). Differs from parsing
  generated text; validity check in section 5.
- 95% CIs resample scene ids; paired comparisons on the same items; exact McNemar, Holm within 9 tests.
- Terms to define: *conversion needed* = clear item whose gold differs from the relation word;
  *repeating* = the answer equals the relation word.

## 2. RQ1: which frame?
- Accuracy (standard), ambiguous / clear: Qwen .894 / .591, Llama .555 / .366, Mistral .796 / .509 †.
- Repeating is accepted on 100% of ambiguous items: that column cannot separate frame choice from repeating.
- Ambiguous items with differing readings (579 per perspective), Qwen standard: relative-consistent .789
  (camera question) but .133 (object question). Repeating predicts both.
- Conversion, clear items (std / CoT / VF): Qwen .163 / .331 / .299; Llama .242 / .420 / .403;
  Mistral .139† / .290 / .205. Uniform guessing = .25.
- No conversion: Qwen .831 / .637 / .726; Llama .436 / .362 / .523; Mistral .717† / .444 / .518.
- Repeat rate where it is always wrong: Qwen .651 / .418 / .476; Llama .304 / .284 / .363;
  Mistral .570† / .323 / .393.
- Relative-vs-intrinsic accuracy gap on clear items: at most .070 (Llama VF); Qwen CoT .048.
- Objects without a front (254 items; relative frame, camera question only): .638 to .996.
  Not a controlled contrast with objects that have a front.
- Figures: `m1_fig_transform`, `m1_fig_echo`, `m1_fig_confusion`. Tables: object type, default frame.

## 3. RQ4: prompting (change vs standard, scene-level 95% CI)
- Qwen: CoT -.066 [-.080, -.052]; VF -.036 [-.049, -.022].
- Llama: CoT +.033 [+.014, +.052] (gone against free text, section 5); VF +.150 [+.131, +.169].
- Mistral †: CoT -.149 [-.162, -.135]; VF -.132 [-.148, -.117].
- Clear items only: Qwen VF vs standard Holm p = .095; Llama CoT vs standard Holm p = .116.
- Side effects on unrelated questions: **not measured**. Figure: `m1_fig_prompt_effect`.

## 4. Viewpoint-first and error analysis
- All outputs contain a parseable "Perspective:" line.
- Clear items, stated = question's perspective: .790 / .914 / .779 (Qwen / Llama / Mistral);
  stated = context's frame: .594 / .561 / .688 (guessing .50).
- Accuracy when the stated frame is right / wrong: .687/.403, .540/.403, .449/.308. Descriptive, not causal.
- Pick examples from `results/m1_error_examples.md`. Figure: `m1_fig_stated_perspective`.

## 5. Limitations to state
- Median probability on the four options: Mistral standard .007; all other runs .71 to 1.00.
- Free-text check (standard prompt, all 5,182 test items, 24 new tokens, parser fixed before the test run):

| | Qwen | Llama | Mistral |
|---|---|---|---|
| parsed | 1.000 | 1.000 | .987 |
| agreement with forced choice (parsed) | .937 | .853 | .761 |
| accuracy, forced / free | .688 / .710 | .427 / .456 | .601 / .554 |
| no conversion, forced / free | .831 / .866 | .436 / .486 | .717 / .623 |
| conversion, forced / free | .163 / .152 | .242 / .221 | .139 / .217 |
| repeating where wrong, forced / free | .651 / .671 | .304 / .360 | .570 / .496 |
| CoT minus free-text standard | -.087 [-.101, -.074] | +.004 [-.015, +.023] | -.102 [-.115, -.087] |
| VF minus free-text standard | -.058 [-.071, -.044] | +.121 [+.101, +.141] | -.085 [-.101, -.069] |

  - Holds: Qwen and Mistral drop with both reasoning prompts; Llama gains with VF; no model converts above
    the .25 guessing rate with the standard prompt.
  - Changes: Llama's overall CoT gain disappears. Mistral's VF conversion gain disappears:
    -.012 [-.046, +.025]; its CoT conversion gain stays but shrinks, +.073 [+.042, +.106].
  - Mistral unparsed answers (69) count as wrong; even if all were right, accuracy would be at most .567.
  - Llama's rare "front" is not specific to forced choice (.050 forced, .046 free text).
  - The reasoning prompts were only scored by forced choice, so these differences mix prompt and format.
    Subsets: `m1_analysis_freetext_subsets.csv`.
- Where a written answer could be parsed, it matched forced choice in >= 99%, but coverage was
  0-74% depending on the run. At most about 4% of reasoning outputs may be truncated (256 tokens).
- The viewpoint-first instruction may be misread as asking about the question's viewpoint.
- Standard asks for one word; reasoning prompts do not: prompts differ in more than reasoning.
- "Repeating" describes answers; it does not show a copying mechanism.
- Three 7-8B models, one benchmark, greedy decoding, no absolute frame.
- CIs ignore possible overlap between related A-split and C-split scenes.

## Questions for the author to answer in their own words
1. What does low conversion accuracy say about "default frame" as a concept?
2. Why might the same prompt help Llama and hurt Qwen? What evidence would be needed?
3. What should M3 (probes) and M4 (steering) test, given the repeating pattern?
