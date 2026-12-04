# M2 VLM section: outline and verified facts

Working notes, not report text. Numbers: `results/m2_analysis.md` (test split, 10,368 questions per run, 7,488 with one
correct answer; 20 scenes). Intervals are scene-level 95% bootstrap CIs.

## 1. Setup
- COMFORT renders (HF `b1e5bcc`), yes/no questions. Relations left, right, front, behind; 36 target positions.
- Viewpoint in the question: camera, woman in the scene (addressee), reference object, or none.
- Shared labels: camera and woman = relative, object = intrinsic, none on objects with a front = ambiguous.
  **COMFORT has no absolute frame.**
- Splits by reference object, seed 595 (made by us): dev 3 objects, test 12. Dev used for prompt/pipeline checks only.
- Models: Qwen2.5-VL-7B-Instruct, LLaVA-1.5-7B; pinned commits in `configs/m2_vlm.yaml`; bfloat16; greedy.
- Inputs: image; camera-view text (scene in picture terms); compass text (never says left/right/front/behind); blind.
- Answer: P(yes) vs P(no). Always answering "no" scores .528 on clear items.
- Terms to define: *conflict item* = woman/object question whose correct answer differs from the camera's answer
  (2,304 items; always "no" scores .500). *Frame followed* = frame with the lowest COMFORT epsilon.

## 2. RQ1: which frame? (image, standard prompt)
- Accuracy by viewpoint asked, camera / woman / object: Qwen .948 / .490 / .502; LLaVA .786 / .525 / .506.
- Near .50 is **not** random answering for Qwen: conflict items .093 [.083, .102], non-conflict items .898 [.888, .909].
  LLaVA: .317 [.300, .334] and .714 [.684, .744].
- Frame followed, share of 32 curves per row. Qwen: camera 1.00 with no viewpoint stated, 1.00 asked for camera, .97 asked
  for woman, 1.00 asked for object. LLaVA: .94, .97, .97, .78 (object frame .19 when asked for the object).
- The woman's frame was followed on 0 of 32 curves by both models.
- English "in front of" convention on ball scenes: both follow the reflected one (Qwen epsilon .209, LLaVA .178).
- Figures: `m2_fig_accuracy`, `m2_fig_curves`, `m2_fig_implied_frame`.

## 3. RQ2: image vs text (standard prompt, same items)
- Camera questions, image / camera-view text / compass text / blind: Qwen .948 / .773 / .579 / .528;
  LLaVA .786 / .593 / .499 / .497.
- Image minus camera-view text, camera questions: Qwen +.175 [+.152, +.196]; LLaVA +.193 [+.165, +.218].
- Woman and object questions: every input is within .04 of the always-"no" score for both models. The image does not help.
  Qwen, image minus camera-view text: woman -.032 [-.041, -.023], object .000 [-.013, +.013].
- Conflict items, image / camera-view text / compass text: Qwen .093 / .282 / .461; LLaVA .317 / .443 / .501.
  So the camera pull is strongest with the image. Compass text is near .50 because answers barely use it
  (Qwen says "yes" 5% of the time), not because the viewpoint is handled.
- Camera-view text also gives camera-like answers (Qwen: 1.00 / .91 / 1.00 of curves for camera / woman / object
  questions), but that text already describes the camera's view. It cannot show a purely visual cause.

## 4. RQ4: prompting (change vs standard, image)
- Qwen, all clear items: CoT +.015 [+.008, +.022]; viewpoint-first (VF) -.012 [-.020, -.004].
- Qwen, woman questions: CoT +.046 [+.028, +.066]; VF -.018 [-.033, .000]. Object questions: no clear change.
- Qwen, conflict items, standard / CoT / VF: .093 / .189 / .109. CoT helps a little and stays far below .50.
- **Qwen VF names the asked viewpoint in 100% of clear image questions, and still answers for the camera.**
  Accuracy after naming it correctly: woman .472, object .499. Examples: `results/m2_error_examples.md` (random sample).
- Qwen, camera-view text: CoT +.042 [+.020, +.063], mostly from camera questions (+.124 [+.088, +.154]).
- LLaVA, image: CoT -.072 [-.089, -.054]; VF -.111 [-.137, -.090]. All of the loss is on camera questions
  (-.210 and -.299), where it says "yes" to 80% and 98%.
- Side effects on unrelated questions: **not measured**. Figure: `m2_fig_prompt_effect`.

## 5. Limitations to state
- **LLaVA does not reason when asked to.** Image CoT and VF outputs on the car scenes are all three words or fewer
  ("Yes"; "Viewpoint: camera"). Its RQ4 numbers show the effect of the prompt wording, not of reasoning.
  It never names the woman, and names the camera for every woman question.
- Qwen also skips reasoning in about 38% of image CoT outputs (three words or fewer).
- LLaVA's P(yes) moves little with target position (median range .27 per image curve; Qwen .99). COMFORT epsilon rescales
  each curve, so "follows the camera" is a weaker statement for LLaVA. Quote the conflict-item accuracy next to it.
- Compass text mixes compass reading with viewpoint errors. Camera-view text was added for this after the dev check and
  before any test output was read. Qwen's 50% "object" cells for compass text are the same 16 curves
  (right-facing, front/behind) whichever viewpoint is asked: an artifact, not frame following.
- Ambiguous items accept any reading's answer, so their high accuracy (Qwen .987) says nothing about the frame.
- At most .12% of outputs per run hit the 512-token limit. Written answers, where parseable, matched the scored answer in
  at least 97% of cases. Many outputs have no parseable answer (LLaVA VF: 0-3%; Qwen image VF: 80%).
- 20 scenes, one synthetic benchmark, two 7B models, English, one prompt wording each, greedy decoding, no absolute frame.
- The woman always stands at the image's left and cars face only left or right, so her view and the object's are always
  a 90-degree turn from the camera.
- Not directly comparable with M1: different task (yes/no vs four options), token limit (512 vs 256), bfloat16 vs float16,
  library versions.

## Questions for the author to answer in their own words
1. Qwen can say whose viewpoint is asked but not answer from it. Where could that break down, and what would M3's probes show?
2. Does a higher image score on camera questions mean the model "sees" better, or only that its default matches the question?
3. Why might chain-of-thought help the woman's viewpoint but not the object's?
4. What would a fair reasoning test for LLaVA look like?
