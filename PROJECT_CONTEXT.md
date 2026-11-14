# CSE 595 Final Project: "Left of Whom?" (shared context for all team agents)

This file is for Claude agents (or any coding assistant) working for one of the four team members. It explains the whole project and each person's task, so you can work on your own member's part without waiting on anyone and without breaking anyone else's. Put it in your repo root (as `CLAUDE.md`, `AGENTS.md`, or just read it first).

Last updated: Fri Nov 13, 2026. Source of truth for the plan: the team's proposal (Overleaf `proposal.tex`) and the split of work below. If this file disagrees with something your human tells you, follow your human and flag the difference.

## 1. Team and roles

| Member | Person | Workstream |
|---|---|---|
| **M1** | Aman | Text LLM behavior and prompting (FoREST) |
| **M2** | Sidharth | VLM track (COMFORT protocol) |
| **M3** | Sri Krishnan | Synthetic set and linear probing |
| **M4** | Shrey | Activation steering and side-effect evaluation |

Course: CSE 595 (Natural Language Processing), University of Michigan, Fall 2026. Team of four, graduate level. Grades can differ between teammates, so each person's work must be clearly their own and attributable.

## 2. The project in one paragraph

Spatial words such as "left of", "right of", "in front of" and "behind" are ambiguous without a frame of reference (FoR). The same scene can be described correctly in three frames:
- **Relative:** judged from an observer's viewpoint.
- **Intrinsic:** judged from the reference object's own orientation (a car has a front; a ball does not).
- **Absolute:** judged along a fixed direction (for example, north).

Models may default to one frame and answer confidently in the wrong one. Aggregate accuracy hides this. We (1) measure which frame LLMs and VLMs use and when they get it wrong, (2) test whether the frame is linearly decodable from hidden states, and (3) test whether viewpoint-first prompting or activation steering reduces errors without hurting other abilities.

## 3. Research questions

- **RQ1:** Which frame do LLMs and VLMs default to, and how does this depend on the object (with or without an intrinsic front) and on contextual cues?
- **RQ2:** Do text-only and image-plus-text models make the same kinds of FoR errors?
- **RQ3:** Is the frame of reference linearly represented in intermediate layers, and at which layers?
- **RQ4:** Can prompting or steering along a probed direction fix FoR errors without degrading unrelated spatial and general abilities?

### Which experiment answers which question

| RQ | Owner(s) | Experiment | Evidence |
|---|---|---|---|
| RQ1 | M1 (LLMs), M2 (VLMs) | FoREST on 2-4 open 7-8B LLMs; COMFORT-style items on 2 VLMs | Accuracy per frame, object type and cue strength; confusion matrix of the frame the answer implies vs the intended frame |
| RQ2 | M2 (primary), M1 (supporting) | Each VLM run image+text and text-only | Same model with and without the image is the controlled comparison. Comparing against M1's LLMs is supporting evidence only (different models) |
| RQ3 | M3 | Hidden states on synthetic set and FoREST items; per-layer logistic-regression probes with control tasks | Probe accuracy and selectivity per layer. Two probe targets: the intended frame and the frame the model's own answer implies |
| RQ4 | M1 and M2 (prompting), M4 (steering) | Viewpoint-first prompting vs standard and chain-of-thought; steering sweep with side-effect checks | Change in FoR accuracy per frame; accuracy on held-out unrelated questions. A gain counts only if side effects stay small |

Honest limits to state in the report: probing and steering are planned on text LLMs only, so RQ3 and RQ4 answers apply to LLMs unless a stretch goal on VLMs fits. Negative results (for example, steering gives no gain) are valid findings and must be reported as such.

## 4. Datasets and models

- **FoREST** (Premsri and Kordjamshidi, EMNLP 2025): text benchmark for spatial expressions under different frames of reference. Used by M1, M3 (later), M4.
- **COMFORT** protocol and data (Zhang et al., ICLR 2025, "Do Vision-Language Models Represent Space and How?"): vision-language setting. Used by M2.
- **Synthetic templated set** built by M3: controlled objects, orientations and cues, with clean labels for probing. Disjoint splits from anything used for steering tuning.
- **Models:** open-weight 7B-8B LLMs and VLMs, in half precision, on the university GPU cluster. Hidden-state access is required for M3 and M4.

Note for agents: the descriptions of FoREST and COMFORT above come from the course description. Before relying on a field name, split, or label scheme, read the actual dataset card or repository and tell your human if something differs.

## 5. Shared contract (every member follows this so nobody blocks anyone)

Agree these on one page and fill in the blanks (humans: replace the TBD entries once decided; agents: ask if they are still TBD before assuming):

| Item | Value |
|---|---|
| Model list (LLMs) | TBD (2-4 open 7-8B models) |
| Model list (VLMs) | TBD (2 models) |
| Dev/test splits | TBD, fixed once, committed to the repo |
| Random seed | TBD, one global seed for splits; report others separately |
| Prompt template | TBD, one shared base template; each member's variants are layered on top |
| Frame labels | `relative`, `intrinsic`, `absolute` |
| Object type labels | e.g. `with_intrinsic_front`, `without_intrinsic_front` (confirm against the data) |

**Results format.** Every experiment writes a CSV with at least these columns:

`model, item_id, frame, object_type, prediction, gold`

Useful extra columns (add them, never drop the six above): `split, prompt_variant, seed, mode` (for VLMs: `image` or `text_only`), `raw_output`. Name files `results/<member>_<experiment>_<model>.csv`, for example `results/m1_zero_shot_llama.csv`.

Rules that keep the work independent:
- Do not edit another member's code, data or results. Read them if you need to; propose changes to your human.
- Do not wait for another member's output to start. Each workstream builds its own data, pipeline and baseline.
- The only planned dependencies are the two cross-checks at the end (section 7), and they run on finished outputs.

## 6. Workstreams

Hours are per person. Total about 36 hours each over three weeks (plus about 2 hours for the individual proposal reviews in week 1).

### M1 (Aman): Text LLM behavior and prompting

**Goal:** answer RQ1 for text LLMs and part of RQ4 (prompting).
**Data and models:** FoREST on 2-4 open 7-8B LLMs.
**Deliverables:** accuracy by frame and object type; frame confusion matrix; viewpoint-first vs chain-of-thought comparison; behavioral section of the report.

| Week | Tasks |
|---|---|
| Week 1 (Nov 9-15, 12 h) | Evaluation harness and FoREST loader (3); zero-shot baselines on 2 LLMs (5); per-frame and per-object accuracy (4) |
| Week 2 (Nov 16-22, 14 h) | Viewpoint-first and chain-of-thought prompting (6); 2 more models or ablations (4); frame confusion matrix (4) |
| Week 3 (Nov 23-30, 10 h) | Error analysis and figures, write-up of the behavioral section (6); reruns (4) |

Viewpoint-first prompting means the model must first state the viewpoint and frame ("From the car's perspective...") and only then answer.

### M2 (Sidharth): VLM track

**Goal:** answer RQ1 and RQ2 for VLMs, and apply viewpoint-first prompting to VLMs.
**Data and models:** COMFORT protocol on 2 VLMs, each run image+text and text-only.
**Deliverables:** VLM error profile; text-only vs image+text comparison; viewpoint-first prompting results for VLMs; write-up.

| Week | Tasks |
|---|---|
| Week 1 (12 h) | COMFORT data and VLM inference pipeline (5); baselines on 2 VLMs (7) |
| Week 2 (14 h) | Text-only vs image+text runs (8); viewpoint-first prompting for VLMs (6) |
| Week 3 (10 h) | Analysis, figures and write-up (6); reruns (4) |

Fallback: if a VLM will not run in time, drop to one VLM and spend the saved hours on the text-only comparison.

### M3 (Sri Krishnan): Synthetic set and probing

**Goal:** answer RQ3.
**Data and models:** own templated generator; hidden states from one LLM first, then FoREST items and a second model.
**Deliverables:** released synthetic set; layer-wise probe curves with control tasks and selectivity; write-up.

| Week | Tasks |
|---|---|
| Week 1 (12 h) | Synthetic generator with balanced frames, objects and cues (6); hidden-state extraction (6) |
| Week 2 (14 h) | Layer-wise probes with control tasks (9); probes on FoREST items and a second model (5) |
| Week 3 (10 h) | Probe analysis and figures (5); write-up (3); buffer (2) |

Method: extract hidden states at the answer position for every layer; train logistic-regression probes to predict (i) the intended frame and (ii) the frame implied by the model's own answer. Use control tasks with shuffled labels and report selectivity (real accuracy minus control accuracy) per layer. Keep probe training and steering tuning on disjoint splits.

### M4 (Shrey): Steering and side effects

**Goal:** answer RQ4 (steering) and compare against M3's probe direction.
**Data and models:** difference-of-means direction derived from contrastive FoREST train pairs (so M4 does not wait for M3's probe weights); M4's own held-out side-effect set.
**Deliverables:** per-frame gains; side-effect report; comparison with M3's probe direction; write-up.

| Week | Tasks |
|---|---|
| Week 1 (12 h) | Hook-based steering pipeline and FoREST-derived direction (6); side-effect set (3); no-steering baseline (3) |
| Week 2 (14 h) | Layer and strength sweep on the dev split (8); per-frame gains (6) |
| Week 3 (10 h) | Side-effect analysis (4); compare with M3's probe direction (3); write-up (3) |

Method: at layer `l`, add a scaled direction to the residual stream, `h'_l = h_l + alpha * v_l`. Tune `alpha` on the dev split only. Report FoR accuracy together with accuracy on held-out unrelated spatial and general questions.

Fallback: if steering gives no gain, report it as a negative result together with the side-effect analysis. M3's probing results still carry the project.

## 7. Timeline and checkpoints

| Date | Checkpoint |
|---|---|
| Fri Nov 13 | Every baseline runs end to end on a small subset |
| Mon Nov 16, 11:59 PM | Individual review of two assigned proposals due (OpenReview). See the AI-use rule in section 9 |
| Fri Nov 20 | Skeleton results table with real numbers from each person |
| Nov 23-25 | Two cross-checks on finished outputs: **M1 and M2** (LLM vs VLM) and **M3 and M4** (probe direction vs steering direction: cosine similarity, and steering with each) |
| Thu Nov 26 | Thanksgiving; lighter week |
| Mon Nov 30 | Freeze experiments; each person's draft section done (Nov 28-30 is the buffer) |
| Dec 1-6 | Slides, built from the drafts |
| Mon Dec 7 and Wed Dec 9 | In-class presentations; everyone attends both sessions |
| Fri Dec 11, 11:59 PM | Individual review of the same two projects' presentations due |
| Wed Dec 16, 11:59 PM | Final report (ACL final format) on OpenReview and Canvas. The course PDF calls this date "Friday", but Dec 16, 2026 is a Wednesday, so confirm with the instructors |

Team syncs: two 30-minute meetings a week (for example Tuesday and Friday).

Compute: M2, M3 and M4 need the GPUs most. A rough guess is 15-25 GPU-hours each; check this against the cluster quota and stagger long jobs across the week.

## 8. Risks

- Steering helps one frame and hurts another: report honestly; the diagnostic analysis is valuable even without gains.
- Probes reflect surface cues instead of the frame: control tasks and the synthetic set exist to catch this.
- GPU time is limited: start with the smallest models and extend only if time allows.
- Variability: where decoding is sampled, use several seeds or bootstrap confidence intervals so small gaps are not over-interpreted.

## 9. Rules for agents

1. **Stay in your member's lane** (section 6). If a task seems to need another member's output, find a way to build it independently or ask your human.
2. **Never invent numbers, results, citations or dataset details.** If you do not know, say so. Unverified claims stay out of the report.
3. **Citations:** the proposal uses placeholder keys (`REF_FOREST`, `REF_COMFORT`, `REF_PSYCHOMETRIC`, `REF_LINEAR_VLM`, `REF_GURNEE`, `REF_SPARTQA`, `REF_VSR`, `REF_ITI`, `REF_STEPGAME`, `REF_CONTROL_TASKS`, `REF_CAA`). The humans fill the real BibTeX entries from official DOIs. Do not add bibliography entries yourself, and use the same key names.
4. **Anonymity:** the proposal and any review-format paper must not contain names or affiliations. Use "Member 1-4" or nothing in those files. Team ID goes in the title.
5. **Course AI-use policy:** AI tools may be used for grammar checks and for the student's own understanding. Do not paste other teams' proposals or presentations into an AI tool, and do not draft the peer reviews (due Nov 16 and Dec 11). If your human asks for help on a peer review, remind them of the policy.
6. **Report negative and null results as findings.** Do not tune until a result looks good; tune only on the dev split and keep test untouched until the end.
7. **Reproducibility:** fix seeds, log model names and exact versions, commit configs and prompts, and write results in the shared CSV format.
8. **Do not edit the shared Overleaf proposal** unless your human asks; it is already submitted. The final report will be written later in the ACL final format.
9. When something in this file looks out of date (dates, models, splits), tell your human and suggest the edit instead of silently working around it.
