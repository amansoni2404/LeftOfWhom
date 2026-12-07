# M4 steering and side-effect section: outline and verified facts

Working notes, not final paper prose. All test numbers from `results/m4_analysis.md` (`forest_test`: 5,182 items; `side_effects_test`: 400 items). Intervals on FoREST are 95% scenario-level bootstrap CIs (2,000 samples); paired comparisons use exact McNemar with Holm correction over the 60 model x slice x comparison tests. Cite with shared keys (`REF_FOREST`, `REF_CAA`, `REF_ITI`).

## 1. Setup
- Models: `Qwen/Qwen2.5-7B-Instruct` (28 layers), `meta-llama/Llama-3.1-8B-Instruct` (32 layers), `mistralai/Mistral-7B-Instruct-v0.3` (32 layers), `float16`, matching M1 and M3's pinned revisions.
- Steering direction (`v_l = mean(intrinsic) - mean(relative)`): computed from `forest_train` clear items with an intrinsic front (`with_intrinsic_front`; n = 10,032 across 2,611 scenarios) at the final `"Answer:"` token, matching M1's `standard` prompt (`REF_CAA`, `REF_ITI`).
- Intervention: single-layer residual-stream hook `h'_l = h_l + alpha * v_l` applied at the `"Answer:"` token; `alpha = 0` matches M1's `standard` test predictions on `0.9985` (Qwen), `0.9967` (Llama), and `0.9994` (Mistral) of items.
- Side-effect set (400 items per split, disjoint `dev` and `test`): 200 FoREST `without_intrinsic_front` items + 200 4-way general science items from `ARC-Easy` (`seed=595`).
- Tuning strictly on `forest_dev` (512-item subset) + `side_effects_dev`; `forest_test` and `side_effects_test` run once on the chosen `(layer, alpha)`.

## 2. Dev tuning and side-effect trade-off (RQ4)
- Chosen `(layer, alpha)` under `uniform` steering:
  - Qwen: **Layer 20, `alpha = +5.0`** (`0.6387 -> 0.7109`, `+0.0722`; `ARC-Easy` `0.950 -> 0.965`).
  - Llama: **Layer 15, `alpha = +6.0`** (`0.3789 -> 0.5996`, `+0.2207`; `ARC-Easy` `0.955 -> 0.960`).
  - Mistral: **Layer 16, `alpha = +3.0`** (`0.5918 -> 0.6250`, `+0.0332`; `ARC-Easy` `0.900 -> 0.900`).
- Trade-off boundary on Llama Layer 15 (`alpha = 6 -> 8 -> 10 -> 12`): FoREST dev climbs `0.5996 -> 0.6211 -> 0.6289 -> 0.6426`, while `ARC-Easy` drops `0.960 -> 0.940 -> 0.920 -> 0.830` (`-0.125` at `alpha = 12`). On Mistral Layer 16, pushing `alpha > 3.0` (`4 -> 8`) lowers both FoREST (`0.6250 -> 0.5547`) and side effects (`0.9400 -> 0.9025`).
- Figure: `m4_fig_dev_curves`.

## 3. Test results: steering vs. baseline and M1 prompting (RQ4)
- Overall `forest_test` accuracy (`baseline -> M4 steered`, paired diff [95% CI], Holm `p`):
  - **Qwen:** `0.6874 -> 0.7391` (`+0.0517 [+0.0423, +0.0618]`, `p = 2.415e-28`).
  - **Llama:** `0.4278 -> 0.6366` (`+0.2088 [+0.1949, +0.2224]`, `p = 5.216e-169`).
  - **Mistral:** `0.6015 -> 0.6538` (`+0.0523 [+0.0426, +0.0621]`, `p = 1.690e-26`).
- Steering outperforms M1's best prompting variant (`viewpoint_first`) on all three models on `forest_test`:
  - Qwen: `0.7391 vs. 0.6519` (`+0.0872 [+0.0724, +0.1021]`, `p = 1.365e-32`).
  - Llama: `0.6366 vs. 0.5768` (`+0.0598 [+0.0432, +0.0763]`, `p = 1.209e-10`).
  - Mistral: `0.6538 vs. 0.4685` (`+0.1853 [+0.1690, +0.2012]`, `p = 6.185e-147`).
- Held-out `side_effects_test` (`baseline -> M4 steered`):
  - Overall (400 items): Qwen `0.9425 -> 0.9800`, Llama `0.8400 -> 0.9450`, Mistral `0.9400 -> 0.9375`.
  - `ARC-Easy` (200 items): Qwen `0.9700 -> 0.9750`, Llama `0.9200 -> 0.9250`, Mistral `0.8950 -> 0.8900` (no degradation).
  - `spatial_nofront` (200 items): Qwen `0.9150 -> 0.9850`, Llama `0.7600 -> 0.9650`, Mistral `0.9850 -> 0.9850`.
- Figure: `m4_fig_test_comparison`.

## 4. Mechanism: direct-reading alignment vs. viewpoint conversion
- Across all three models, M4 steering improves **`no_transform`** accuracy and **`echo_rate`** while **`transform`** (viewpoint conversion) accuracy drops slightly or significantly:
  - Qwen: `no_transform` `0.8307 -> 0.9145` (`+0.0837`), `transform` `0.1623 -> 0.1458` (`-0.0165`, `p = 0.742`), `echo_rate` `0.7810 -> 0.8680`.
  - Llama: `no_transform` `0.4377 -> 0.7913` (`+0.3536`), `transform` `0.2443 -> 0.1103` (`-0.1340`, `p = 1.214e-21`), `echo_rate` `0.3836 -> 0.7460`.
  - Mistral: `no_transform` `0.7182 -> 0.7935` (`+0.0753`), `transform` `0.1395 -> 0.1292` (`-0.0102`, `p = 0.866`), `echo_rate` `0.6833 -> 0.7532`.
- On clear items (`n = 3,526`), `neither` (invalid-axis) answers fall sharply: Qwen `503 -> 179`, Llama `1,587 -> 605`, Mistral `873 -> 597`.
- Frame-targeted steering (`+alpha` for `intrinsic`, `-alpha` for `relative`) yields minimal dev gains (`+0.0078` Qwen, `+0.0195` Llama, `+0.0020` Mistral), confirming that `v_l` acts primarily as a uniform direct-reading / invalid-answer-suppression direction rather than a per-item frame switch.
- Figure: `m4_fig_mechanism`.

## 5. Cross-check with M3 linear probes
- **Layer alignment (`block_index = m3_layer - 1`):** M4's dev-selected steering layers (`L20` Qwen, `L15` Llama, `L16` Mistral) sit directly at or adjacent to M3's peak FoREST probe layers (`L20`/`L22` Qwen, `L14` Llama, `L15`/`L19` Mistral).
- **Direction cosine similarity:**
  - `cos(M3 forest_intended diff_means, M4 diff_means) = 1.0000` at all layers across all three models.
  - `cos(M3 W, M4 diff_means)` reaches `0.7357` (Qwen L16), `0.6927` (Llama L10), `0.6781` (Mistral L12) for `forest_intended`, and `0.5900` / `0.5201` / `0.5776` for `synthetic_intended`, whereas `forest_implied_all` `W` is near-orthogonal (`mean cos = 0.0144` Qwen, `0.0043` Llama, `0.0163` Mistral).
- **Steering with M3 probe weights `W` (norm-matched to M4 `diff_means`) on `forest_test`:**
  - Qwen (`forest_intended`, L20, `a=+3.0`, `uniform`): `0.6976` (`+0.0102` vs baseline, `p = 1.114e-05`; `-0.0415` below M4 `diff_means`).
  - Llama (`synthetic_intended`, L13, `a=-5.0`, `uniform`): `0.4597` (`+0.0318` vs baseline, `p = 7.332e-15`; `-0.1770` below M4 `diff_means`).
  - Mistral (`forest_intended`, L15, `a=-5.0`, `uniform`): `0.6223` (`+0.0208` vs baseline, `p = 5.248e-11`; `-0.0315` below M4 `diff_means`).
- Figure: `m4_fig_m3_cosine`.

## 6. Limitations to state
- Steering was tested on text LLMs only (FoREST, no absolute frame, no VLM COMFORT steering).
- Dev tuning used a fixed 512-item subset of `forest_dev` and targeted middle-to-late decoder layers (`[8..24]` for Qwen; M3-guided windows for Llama/Mistral) rather than all layers exhaustively.
- Steering hooks intervened only at the final `"Answer:"` token under forced-choice scoring with M1's `standard` prompt; free-text generation under steering was not evaluated.
- Positive `uniform` steering gains stem from suppressing `neither` errors and boosting `no_transform` / echoing rather than solving `transform` (viewpoint conversion).
