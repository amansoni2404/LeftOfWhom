# M3: Synthetic set and linear probing

Templated synthetic generator, hidden-state extraction, layer-wise logistic-regression probes with control tasks and selectivity. Answers RQ3.

- `synthetic.py`: the synthetic frame-of-reference set (minimal pairs over cue frame; labels from M1's FoREST geometry).
- `extract.py`: per-layer residual-stream vectors at the answer and context-end positions, plus the model's own answer (M1's `standard` prompt and scoring).

Run instructions: `scripts/m3/README.md`. Plan: PROJECT_CONTEXT.md section 6.
