# Left of Whom?

Frame-of-reference (FoR) behavior, linear probing and activation steering in LLMs and VLMs.
CSE 595 final project. Full plan: [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## Layout

```
configs/            shared.yaml (team contract) + one config per member experiment
data/               raw/ and processed/ (not committed), splits/ (committed)
src/leftofwhom/
  common/           shared contract: labels, config loading, seeding, results CSV format
  m1_prompting/     M1: text LLMs on FoREST, prompting (RQ1, RQ4)
  m2_vlm/           M2: VLMs on COMFORT, image vs text-only (RQ1, RQ2)
  m3_probing/       M3: synthetic set, hidden states, layer-wise probes (RQ3)
  m4_steering/      M4: steering directions, sweeps, side effects (RQ4)
scripts/mN/         entry points per member
results/            results/<member>_<experiment>_<model>.csv
figures/            mN_* figures
notebooks/          exploration (not the source of reported numbers)
report/             draft sections
tests/
```

Each member owns their `mN` folders. `common/` and `configs/shared.yaml` change only by team agreement.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Results format

Required columns: `model, item_id, frame, object_type, prediction, gold`.
Optional: `split, prompt_variant, seed, mode, raw_output`. Use `leftofwhom.common.results.write_results`.
