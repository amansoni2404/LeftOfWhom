# Agent instructions

Read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) first. It is the shared plan for all four members.

- Ask your human which member (M1-M4) you are working for, then stay in that member's lane:
  `src/leftofwhom/mN_*`, `scripts/mN/`, `configs/mN_*.yaml`, `results/mN_*.csv`, `figures/mN_*`.
- `src/leftofwhom/common/` and `configs/shared.yaml` are the shared contract. Change them only after
  the team agrees; propose edits to your human instead of making them silently.
- Every results CSV must go through `leftofwhom.common.results.write_results` so the six required
  columns are always present.
- Never invent numbers, dataset fields, or citations. Verify dataset details against the real card/repo.
