# M2: VLM track

COMFORT protocol on 2 VLMs, each run image+text and text-only. Answers RQ1/RQ2 for VLMs, plus
viewpoint-first prompting for VLMs (RQ4). How to run: [scripts/m2/README.md](../../../scripts/m2/README.md).

- `comfort.py` COMFORT loader, yes/no labels per viewpoint, viewpoint-neutral text description, splits
- `prompts.py` standard / chain-of-thought / viewpoint-first
- `models.py` batched VLM generation and P(yes)
- `metrics.py` COMFORT's soft error, implied frame, AUC, scene-level bootstrap
