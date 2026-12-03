"""Download M3's models into $HF_HOME (run inside scripts/m3/slurm/setup.sbatch, not on a login node).

    python scripts/m3/download_models.py                            # all models in configs/m3_probing.yaml
    python scripts/m3/download_models.py Qwen/Qwen2.5-7B-Instruct   # a subset (revision still from the config)

Prints the resolved commit of every model, so it can be pinned in configs/m3_probing.yaml.
A model that fails (e.g. gated without access) is reported and skipped; the exit code is then 1.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "configs" / "m3_probing.yaml"
# Duplicate weight copies we never load (Llama original/*.pth, Mistral consolidated.safetensors).
IGNORE = ["*.pth", "original/*", "consolidated*"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="model ids (default: all in the config)")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    revisions = {m["id"]: m.get("revision") for m in cfg["models"]}
    wanted = args.models or list(revisions)
    unknown = [m for m in wanted if m not in revisions]
    if unknown:
        print(f"not in {CONFIG.name}: {unknown}", file=sys.stderr)
        return 1

    print(f"HF_HOME={os.environ.get('HF_HOME')}")
    failed = []
    for model in wanted:
        rev = revisions[model]
        print(f"\n-- {model} (revision: {rev or 'latest'})", flush=True)
        try:
            path = Path(snapshot_download(model, revision=rev, ignore_patterns=IGNORE))
        except Exception as e:  # gated/no access, network, disk: report and continue
            print(f"FAILED {model}: {type(e).__name__}: {e}", flush=True)
            failed.append(model)
            continue
        size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        print(f"ok {model}\n   commit {path.name}\n   {size / 1e9:.1f} GB at {path}", flush=True)

    if failed:
        print(f"\nFailed: {failed}")
        return 1
    print("\nAll models downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
