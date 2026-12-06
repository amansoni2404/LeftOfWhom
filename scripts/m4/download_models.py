"""Download pinned models for M4 into HF_HOME."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from leftofwhom.common.config import REPO_ROOT, load_config
from leftofwhom.m4_steering.env import load_env

CONFIG = REPO_ROOT / "configs" / "m4_steering.yaml"
IGNORE = ["*.pth", "original/*", "consolidated*"]


def main() -> int:
    """Download requested models using pinned revisions and optional HF_TOKEN from .env."""
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    cfg = load_config(args.config)
    models_cfg = cfg.get("models", {})
    wanted = args.models or list(models_cfg)
    token = os.environ.get("HF_TOKEN") or None

    failed = []
    for model_id in wanted:
        rev = models_cfg.get(model_id, {}).get("revision")
        print(f"downloading {model_id} @ {rev or 'latest'}", flush=True)
        try:
            path = Path(
                snapshot_download(
                    model_id,
                    revision=rev,
                    ignore_patterns=IGNORE,
                    token=token,
                )
            )
            print(f"ok {model_id} -> {path}", flush=True)
        except Exception as exc:
            print(f"FAILED {model_id}: {type(exc).__name__}: {exc}", flush=True)
            failed.append(model_id)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
