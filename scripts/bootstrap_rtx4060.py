#!/usr/bin/env python3
"""Pre-Hackathon Bootstrapper for Local RTX 4060 (8GB VRAM) & On-Site Server GPUs.

Usage:
    # 1. Inspect available HuggingFace CAD datasets & models without downloading heavy weights:
    python scripts/bootstrap_rtx4060.py --mode inspect

    # 2. Download Text2CAD-Bench (600 curated L1-L4 prompts + ground truth) for RAG & local testing:
    python scripts/bootstrap_rtx4060.py --mode datasets

    # 3. Download RTX 4060 2B Open-Weight Specialist (`maksimko123/cadrille-rl` or `kulibinai/cadevolve-rl1`):
    python scripts/bootstrap_rtx4060.py --mode models --model maksimko123/cadrille-rl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from forgecad.datasets.hf_bootstrapper import (
    RECOMMENDED_DATASETS,
    RECOMMENDED_MODELS_RTX4060,
)

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "hf_cache"


def main() -> None:
    parser = argparse.ArgumentParser(description="ForgeCAD Dataset & Model Bootstrapper")
    parser.add_argument(
        "--mode",
        choices=["inspect", "datasets", "models"],
        default="inspect",
        help="Action to perform",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="maksimko123/cadrille-rl",
        help="HuggingFace model repo_id to download in 'models' mode",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(_DEFAULT_CACHE_DIR),
        help="Target directory for downloaded assets",
    )
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    if args.mode == "inspect":
        report = {"datasets": [], "rtx4060_models": [], "server_models": []}
        for ds in RECOMMENDED_DATASETS:
            rid = ds["repo_id"]
            try:
                files = api.list_repo_files(repo_id=rid, repo_type="dataset")
                report["datasets"].append({**ds, "reachable": True, "file_count": len(files), "sample_files": files[:10]})
            except Exception as exc:
                report["datasets"].append({**ds, "reachable": False, "error": str(exc)})

        for m in RECOMMENDED_MODELS_RTX4060:
            rid = m["repo_id"]
            try:
                files = api.list_repo_files(repo_id=rid, repo_type="model")
                report["rtx4060_models"].append({**m, "reachable": True, "file_count": len(files), "sample_files": files[:10]})
            except Exception as exc:
                report["rtx4060_models"].append({**m, "reachable": False, "error": str(exc)})

        out_file = cache_dir / "hf_ecosystem_manifest.json"
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))

    elif args.mode == "datasets":
        target = cache_dir / "Text2CAD-Bench"
        print(f"Downloading AICAD/Text2CAD-Bench metadata & prompts to {target}...")
        snapshot_download(
            repo_id="AICAD/Text2CAD-Bench",
            repo_type="dataset",
            local_dir=str(target),
            allow_patterns=["*.json", "*.jsonl", "*.csv", "*.txt", "*.md", "*.py"],
        )
        print("Done!")

    elif args.mode == "models":
        target = cache_dir / args.model.replace("/", "__")
        print(f"Downloading model {args.model} to {target}...")
        snapshot_download(
            repo_id=args.model,
            repo_type="model",
            local_dir=str(target),
        )
        print("Done!")


if __name__ == "__main__":
    main()
