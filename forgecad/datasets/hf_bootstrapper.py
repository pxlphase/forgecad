"""Pre-Hackathon Dataset & Open-Weight Model Bootstrapper (RTX 4060 8GB VRAM + Server GPU Profiles).

Catalogs the exact public HuggingFace repositories from 2025-2026 CAD literature and provides
automated download/indexing utilities so you can stage weights and RAG corpora locally or on
your 5TB Google Drive (`TOY/` folder) before the hackathon begins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


RECOMMENDED_DATASETS: List[Dict[str, str]] = [
    {
        "repo_id": "AICAD/Text2CAD-Bench",
        "paper": "Text2CAD-Bench (May 2026, arXiv:2605.18430)",
        "size_est": "~45 MB",
        "purpose": "600 human-curated parametric CAD models across L1-L4 difficulty with dual-style prompts (beginner geometric + expert procedural). Ideal for RAG indexing & local evaluation.",
    },
    {
        "repo_id": "kulibinai/cadevolve",
        "paper": "CADEvolve (Feb 2026, arXiv:2602.16317)",
        "size_est": "~120 MB (G-tier generators) / ~15 GB (full renders)",
        "purpose": "7,945 evolved parametric CadQuery generators (CADEvolve-G) covering revolve, sweep, loft, fillets, and hole patterns.",
    },
    {
        "repo_id": "kulibinai/cadena-bench",
        "paper": "CADENA (Aug 2026, arXiv:2608.00799)",
        "size_est": "~250 MB",
        "purpose": "3,396 real mechanical parts across 6 industrial part families for testing reverse engineering.",
    },
]

# Models that fit comfortably on your local RTX 4060 (8GB VRAM) in BF16/FP16 (~4.2 GB VRAM) or 4-bit (~1.8 GB)
RECOMMENDED_MODELS_RTX4060: List[Dict[str, str]] = [
    {
        "repo_id": "maksimko123/cadrille-rl",
        "backbone": "Qwen2-VL-2B (~4.2 GB VRAM in BF16)",
        "modalities": "Point Cloud + Multi-view Image + Text -> CadQuery",
        "paper": "cadrille: Multi-modal CAD Reconstruction with Online RL (arXiv:2505.22914)",
    },
    {
        "repo_id": "kulibinai/cadevolve-rl1",
        "backbone": "Qwen2-VL-2B (~4.2 GB VRAM in BF16)",
        "modalities": "Multi-view Image -> Full-operator CadQuery",
        "paper": "CADEvolve: Creating Realistic CAD via Program Evolution (arXiv:2602.16317)",
    },
    {
        "repo_id": "kulibinai/cadreasoner",
        "backbone": "Qwen2-VL-2B (~4.2 GB VRAM in BF16)",
        "modalities": "Target Render + Current Prediction Render -> Refined CadQuery",
        "paper": "CADReasoner: Iterative Program Editing for CAD Reverse Engineering (CVPR 2026)",
    },
    {
        "repo_id": "kulibinai/cadena",
        "backbone": "Qwen2-VL-2B (~4.2 GB VRAM in BF16)",
        "modalities": "Stepwise 3D Mesh / Point Cloud -> Operation-by-Operation CadQuery",
        "paper": "CADENA: Stepwise CAD Reverse Engineering (arXiv:2608.00799)",
    },
]

# Models for larger on-site hackathon GPUs (e.g., NVIDIA A100 / H100 / L40S 24GB-80GB VRAM)
RECOMMENDED_MODELS_SERVER_GPU: List[Dict[str, str]] = [
    {
        "repo_id": "anniedoris/CAD-Coder",
        "backbone": "LLaVA / Qwen2.5-VL-7B (~15 GB VRAM in BF16)",
        "modalities": "Single Image -> Editable CadQuery Python",
        "paper": "CAD-Coder: An Open-Source VLM for CAD Code Generation",
    },
    {
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "backbone": "7B Multimodal VLM (~15 GB VRAM in BF16, ~5.5 GB in AWQ 4-bit)",
        "modalities": " Blueprint OCR + Visual Critic + Multi-view Reasoning",
        "paper": "Qwen2.5-VL Technical Report",
    },
]


def download_hf_dataset_sample(
    repo_id: str = "AICAD/Text2CAD-Bench",
    local_dir: Path = Path("/home/antigravity/forgecad/data/hf_cache"),
) -> Dict[str, Any]:
    """List or download metadata/files from a HuggingFace dataset repository."""
    from huggingface_hub import HfApi

    api = HfApi()
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    info = {
        "repo_id": repo_id,
        "num_files": len(files),
        "sample_files": files[:25],
    }
    out_meta = local_dir / f"{repo_id.replace('/', '__')}_files.json"
    out_meta.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
