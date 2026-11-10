"""Multi-Provider Free Cloud & Local RTX 4060 LLM/VLM Connector + Self-Correcting CAD Synthesis & NL Delta Editor.

Supports 6 zero-cost / local / custom OpenAI-compatible providers out of the box:
1. `pollinations_free`: Zero-API-key cloud endpoint (`https://text.pollinations.ai/openai/chat/completions`,
   models: `openai`, `qwen-coder`, `deepseek`, `mistral`).
2. `ollama_local`: Local Ollama server (`http://127.0.0.1:11434/v1`) with `detect_ollama_models()`
   querying `/api/tags` and RTX 4060 (8GB VRAM) recommended models:
   - `qwen2.5-coder:7b`
   - `deepseek-coder-v2:16b-lite-instruct-q4_0`
   - `llama3.2-vision:11b`
3. `gemini_free`: Google AI Studio Free Tier (`https://generativelanguage.googleapis.com/v1beta/openai`,
   model: `gemini-2.5-flash`).
4. `groq_free`: Groq Cloud Free Tier (`https://api.groq.com/openai/v1`,
   models: `llama-3.3-70b-versatile`, `qwen-qwq-32b`).
5. `openrouter_free`: OpenRouter Free Models (`https://openrouter.ai/api/v1`,
   models: `qwen/qwen-2.5-coder-32b-instruct:free`, `deepseek/deepseek-chat-v3-0324:free`,
   `meta-llama/llama-3.3-70b-instruct:free`).
6. `openai_custom`: Any custom OpenAI-compatible URL + API key (`vLLM`, `LM Studio`, `OpenAI`).

Also provides:
- `generate_with_self_correction(...)`: Generates parametric `CadQuery` (`PARAMS + build(p)`), normalizes
  raw LLM output, executes in the OpenCascade B-Rep sandbox (`execute_cad_script` + `inspect_shape` + `run_cad_tests`),
  and feeds Python tracebacks + B-Rep diagnostics back to the LLM for up to `max_attempts` self-correction rounds.
- `apply_nl_delta_offline(current_code, instruction)` & `chat_edit_cad_code(...)`: Conversational iterative
  3D CAD editing that deterministically updates `PARAMS` and/or appends boolean CSG features (`hole`, `boss`,
  `polar holes`, `corner holes`, `slot`, `keyway`, `fillet`, `chamfer`, `shell/hollow`, `scale`, `rotate`),
  with optional LLM self-correction and guaranteed offline fallback.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from forgecad.agent.standards_kb import compile_assertions_from_prompt
from forgecad.eval.cad_tests import run_cad_tests
from forgecad.kernel.inspector import inspect_shape
from forgecad.kernel.direct_ops import apply_direct_cad_operation
from forgecad.kernel.safe_cq import execute_cad_script


RTX_4060_RECOMMENDED_MODELS: List[Dict[str, str]] = [
    {
        "model": "qwen3:8b",
        "vram": "~5.2 GB (Q4_K_M)",
        "role": "2026 Flagship 8B Reasoning + Parametric CadQuery Synthesis",
        "pull_cmd": "ollama pull qwen3:8b",
    },
    {
        "model": "deepseek-r1:8b",
        "vram": "~5.0 GB (Q4_K_M)",
        "role": "DeepSeek-R1-0528-Qwen3-8B High-Reasoning CSG & B-Rep Traceback Repair",
        "pull_cmd": "ollama pull deepseek-r1:8b",
    },
    {
        "model": "qwen2.5-coder:7b",
        "vram": "~4.7 GB (Q4_K_M)",
        "role": "Ultra-Fast Local Parametric CadQuery Code Synthesis & Live Editing",
        "pull_cmd": "ollama pull qwen2.5-coder:7b",
    },
    {
        "model": "gemma3:4b",
        "vram": "~3.4 GB (Q4_K_M)",
        "role": "2026 Multimodal Vision + Code Model for Single-View Image to CAD",
        "pull_cmd": "ollama pull gemma3:4b",
    },
    {
        "model": "llama3.2-vision:11b",
        "vram": "~6.5 GB (Q4_K_M)",
        "role": "Multimodal Single-View Image & Orthographic Blueprint to CAD",
        "pull_cmd": "ollama pull llama3.2-vision:11b",
    },
]


HF_OPEN_WEIGHT_CAD_MODELS: List[Dict[str, Any]] = [
    {
        "repo_id": "TencentARC/Pixal3D",
        "name": "Tencent Pixal3D (SIGGRAPH 2026 — Pixel-Aligned 4-View to 3D)",
        "vram": "~12–16 GB (or ~7.5 GB Low-VRAM 1024 mode)",
        "gated": False,
        "modality": "1–4 Views -> Pixel-Aligned 3D Mesh / SDF",
        "role": "SIGGRAPH 2026 explicit ray back-projection 4-view to 3D generator (MIT License).",
        "description": "Explicitly lifts 2D multi-view pixel features into 3D volumes via ray back-projection for reconstruction-level fidelity.",
        "url": "https://huggingface.co/TencentARC/Pixal3D",
    },
    {
        "repo_id": "fenghora/SegviGen",
        "name": "SegviGen (SIGGRAPH 2026 — 3D Generative Part Segmentation)",
        "vram": "~8–12 GB VRAM (Fits 16–24 GB & 8 GB Low-VRAM)",
        "gated": False,
        "modality": "3D Mesh / Voxel -> Semantic Multi-Part Segmentation",
        "role": "SIGGRAPH 2026 3D part segmentation (+40% IoU over P3-SAM; interactive, full, & 2D-guided).",
        "description": "Repurposes 3D generative priors to colorize active voxels into distinct semantic sub-parts for per-part editing.",
        "url": "https://huggingface.co/fenghora/SegviGen",
    },
    {
        "repo_id": "huanngzh/mv-adapter",
        "name": "MV-Adapter (ICCV 2025 — Prompt/Image to 4-View 768x768)",
        "vram": "~7–10 GB VRAM (SDXL / Flux Multi-View Adapter)",
        "gated": False,
        "modality": "Prompt or Single Image -> 4 Orthogonal Views (Front/Back/Left/Right)",
        "role": "Generates geometry-consistent 768x768 4-view orthographic sheets to feed Pixal3D.",
        "description": "Plug-and-play multi-view adapter supporting Text-to-MultiView and Image-to-MultiView.",
        "url": "https://huggingface.co/huanngzh/mv-adapter",
    },
    {
        "repo_id": "tencent/Hunyuan3D-2mv",
        "name": "Tencent Hunyuan3D-2mv (Multi-View Shape DiT)",
        "vram": "~10–14 GB VRAM (Fits 16–24 GB Hackathon GPU)",
        "gated": False,
        "modality": "4 Views (Front/Left/Back/Right) -> Clean Watertight 3D Shape",
        "role": "Multi-view conditioned Diffusion Transformer for closed 3D geometry synthesis.",
        "description": "Fine-tuned Hunyuan3D-2 multi-view shape generator accepting front/back/left/right views.",
        "url": "https://huggingface.co/tencent/Hunyuan3D-2mv",
    },
    {
        "repo_id": "ADSKAILab/Zero-To-CAD-Qwen3-VL-2B",
        "name": "Zero-To-CAD Qwen3-VL-2B (Autodesk AI Lab, 2026)",
        "vram": "~4.2 GB VRAM (Fits RTX 4060 & Server GPU)",
        "gated": False,
        "modality": "Text + Image -> CadQuery Python",
        "role": "Autodesk 2026 VLM trained on 1M CadQuery scripts (Zero-To-CAD-1m).",
        "description": "Trained on ADSKAILab/Zero-To-CAD-1m (1M CadQuery scripts) for direct executable B-Rep synthesis.",
        "url": "https://huggingface.co/ADSKAILab/Zero-To-CAD-Qwen3-VL-2B",
    },
    {
        "repo_id": "filapro/cad-recode-v1.5",
        "name": "CAD-Recode v1.5 (ICCV 2025 Qwen2-1.5B PointCloud-to-CAD)",
        "vram": "~3.2 GB VRAM (Fits RTX 4060 & Server GPU)",
        "gated": False,
        "modality": "Segmented Part Point Cloud / Mesh -> CadQuery Python",
        "role": "Converts each SegviGen segmented sub-part into executable parametric CadQuery B-Rep code.",
        "description": "Compact 1.5B specialist translating 3D point clouds of parts into clean CadQuery scripts.",
        "url": "https://huggingface.co/filapro/cad-recode-v1.5",
    },
    {
        "repo_id": "gudo7208/CAD-Coder",
        "name": "CAD-Coder (NeurIPS 2025 GRPO RL Fine-Tuned)",
        "vram": "~14 GB fp16 (Native 16–24 GB GPU) / ~5.5 GB 4-bit",
        "gated": False,
        "modality": "Text -> CadQuery Python",
        "role": "NeurIPS 2025 GRPO RL-finetuned Text-to-CadQuery specialist.",
        "description": "Reinforcement-learning (GRPO) fine-tuned specialist for geometric accuracy in CadQuery.",
        "url": "https://huggingface.co/gudo7208/CAD-Coder",
    },
    {
        "repo_id": "mradermacher/berkelium-qwen3-32b-cadquery-v1-merged-GGUF",
        "name": "Berkelium Qwen3-32B CadQuery v1 (GGUF, Oct 2026)",
        "vram": "~18–20 GB Q4_K_M (Fits 24 GB GPU)",
        "gated": False,
        "modality": "Text -> Millimeter CadQuery Python",
        "role": "Qwen3-32B specialist fine-tuned on millimeter-scale CadQuery.",
        "description": "Qwen3-32B merged specialist trained specifically on millimeter-scale CadQuery modeling.",
        "url": "https://huggingface.co/mradermacher/berkelium-qwen3-32b-cadquery-v1-merged-GGUF",
    },
    {
        "repo_id": "google/gemma-3-12b-it",
        "name": "Gemma 3 12B Instruct Multimodal (Gated HF)",
        "vram": "~15 GB bf16 (24 GB GPU) / ~7.5 GB 4-bit (8 GB GPU)",
        "gated": True,
        "modality": "Image + Text -> CadQuery Python",
        "role": "Gated Google multimodal VLM for orthographic blueprint reasoning (requires HF_TOKEN).",
        "description": "Gated Google multimodal VLM; requires pasting your free HF_TOKEN (hf_...) in Model Hub.",
        "url": "https://huggingface.co/google/gemma-3-12b-it",
    },
    {
        "repo_id": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "name": "Llama 3.2 11B Vision Instruct (Gated HF)",
        "vram": "~14 GB bf16 (24 GB GPU) / ~6.8 GB 4-bit (8 GB GPU)",
        "gated": True,
        "modality": "Image + Text -> CadQuery Python",
        "role": "Gated Meta multimodal VLM for multi-view inspection (requires HF_TOKEN).",
        "description": "Gated Meta multimodal VLM; requires pasting your free HF_TOKEN (hf_...) in Model Hub.",
        "url": "https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct",
    },
]


FREE_LLM_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "pollinations_free": {
        "id": "pollinations_free",
        "name": "Pollinations Free Cloud (Zero API Key — Live)",
        "base_url": "https://text.pollinations.ai/openai",
        "default_model": "openai-fast",
        "models": ["openai-fast", "openai"],
        "requires_api_key": False,
        "env_key": "",
        "description": "Zero-key OpenAI-compatible reasoning cloud endpoint (verified HTTP 200 live).",
    },
    "ollama_local": {
        "id": "ollama_local",
        "name": "Local Ollama (RTX 4060 8GB VRAM)",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen3:8b",
        "models": [
            "qwen3:8b",
            "deepseek-r1:8b",
            "qwen2.5-coder:7b",
            "gemma3:4b",
            "llama3.2-vision:11b",
            "deepseek-coder-v2:16b-lite-instruct-q4_0",
        ],
        "requires_api_key": False,
        "env_key": "OLLAMA_HOST",
        "description": "100% local GPU inference on RTX 4060 via Ollama OpenAI-compatible endpoint.",
    },
    "gemini_free": {
        "id": "gemini_free",
        "name": "Google AI Studio Free Tier (Gemini 2.5 Flash)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "requires_api_key": True,
        "env_key": "GEMINI_API_KEY",
        "description": "Google AI Studio free-tier multimodal VLM + fast CadQuery synthesis.",
    },
    "groq_free": {
        "id": "groq_free",
        "name": "Groq Cloud Free Tier (LPU Ultra-Fast)",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "qwen-qwq-32b", "deepseek-r1-distill-llama-70b"],
        "requires_api_key": True,
        "env_key": "GROQ_API_KEY",
        "description": "Ultra-low-latency free tier on Groq LPU for instant CAD code generation & editing.",
    },
    "openrouter_free": {
        "id": "openrouter_free",
        "name": "OpenRouter Free Models (:free)",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "qwen/qwen3-32b:free",
        "models": [
            "qwen/qwen3-32b:free",
            "qwen/qwen-2.5-coder-32b-instruct:free",
            "deepseek/deepseek-chat-v3-0324:free",
            "deepseek/deepseek-r1:free",
            "meta-llama/llama-3.3-70b-instruct:free",
        ],
        "requires_api_key": True,
        "env_key": "OPENROUTER_API_KEY",
        "description": "OpenRouter community free tier for Qwen3-32B, Qwen2.5-Coder-32B, and DeepSeek-R1/V3.",
    },
    "openai_custom": {
        "id": "openai_custom",
        "name": "Custom OpenAI-Compatible Endpoint (vLLM / LM Studio / OpenAI)",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
        "models": ["gpt-4o", "o3-mini", "gpt-4.1"],
        "requires_api_key": True,
        "env_key": "OPENAI_API_KEY",
        "description": "Any custom OpenAI-compatible `/v1/chat/completions` server.",
    },
}


CAD_SYNTHESIS_SYSTEM_PROMPT = """You are ForgeCAD, an elite Principal Mechanical & Parametric CAD Engineer.
Write a 100% valid, watertight, parametric Python `CadQuery` script that builds the exact 3D solid requested.

CRITICAL RULES:
1. ALWAYS define a top-level `PARAMS = {...}` dictionary with float dimensions and a `def build(p=PARAMS): ...` function ending with `result = build(PARAMS)`.
2. Center the primary body at the global origin `(0, 0, 0)`.
3. Prefer using the pre-injected `fc` (`SafeCADHelper`) global-coordinate primitives so holes, bosses, and text engravings never suffer from 2D sketch-plane inversions:
   - `fc.box(dx, dy, dz, center=(cx, cy, cz))`
   - `fc.cylinder(radius, height, center=(cx, cy, cz), axis=(ax, ay, az), centered=True)`
   - `fc.cut_through_hole(part, diameter, center=(cx, cy, cz), axis=(ax, ay, az))`
   - `fc.cut_blind_hole(part, diameter, depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
   - `fc.cut_counterbore_global(part, hole_diameter, cbore_diameter, cbore_depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
   - `fc.polar_holes(part, bolt_circle_diameter, hole_diameter, count, center=(0,0,0), axis=(0,0,1))`
   - `fc.rect_holes(part, hole_diameter, x_spacing, y_spacing, nx, ny, center=(0,0,0), axis=(0,0,1))`
   - `fc.engrave_text(part, text="FORGECAD", font_size=10.0, depth=1.5, center=None, normal=(0,0,1), face="top")`
   - `fc.emboss_text(part, text="FORGECAD", font_size=10.0, height=2.0, center=None, normal=(0,0,1), face="top")`
4. Apply `.fillet(r)` or `.chamfer(d)` LAST after all boolean unions and cuts.
5. Output ONLY executable Python code inside a single ```python ... ``` block.
"""


def detect_ollama_models(base_url: str = "http://127.0.0.1:11434", timeout: float = 1.5) -> List[str]:
    """Query local Ollama `/api/tags` to list all installed models on the user's machine."""
    clean_root = base_url.rstrip("/")
    if clean_root.endswith("/v1"):
        clean_root = clean_root[:-3].rstrip("/")
    url = f"{clean_root}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "ForgeCAD/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return models
    except Exception:
        pass
    return []


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or raw LLM response."""
    if not text:
        return ""
    m = re.search(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Strip stray leading/trailing backticks if any
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return cleaned


def normalize_cadquery_code(raw_code: str) -> str:
    """Normalize raw LLM CadQuery code so it always has `import cadquery as cq`, `PARAMS`, `build(p)`, and `result`."""
    code = extract_python_code(raw_code)
    if not code:
        return ""

    if "import cadquery" not in code:
        code = "import cadquery as cq\nimport math\n\n" + code

    # If `PARAMS` is not defined, extract top-level scalar numeric variables or add a default PARAMS dict
    has_params = bool(re.search(r"^\s*PARAMS\s*=\s*\{", code, flags=re.MULTILINE))
    has_build = bool(re.search(r"^\s*def\s+build\s*\(", code, flags=re.MULTILINE))

    if not has_params:
        extracted_params: Dict[str, float] = {}
        for m in re.finditer(
            r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([-+]?\d+(?:\.\d+)?)\s*(?:#.*)?$",
            code,
            flags=re.MULTILINE,
        ):
            var_name = m.group(1)
            if var_name not in ("result", "part", "model", "solid", "shape", "r", "wp"):
                extracted_params[var_name] = float(m.group(2))
        params_json = json.dumps(extracted_params, indent=4)
        code = f"PARAMS = {params_json}\n\n" + code

    # Ensure `result` is assigned at the bottom if `def build` exists without `result =`
    if has_build and not re.search(r"^\s*result\s*=", code, flags=re.MULTILINE):
        code = code.rstrip() + "\n\nresult = build(PARAMS)\n"
    elif not has_build and not re.search(r"^\s*result\s*=", code, flags=re.MULTILINE):
        for cand in ("part", "model", "solid", "shape", "r", "wp"):
            if re.search(rf"^\s*{cand}\s*=", code, flags=re.MULTILINE):
                code = code.rstrip() + f"\n\nresult = {cand}\n"
                break

    return code


# ==============================================================================
# DETERMINISTIC NL DELTA EDITOR (`apply_nl_delta_offline`)
# ==============================================================================

PARAM_EDIT_ALIASES: Dict[str, List[str]] = {
    "length": [
        "length",
        "base_length",
        "outer_length",
        "top_length",
        "dim_x_or_d",
        "base_x",
        "outer_span_x",
        "shaft_length",
        "run_length",
        "arm_length",
        "arm_span",
    ],
    "width": [
        "width",
        "base_width",
        "outer_width",
        "top_width",
        "dim_y",
        "base_y",
        "width_y",
        "flange_width",
        "seat_width",
    ],
    "depth": [
        "depth",
        "seat_depth",
        "pocket_depth",
        "counterbore_depth",
        "keyway_depth",
        "groove_depth",
        "slot_depth",
        "width",
        "dim_y",
    ],
    "height": [
        "height",
        "total_height",
        "vertical_height",
        "height_z",
        "outer_height",
        "beam_height",
        "leg_height",
        "hub_height",
        "hub_total_height",
        "boss_height",
        "top_boss_h",
        "backrest_height",
        "cone_height",
    ],
    "thickness": [
        "thickness",
        "top_thickness",
        "wall_thickness",
        "flange_thickness",
        "web_thickness",
        "base_thickness",
        "seat_thickness",
        "face_width",
        "rim_width",
    ],
    "wall": [
        "wall_thickness",
        "web_thickness",
        "thickness",
    ],
    "diameter": [
        "outer_diameter",
        "flange_diameter",
        "diameter",
        "dim_x_or_d",
        "circum_diameter",
        "head_diameter",
        "shaft_diameter",
        "top_diameter",
        "bottom_outer_d",
        "pipe_outer_d",
    ],
    "bore": [
        "bore_diameter",
        "center_bore_d",
        "center_cut_d",
        "center_hole_d",
        "through_bore_d",
        "inner_bore_d",
        "bore_d",
        "axial_bore_d",
        "hole_diameter",
        " spout_inner_d",
    ],
    "hole": [
        "center_bore_d",
        "bore_diameter",
        "center_cut_d",
        "center_hole_d",
        "hole_diameter",
        "through_bore_d",
        "mount_hole_d",
        "bolt_hole_d",
        "corner_hole_d",
        "web_hole_d",
    ],
    "corner_hole": [
        "corner_hole_d",
        "mount_hole_d",
        "bolt_hole_d",
        "base_hole_d",
        "hole_d",
    ],
    "boss_diameter": [
        "top_boss_d",
        "hub_diameter",
        "boss_outer_d",
        "boss_d",
    ],
    "boss_height": [
        "top_boss_h",
        "hub_height",
        "boss_height",
        "boss_h",
    ],
    "fillet": [
        "fillet_radius",
        "corner_fillet",
        "outer_fillet",
        "fillet_r",
    ],
    "chamfer": [
        "chamfer_size",
        "chamfer_d",
        "tip_chamfer",
    ],
    "teeth": [
        "teeth_count",
    ],
    "fins": [
        "fin_count",
        "rib_count",
        "lobe_count",
        "tiers",
        "coil_count",
    ],
}


def _replace_params_in_code(code: str, new_params: Dict[str, float]) -> str:
    """Replace the `PARAMS = {...}` block in `code` with `new_params`."""
    formatted = json.dumps(
        {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in new_params.items()},
        indent=4,
    )
    if re.search(r"PARAMS\s*=\s*\{[^}]*\}", code):
        return re.sub(
            r"PARAMS\s*=\s*\{[^}]*\}",
            f"PARAMS = {formatted}",
            code,
            count=1,
        )
    return f"PARAMS = {formatted}\n\n" + code


def _append_post_op_to_code(code: str, op_lines: List[str]) -> str:
    """Append post-processing CadQuery operations onto `result` at the end of the script."""
    block = "\n".join(op_lines)
    if re.search(r"^\s*result\s*=\s*build\s*\(\s*PARAMS\s*\)", code, flags=re.MULTILINE):
        return code.rstrip() + "\n" + block + "\n"
    return code.rstrip() + "\nresult = build(PARAMS)\n" + block + "\n"


def apply_nl_delta_offline(
    current_code: str,
    instruction: str,
    selected_face: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, List[str]]:
    """Deterministic NL Delta Editor that edits `PARAMS` and/or adds structural CSG operations.

    Supports:
    - 3D text engraving & embossing (`engrave`, `emboss`, `carve`, `etch`, `stamp`, `write`, `label`, `word`, `text`)
      on any clicked 3D `selected_face` or named face (`top`, `bottom`, `front`, `back`, `left`, `right`).
    - Clicked-face aware direct operations (`hole`, `blind hole`, `counterbore`, `boss`, `pocket`, `slot`).
    - Any `PARAMS` dimension alias or structural feature addition.
    """
    base_code = normalize_cadquery_code(current_code)
    base_exec = execute_cad_script(base_code, tessellate=False)
    params: Dict[str, float] = copy.deepcopy(base_exec.params) if base_exec.params else {}

    bbox_dx, bbox_dy, bbox_dz = 80.0, 60.0, 20.0
    bbox_zmax, bbox_zmin = 10.0, -10.0
    if base_exec.success and base_exec.shape is not None:
        try:
            bb = base_exec.shape.BoundingBox()
            bbox_dx = float(bb.xlen)
            bbox_dy = float(bb.ylen)
            bbox_dz = float(bb.zlen)
            bbox_zmax = float(bb.zmax)
            bbox_zmin = float(bb.zmin)
        except Exception:
            pass

    inst = (instruction or "").strip()
    inst_low = inst.lower()
    logs: List[str] = []
    structural_ops: List[str] = []

    # Detect explicit face direction in instruction (`top`, `bottom`, `front`, `back`, `left`, `right`)
    detected_face_dir: Optional[str] = None
    for f_dir in ("top", "bottom", "front", "back", "left", "right"):
        if re.search(rf"\b{f_dir}\b\s*(?:face|side|surface|wall|plane)?", inst_low):
            detected_face_dir = f_dir
            break

    # 0. Parse 3D Text Engraving / Embossing (`engrave`, `emboss`, `carve`, `etch`, `inscribe`, `stamp`, `write`, `label`, `word`, `text`)
    is_text_op = bool(
        re.search(
            r"\b(?:engrave|engraving|emboss|embossing|carve|etch|inscribe|stamp|imprint|write|label)\b|\b(?:word|text)\b.*\b(?:face|side|surface|top|front|back|left|right|bottom)\b",
            inst_low,
        )
    )
    if is_text_op:
        is_emboss = any(w in inst_low for w in ("emboss", "raised text", "raised word", "extrude text", "extrude word"))
        # 1) Try quoted text first: "HELLO" or 'FORGE'
        m_quoted = re.search(r"[\"']([^\"']{1,24})[\"']", inst)
        word_str = ""
        if m_quoted:
            word_str = m_quoted.group(1).strip()
        else:
            # 2) Try word after keyword: e.g. "engrave FORGECAD on top", "engrave word TITAN on front"
            stop_words = {
                "some", "a", "an", "the", "word", "words", "text", "label", "name", "letters",
                "on", "onto", "into", "in", "to", "at", "certain", "selected", "this", "that",
                "face", "surface", "side", "plane", "wall", "top", "bottom", "front", "back",
                "left", "right", "here", "with", "of", "depth", "height", "size", "font", "mm",
                "part", "model", "object", "it", "please", "can", "you", "and", "or",
            }
            m_after = re.search(
                r"\b(?:engrave|emboss|carve|etch|inscribe|stamp|imprint|write|label|word|text)\b\s+(.*)",
                inst,
                flags=re.IGNORECASE,
            )
            if m_after:
                tokens = re.findall(r"[A-Za-z0-9_-]+", m_after.group(1))
                for tok in tokens:
                    if tok.lower() not in stop_words and not re.match(r"^\d+(?:\.\d+)?$", tok):
                        word_str = tok.upper()
                        break
        if not word_str:
            word_str = "FORGECAD"

        m_fsize = re.search(r"(?:font\s*size|text\s*size|size)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)", inst_low)
        m_fdepth = re.search(r"(?:depth|deep|height|thick)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)", inst_low)
        auto_size = round(max(6.0, min(bbox_dx, bbox_dy) * 0.18), 1)
        f_size = float(m_fsize.group(1)) if m_fsize else min(14.0, auto_size)
        f_depth = float(m_fdepth.group(1)) if m_fdepth else (2.0 if is_emboss else 1.5)

        op_name = "emboss_text" if is_emboss else "engrave_text"
        op_res = apply_direct_cad_operation(
            code=base_code,
            op_type=op_name,
            op_params={
                "text": word_str,
                "font_size": f_size,
                "depth": f_depth,
                "height": f_depth,
                "face": detected_face_dir or "top",
            },
            selected_face=selected_face,
        )
        if op_res.get("success"):
            base_code = op_res["code"]
            params = copy.deepcopy(op_res.get("params") or params)
            face_desc = (
                selected_face.get("face_id", "selected face")
                if selected_face
                else f"{(detected_face_dir or 'top').upper()} face"
            )
            logs.append(
                f"{'Embossed' if is_emboss else 'Engraved'} 3D text '{word_str}' on {face_desc} "
                f"(size={f_size} mm, {'height' if is_emboss else 'depth'}={f_depth} mm)"
            )
            return f"nl_delta_offline:{op_name}", base_code, logs

    # 0b. Parse Pocket / Recess / Cavity (`cut a pocket 25x20mm depth 5mm`)
    if any(w in inst_low for w in ("pocket", "recess", "cavity", "indent")):
        m_pdim = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:x|by|\*)\s*(\d+(?:\.\d+)?)", inst_low)
        m_pdep = re.search(r"(?:depth|deep)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*mm\s*deep", inst_low)
        pw = float(m_pdim.group(1)) if m_pdim else round(bbox_dx * 0.35, 1)
        pl = float(m_pdim.group(2)) if m_pdim else round(bbox_dy * 0.35, 1)
        pdep = float(m_pdep.group(1) or m_pdep.group(2)) if m_pdep else 5.0
        op_res = apply_direct_cad_operation(
            code=base_code,
            op_type="cut_pocket",
            op_params={"width": pw, "length": pl, "depth": pdep, "face": detected_face_dir or "top"},
            selected_face=selected_face,
        )
        if op_res.get("success"):
            base_code = op_res["code"]
            params = copy.deepcopy(op_res.get("params") or params)
            logs.append(f"Cut rectangular pocket ({pw} x {pl} x {pdep} mm)")

    # 1. Direct match against any exact key in `PARAMS` (e.g. "top_boss_d to 35" or "leg_height = 80")
    for k in list(params.keys()):
        k_words = k.lower().replace("_", r"[\s_]+")
        m_exact = re.search(
            rf"\b{k_words}\b\s*(?:to|of|=|:|is|at)?\s*(\d+(?:\.\d+)?)",
            inst_low,
        )
        if m_exact:
            new_val = float(m_exact.group(1))
            old_val = params[k]
            params[k] = new_val
            logs.append(f"Updated parameter `{k}`: {old_val} -> {new_val}")

    # 2. Parse Boss / Cylinder-on-top additions or edits first so boss diameter/height don't overwrite base diameter/height!
    boss_mentioned = any(
        w in inst_low
        for w in ("boss", "cylinder on top", "pillar on top", "turret", "neck on top", "cylindrical boss", "extrude cylinder")
    )
    if boss_mentioned:
        m_bd = re.search(
            r"(?:boss|cylinder|pillar|turret|neck)[^,;.]*?(?:diameter|od|ø)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*mm\s*(?:diameter\s+)?(?:cylindrical\s+)?boss",
            inst_low,
        )
        m_bh = re.search(
            r"(?:boss|cylinder|pillar|turret|neck)[^,;.]*?(?:height|high|tall|h)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)",
            inst_low,
        )
        bd_val = float(m_bd.group(1) or m_bd.group(2)) if m_bd else round(min(bbox_dx, bbox_dy) * 0.45, 2)
        bh_val = float(m_bh.group(1)) if m_bh else round(max(15.0, bbox_dz * 0.6), 2)

        if selected_face is not None or (detected_face_dir and detected_face_dir != "top"):
            op_res = apply_direct_cad_operation(
                code=base_code,
                op_type="extrude_boss",
                op_params={"diameter": bd_val, "height": bh_val, "face": detected_face_dir or "top"},
                selected_face=selected_face,
            )
            if op_res.get("success"):
                base_code = op_res["code"]
                params = copy.deepcopy(op_res.get("params") or params)
                logs.append(f"Extruded cylindrical boss on target face (Ø={bd_val} mm, height={bh_val} mm)")
        elif "has_top_boss" in params or "top_boss_d" in params:
            if "has_top_boss" in params:
                params["has_top_boss"] = 1.0
            if "top_boss_d" in params:
                params["top_boss_d"] = bd_val
            if "top_boss_h" in params:
                params["top_boss_h"] = bh_val
            logs.append(f"Enabled parametric top boss (`top_boss_d={bd_val}`, `top_boss_h={bh_val}`)")
        elif "hub_diameter" in params and "hub_height" in params:
            params["hub_diameter"] = bd_val
            params["hub_height"] = bh_val
            logs.append(f"Updated hub/boss (`hub_diameter={bd_val}`, `hub_height={bh_val}`)")
        else:
            params["added_boss_d"] = bd_val
            params["added_boss_h"] = bh_val
            structural_ops.append(
                "result = result.union(fc.cylinder("
                "radius=PARAMS['added_boss_d'] / 2.0, "
                "height=PARAMS['added_boss_h'], "
                f"center=(0.0, 0.0, {bbox_zmax:.3f} + PARAMS['added_boss_h'] / 2.0 - 0.2), "
                "centered=True))"
            )
            logs.append(f"Added cylindrical boss on top (Ø={bd_val} mm, height={bh_val} mm)")

    # 3. Parse Corner / Mounting Holes (`4 corner holes of 6mm`, `mounting holes to 8mm`)
    m_corner = re.search(
        r"(?:(\d+|four|4)\s+)?(?:corner|mounting|bolt)\s+holes?\s*(?:of|to|with|=|:)?\s*(?:diameter|ø)?\s*(\d+(?:\.\d+)?)\s*(?:mm)?",
        inst_low,
    )
    if m_corner:
        ch_d = float(m_corner.group(2))
        matched_param = False
        if "corner_hole_count" in params:
            params["corner_hole_count"] = 4.0
            matched_param = True
        for ck in PARAM_EDIT_ALIASES["corner_hole"]:
            if ck in params:
                params[ck] = ch_d
                matched_param = True
                logs.append(f"Updated corner/mounting hole diameter `{ck}` = {ch_d} mm")
                break
        if not matched_param:
            params["added_corner_hole_d"] = ch_d
            params["added_corner_spacing_x"] = round(bbox_dx * 0.72, 2)
            params["added_corner_spacing_y"] = round(bbox_dy * 0.72, 2)
            structural_ops.append(
                "result = fc.rect_holes("
                "result, "
                "hole_diameter=PARAMS['added_corner_hole_d'], "
                "x_spacing=PARAMS['added_corner_spacing_x'], "
                "y_spacing=PARAMS['added_corner_spacing_y'], "
                "nx=2, ny=2, center=(0.0, 0.0, 0.0))"
            )
            logs.append(f"Added 4 corner through-holes (Ø={ch_d} mm)")

    # 4. Parse Polar / Bolt-Circle Holes (`add 6 polar holes of 8mm`, `6 holes on a 70mm bolt circle`)
    m_polar = re.search(
        r"(\d+)\s+(?:polar|radial|bolt[- ]circle)\s+holes?\s*(?:of|with|=|:)?\s*(?:diameter|ø)?\s*(\d+(?:\.\d+)?)?",
        inst_low,
    )
    if m_polar:
        p_cnt = int(m_polar.group(1))
        p_hd = float(m_polar.group(2)) if m_polar.group(2) else 6.0
        m_bcd = re.search(r"(?:bcd|bolt circle|pitch circle)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)", inst_low)
        p_bcd = float(m_bcd.group(1)) if m_bcd else round(min(bbox_dx, bbox_dy) * 0.68, 2)
        if "polar_hole_count" in params:
            params["polar_hole_count"] = float(p_cnt)
            if "corner_hole_d" in params:
                params["corner_hole_d"] = p_hd
            logs.append(f"Updated parametric polar holes (`polar_hole_count={p_cnt}`, Ø={p_hd} mm)")
        elif "bolt_count" in params:
            params["bolt_count"] = float(p_cnt)
            if "bolt_hole_d" in params:
                params["bolt_hole_d"] = p_hd
            if "bolt_circle_d" in params and m_bcd:
                params["bolt_circle_d"] = p_bcd
            logs.append(f"Updated bolt circle holes (`bolt_count={p_cnt}`, Ø={p_hd} mm)")
        else:
            params["added_polar_count"] = float(p_cnt)
            params["added_polar_hole_d"] = p_hd
            params["added_polar_bcd"] = p_bcd
            structural_ops.append(
                "result = fc.polar_holes("
                "result, "
                "bolt_circle_diameter=PARAMS['added_polar_bcd'], "
                "hole_diameter=PARAMS['added_polar_hole_d'], "
                "count=int(round(PARAMS['added_polar_count'])), "
                "center=(0.0, 0.0, 0.0))"
            )
            logs.append(f"Added {p_cnt} polar through-holes (Ø={p_hd} mm on BCD={p_bcd} mm)")

    # 5. Parse Center Hole / Bore / Face Hole (`make the center hole 20mm`, `add a 15mm hole`, `drill a 10mm hole on this face`)
    m_bore = re.search(
        r"(?:center\s+hole|central\s+hole|through\s+hole|center\s+bore|central\s+bore|bore\s+diameter|bore|hole\s+in\s+the\s+center)\s*(?:diameter|of|to|is|=|:)?\s*(?:ø)?\s*(\d+(?:\.\d+)?)\s*(?:mm)?|"
        r"(?:add|cut|drill|make)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*mm\s+(?:center|central|through|axial|blind)?\s*(?:hole|bore)",
        inst_low,
    )
    if m_bore:
        bore_val = float(m_bore.group(1) or m_bore.group(2))
        if selected_face is not None or (detected_face_dir and detected_face_dir not in ("top", "bottom")):
            op_res = apply_direct_cad_operation(
                code=base_code,
                op_type="through_hole",
                op_params={"diameter": bore_val, "face": detected_face_dir or "top"},
                selected_face=selected_face,
            )
            if op_res.get("success"):
                base_code = op_res["code"]
                params = copy.deepcopy(op_res.get("params") or params)
                logs.append(f"Drilled through-hole (Ø={bore_val} mm) on target face")
        else:
            matched_bore = False
            for bk in PARAM_EDIT_ALIASES["bore"]:
                if bk in params:
                    old_b = params[bk]
                    params[bk] = bore_val
                    matched_bore = True
                    logs.append(f"Updated bore/center hole `{bk}`: {old_b} -> {bore_val} mm")
                    break
            if not matched_bore:
                params["added_center_bore_d"] = bore_val
                structural_ops.append(
                    "result = fc.cut_through_hole(result, diameter=PARAMS['added_center_bore_d'], center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))"
                )
                logs.append(f"Cut through center hole (Ø={bore_val} mm)")

    # 6. Parse General Dimensional Aliases (`length`, `width`, `height`, `thickness`, `diameter`, `fillet`, `chamfer`, `teeth`, `fins`)
    inst_without_boss = re.sub(
        r"(?:add\s+|with\s+)?(?:a\s+)?(?:cylindrical\s+)?(?:boss|cylinder\s+on\s+top|pillar\s+on\s+top)[^,;.]*",
        " ",
        inst_low,
    )
    alias_patterns: List[Tuple[str, str]] = [
        ("length", r"(?:length|span|long)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("width", r"(?:(?<!slot\s)(?<!keyway\s)width|wide)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("depth", r"(?:seat\s+depth|depth)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("height", r"(?:height|tall|high)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("thickness", r"(?:wall\s+thickness|thickness|thick|wall)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("diameter", r"(?:outer\s+diameter|flange\s+diameter|diameter|od)\s*(?:to|of|=|:|is|by)?\s*(\d+(?:\.\d+)?)"),
        ("fillet", r"(?:fillet|corner\s+radius|round(?:ed)?\s+edges?)\s*(?:radius|of|to|=|:|is|by)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*mm\s*fillet"),
        ("chamfer", r"(?:chamfer|bevel)\s*(?:size|of|to|=|:|is|by)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*mm\s*chamfer"),
        ("teeth", r"(\d+)\s*teeth|(?:teeth|teeth_count)\s*(?:to|of|=|:)?\s*(\d+)"),
        ("fins", r"(\d+)\s*(?:fins?|ribs?|lobes?|coils?|tiers?)"),
    ]

    for alias_group, pat in alias_patterns:
        m = re.search(pat, inst_without_boss)
        if not m:
            continue
        val_str = next((g for g in m.groups() if g is not None), None)
        if val_str is None:
            continue
        val = float(val_str)

        is_relative_inc = bool(
            re.search(rf"(?:increase|add|grow|raise)\s+[^,;.]*?{alias_group}\s+by\s+{re.escape(val_str)}", inst_without_boss)
        )
        is_relative_dec = bool(
            re.search(rf"(?:decrease|reduce|shrink|lower)\s+[^,;.]*?{alias_group}\s+by\s+{re.escape(val_str)}", inst_without_boss)
        )

        matched_key = None
        for cand_k in PARAM_EDIT_ALIASES.get(alias_group, []):
            if cand_k in params:
                matched_key = cand_k
                break

        if matched_key is not None:
            old_v = params[matched_key]
            new_v = (old_v + val) if is_relative_inc else ((old_v - val) if is_relative_dec else val)
            if params[matched_key] != new_v:
                params[matched_key] = new_v
                logs.append(f"Updated `{matched_key}`: {old_v} -> {new_v}")
        elif alias_group == "fillet" and val > 0.1:
            params["added_fillet_r"] = val
            structural_ops.append("result = result.edges('|Z').fillet(PARAMS['added_fillet_r'])")
            logs.append(f"Applied vertical edge fillet (r={val} mm)")
        elif alias_group == "chamfer" and val > 0.1:
            params["added_chamfer_d"] = val
            structural_ops.append("result = result.edges('>Z').chamfer(PARAMS['added_chamfer_d'])")
            logs.append(f"Applied top edge chamfer (d={val} mm)")

    # 7. Parse Slot / Groove / Channel addition (`add a slot of width 10mm`)
    if any(w in inst_low for w in ("slot", "groove", "channel", "keyway")):
        m_sw = re.search(r"(?:slot|groove|channel|keyway)\s*(?:width|of|to|=|:)?\s*(\d+(?:\.\d+)?)", inst_low)
        sw = float(m_sw.group(1)) if m_sw else round(min(bbox_dx, bbox_dy) * 0.2, 2)
        if "has_slot" in params and "slot_width" in params:
            params["has_slot"] = 1.0
            params["slot_width"] = sw
            logs.append(f"Enabled parametric slot (`slot_width={sw} mm`)")
        elif "slot_width" in params:
            params["slot_width"] = sw
            logs.append(f"Updated `slot_width` = {sw} mm")
        elif "keyway_width" in params:
            params["keyway_width"] = sw
            logs.append(f"Updated `keyway_width` = {sw} mm")
        else:
            params["added_slot_width"] = sw
            params["added_slot_depth"] = round(bbox_dz * 0.45, 2)
            structural_ops.append(
                "result = result.cut(fc.box("
                f"{bbox_dx + 10.0:.2f}, PARAMS['added_slot_width'], PARAMS['added_slot_depth'], "
                f"center=(0.0, 0.0, {bbox_zmax:.3f} - PARAMS['added_slot_depth'] / 2.0 + 0.1)))"
            )
            logs.append(f"Cut top through-slot (width={sw} mm)")

    # 8. Parse Hollow / Shell (`make it hollow with 4mm wall thickness`, `shell with 3mm wall`)
    if any(w in inst_low for w in ("hollow", "shell")):
        m_wall = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:wall|shell|thick)|(?:wall|thickness|shell)\s*(?:of|=|:|to)?\s*(\d+(?:\.\d+)?)", inst_low)
        wall_t = float(m_wall.group(1) or m_wall.group(2)) if m_wall else 4.0
        if "wall_thickness" in params and params.get("wall_thickness", 0.0) > 0.0:
            params["wall_thickness"] = wall_t
            logs.append(f"Updated `wall_thickness` = {wall_t} mm")
        else:
            params["added_wall_thickness"] = wall_t
            structural_ops.append(
                "result = result.cut(fc.box("
                f"max(4.0, {bbox_dx:.2f} - 2.0 * PARAMS['added_wall_thickness']), "
                f"max(4.0, {bbox_dy:.2f} - 2.0 * PARAMS['added_wall_thickness']), "
                f"max(4.0, {bbox_dz:.2f} - PARAMS['added_wall_thickness']), "
                f"center=(0.0, 0.0, PARAMS['added_wall_thickness'] / 2.0 + 0.1)))"
            )
            logs.append(f"Hollowed interior cavity with wall thickness = {wall_t} mm")

    # 9. Parse Scale / Double / Halve / Rotate
    m_scale = re.search(r"scale\s*(?:by|to|factor)?\s*(\d+(?:\.\d+)?)", inst_low)
    if m_scale:
        sf = float(m_scale.group(1))
        structural_ops.append(f"result = cq.Workplane('XY').newObject([result.val().scale({sf:.4f})])")
        logs.append(f"Scaled solid uniformly by {sf}x")
    elif "double" in inst_low and not logs:
        for k, v in list(params.items()):
            if any(d in k for d in ("length", "width", "height", "diameter", "radius", "dim_")):
                params[k] = round(v * 2.0, 2)
        logs.append("Doubled primary model dimensions in `PARAMS`")

    # Assemble updated code and verify step-by-step in OpenCascade sandbox
    candidate_code = _replace_params_in_code(base_code, params)
    if structural_ops:
        candidate_code = _append_post_op_to_code(candidate_code, structural_ops)

    check_res = execute_cad_script(candidate_code, tessellate=False)
    if check_res.success and check_res.shape is not None:
        rep = inspect_shape(check_res.shape)
        if rep.is_valid_brep and rep.volume > 1e-3:
            if not logs:
                logs.append("Verified parametric script in OpenCascade B-Rep sandbox (no delta tokens matched)")
            return "nl_delta_offline", candidate_code, logs

    # If structural_ops caused a failure, test with PARAMS update only
    params_only_code = _replace_params_in_code(base_code, params)
    check_params_only = execute_cad_script(params_only_code, tessellate=False)
    if check_params_only.success and check_params_only.shape is not None:
        logs.append("Applied parameter updates cleanly (skipped conflicting post-op)")
        return "nl_delta_offline:params_only", params_only_code, logs

    # Final fallback: return original verified script so edit never breaks the workspace
    logs.append("Preserved last valid B-Rep state")
    return "nl_delta_offline:preserved", base_code, logs


# ==============================================================================
# MULTI-PROVIDER FREE & LOCAL LLM MANAGER + WEIGHT DOWNLOADER
# ==============================================================================


class FreeAndLocalLLMManager:
    """Resilient Multi-Provider Free Cloud & Local RTX 4060 LLM/VLM Connector with Self-Correction & Weight Downloader."""

    def __init__(
        self,
        provider_id: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        hf_token: Optional[str] = None,
        timeout: float = 20.0,
    ) -> None:
        self.timeout = timeout
        self.custom_api_key = api_key
        self.custom_base_url = base_url
        self.hf_token = hf_token or os.environ.get("HF_TOKEN", "")
        self.provider_id = provider_id or os.environ.get("FORGECAD_PROVIDER", "")
        self.model = model or os.environ.get("FORGECAD_MODEL", "")

        if not self.provider_id:
            self.provider_id, self.model = self._auto_select_provider()
        elif not self.model:
            p_info = FREE_LLM_PROVIDERS.get(self.provider_id, FREE_LLM_PROVIDERS["pollinations_free"])
            self.model = p_info["default_model"]

    def _auto_select_provider(self) -> Tuple[str, str]:
        """Auto-detect the best available provider (API keys -> Local Ollama -> Pollinations Free)."""
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini_free", FREE_LLM_PROVIDERS["gemini_free"]["default_model"]
        if os.environ.get("GROQ_API_KEY"):
            return "groq_free", FREE_LLM_PROVIDERS["groq_free"]["default_model"]
        if os.environ.get("OPENROUTER_API_KEY"):
            return "openrouter_free", FREE_LLM_PROVIDERS["openrouter_free"]["default_model"]
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("FORGECAD_API_KEY"):
            return "openai_custom", os.environ.get("FORGECAD_MODEL", "gpt-4o")

        local_models = detect_ollama_models(timeout=0.8)
        if local_models:
            for pref in ("qwen3", "deepseek-r1", "qwen2.5-coder", "deepseek-coder", "gemma3", "llama3.2-vision"):
                for m in local_models:
                    if pref in m.lower():
                        return "ollama_local", m
            return "ollama_local", local_models[0]

        return "pollinations_free", FREE_LLM_PROVIDERS["pollinations_free"]["default_model"]

    def configure(
        self,
        provider_id: str,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        hf_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Switch active LLM provider, model, optional API key, custom base URL, and HF gated token at runtime."""
        if provider_id not in FREE_LLM_PROVIDERS:
            provider_id = "openai_custom"
        self.provider_id = provider_id
        p_info = FREE_LLM_PROVIDERS[provider_id]
        self.model = model or p_info["default_model"]
        if api_key is not None:
            self.custom_api_key = api_key
        if base_url is not None:
            self.custom_base_url = base_url
        if hf_token is not None and hf_token.strip():
            self.hf_token = hf_token.strip()
            os.environ["HF_TOKEN"] = self.hf_token
        return self.get_status()

    def get_active_endpoint_and_key(self) -> Tuple[str, str]:
        """Return `(chat_completions_url, api_key)` for the currently selected provider."""
        p_info = FREE_LLM_PROVIDERS.get(self.provider_id, FREE_LLM_PROVIDERS["pollinations_free"])
        base = (self.custom_base_url or p_info["base_url"]).rstrip("/")
        if base.endswith("/chat/completions"):
            url = base
        else:
            url = f"{base}/chat/completions"

        key = self.custom_api_key or ""
        if not key and p_info.get("env_key"):
            key = os.environ.get(p_info["env_key"], "")
        if not key:
            key = os.environ.get("FORGECAD_API_KEY", "")
        return url, key

    def is_provider_ready(self) -> bool:
        """Return True if the active provider requires no API key or has an API key configured."""
        p_info = FREE_LLM_PROVIDERS.get(self.provider_id, FREE_LLM_PROVIDERS["pollinations_free"])
        if not p_info.get("requires_api_key", False):
            if self.provider_id == "ollama_local":
                return len(detect_ollama_models(timeout=0.8)) > 0
            return True
        _, key = self.get_active_endpoint_and_key()
        return bool(key)

    def get_status(self) -> Dict[str, Any]:
        """Return full status dictionary of all providers, active selection, RTX 4060 local models, and HF CAD models."""
        ollama_installed = detect_ollama_models(timeout=0.8)
        providers_list = []
        for pid, pinfo in FREE_LLM_PROVIDERS.items():
            c = dict(pinfo)
            if pid == "ollama_local" and ollama_installed:
                c["installed_models"] = ollama_installed
                c["models"] = list(dict.fromkeys(ollama_installed + c["models"]))
            c["has_key"] = (not c["requires_api_key"]) or bool(
                self.custom_api_key or (c["env_key"] and os.environ.get(c["env_key"]))
            )
            providers_list.append(c)

        return {
            "active_provider": self.provider_id,
            "active_model": self.model,
            "is_ready": self.is_provider_ready(),
            "hf_token_configured": bool(self.hf_token or os.environ.get("HF_TOKEN")),
            "ollama_installed_models": ollama_installed,
            "rtx_4060_recommended": RTX_4060_RECOMMENDED_MODELS,
            "hf_open_weight_models": HF_OPEN_WEIGHT_CAD_MODELS,
            "hf_open_weight_cad_models": HF_OPEN_WEIGHT_CAD_MODELS,
            "providers": providers_list,
        }

    def download_cad_model_weights(
        self,
        source_type: str,
        model_id: str,
        hf_token: Optional[str] = None,
        models_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Download local Ollama model weights (`ollama pull`) or Hugging Face CAD weights (`snapshot_download`)."""
        import subprocess

        if hf_token and hf_token.strip():
            self.hf_token = hf_token.strip()
            os.environ["HF_TOKEN"] = self.hf_token

        src = (source_type or "ollama").strip().lower()
        mid = (model_id or "").strip()
        if not mid:
            return {"success": False, "error": "Model ID cannot be empty."}

        if src == "ollama":
            try:
                proc = subprocess.run(
                    ["ollama", "pull", mid],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                if proc.returncode == 0:
                    self.configure("ollama_local", model=mid)
                    return {
                        "success": True,
                        "source_type": "ollama",
                        "model_id": mid,
                        "message": f"Successfully pulled '{mid}' into local Ollama and activated it!",
                        "output": (proc.stdout or "")[-600:],
                    }
                return {
                    "success": False,
                    "source_type": "ollama",
                    "model_id": mid,
                    "error": (proc.stderr or proc.stdout or "Ollama pull failed. Ensure Ollama is installed from https://ollama.com").strip(),
                }
            except FileNotFoundError:
                return {
                    "success": False,
                    "source_type": "ollama",
                    "model_id": mid,
                    "error": "Ollama CLI not found on PATH. Install Ollama from https://ollama.com/download/windows or run `winget install Ollama.Ollama`.",
                }
            except Exception as exc:
                return {"success": False, "source_type": "ollama", "model_id": mid, "error": str(exc)}

        # Hugging Face Hub Weight Downloader (supports both free & gated repos via `hf_token`)
        target_root = models_dir or (Path(__file__).resolve().parent.parent.parent / "models")
        safe_folder = mid.replace("/", "__")
        local_dir = target_root / safe_folder
        local_dir.mkdir(parents=True, exist_ok=True)
        tok = self.hf_token or os.environ.get("HF_TOKEN") or None

        try:
            from huggingface_hub import snapshot_download

            downloaded_path = snapshot_download(
                repo_id=mid,
                local_dir=str(local_dir),
                token=tok,
                max_workers=4,
            )
            os.environ["FORGECAD_ENABLE_LOCAL_HF"] = "1"
            return {
                "success": True,
                "source_type": "huggingface",
                "model_id": mid,
                "local_dir": str(downloaded_path),
                "message": f"Downloaded Hugging Face model '{mid}' to {downloaded_path}",
            }
        except Exception as exc:
            return {
                "success": False,
                "source_type": "huggingface",
                "model_id": mid,
                "error": f"Hugging Face download failed for '{mid}': {exc}",
            }

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.15,
        timeout: Optional[float] = None,
    ) -> Optional[str]:
        """Send an OpenAI-compatible `/chat/completions` POST request using `urllib.request`."""
        if not self.is_provider_ready():
            return None

        url, key = self.get_active_endpoint_and_key()
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ForgeCAD/2.0",
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"

        model_to_send = self.model
        if self.provider_id == "pollinations_free" and model_to_send not in ("openai-fast", "openai"):
            model_to_send = "openai-fast"

        payload: Dict[str, Any] = {
            "model": model_to_send,
            "temperature": temperature,
            "messages": messages,
        }

        body = json.dumps(payload).encode("utf-8")
        t_out = timeout or self.timeout

        candidate_urls = [url]
        if self.provider_id == "pollinations_free" and url.endswith("/chat/completions"):
            candidate_urls.append(url[: -len("/chat/completions")])

        for target_url in candidate_urls:
            try:
                req = urllib.request.Request(target_url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=t_out) as resp:
                    raw_bytes = resp.read()
                    data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
                    choices = data.get("choices", [])
                    if choices:
                        msg = choices[0].get("message", {})
                        content = msg.get("content", "")
                        if content:
                            return str(content)
            except Exception:
                continue
        return None

    def generate_with_self_correction(
        self,
        prompt: str,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        max_attempts: int = 3,
        image_path: Optional[Path] = None,
    ) -> Optional[Tuple[str, str, List[str]]]:
        """Generate a parametric CadQuery model and iteratively self-correct any Python or B-Rep errors."""
        if not self.is_provider_ready():
            return None

        assertions = compile_assertions_from_prompt(prompt)
        user_sections = [
            f"USER CAD SPECIFICATION:\n{prompt or 'Reconstruct the 3D mechanical part shown in the image.'}"
        ]
        if standards_notes:
            user_sections.append("ENGINEERING STANDARDS:\n" + "\n".join(standards_notes))
        if rag_context:
            user_sections.append("REFERENCE PARAMETRIC TEMPLATES:\n" + rag_context[:2500])

        user_text = "\n\n".join(user_sections)
        if image_path is not None and Path(image_path).exists():
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        else:
            user_content = user_text

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": CAD_SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        repair_logs: List[str] = []
        best_valid_code: Optional[str] = None
        best_pass_rate: float = -1.0

        for attempt in range(1, max_attempts + 1):
            raw_reply = self.chat_completion(
                messages=messages,
                temperature=0.1 if attempt == 1 else 0.2,
            )
            if not raw_reply:
                repair_logs.append(f"Attempt {attempt}: No response from {self.provider_id}:{self.model}")
                break

            code = normalize_cadquery_code(raw_reply)
            if not code:
                repair_logs.append(f"Attempt {attempt}: Empty code block returned")
                continue

            exec_res = execute_cad_script(code)
            if not exec_res.success or exec_res.shape is None:
                err_msg = f"{exec_res.error}\n{exec_res.traceback_str or ''}".strip()
                repair_logs.append(f"Attempt {attempt}: Execution failed ({exec_res.error}) -> feeding traceback to LLM")
                messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your CadQuery script failed to execute with the following error:\n"
                            f"```\n{err_msg[-1200:]}\n```\n"
                            "Please fix the error, use `fc.box`, `fc.cylinder`, `fc.cut_through_hole`, `fc.engrave_text` to avoid "
                            "workplane selector crashes, and return ONLY the complete corrected Python script."
                        ),
                    }
                )
                continue

            brep = inspect_shape(
                exec_res.shape,
                watertight_mesh=exec_res.mesh.is_watertight if exec_res.mesh is not None else None,
            )
            tests = run_cad_tests(brep, assertions)

            if brep.is_valid_brep and brep.volume > 1e-3:
                if tests.pass_rate > best_pass_rate:
                    best_pass_rate = tests.pass_rate
                    best_valid_code = code

                if tests.passed_all:
                    repair_logs.append(
                        f"Attempt {attempt}: Valid B-Rep verified ({tests.num_passed}/{tests.num_total} CADTests passed, "
                        f"faces={brep.num_faces}, holes={len(brep.cylindrical_holes)})"
                    )
                    return f"{self.provider_id}:{self.model}", code, repair_logs

            diag = tests.format_feedback_for_agent() + "\n" + brep.to_prompt_table(max_faces=10)
            repair_logs.append(
                f"Attempt {attempt}: B-Rep compiled but CADTests pass_rate={tests.pass_rate*100:.0f}% -> refining"
            )
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your script compiled, but failed one or more B-Rep unit tests:\n{diag}\n\n"
                        "Please update `PARAMS` and `build(p)` so all dimensions, holes, and solid counts match "
                        "the specification. Return ONLY the corrected Python script."
                    ),
                }
            )

        if best_valid_code is not None:
            return f"{self.provider_id}:{self.model}", best_valid_code, repair_logs
        return None

    def chat_edit_cad_code(
        self,
        current_code: str,
        instruction: str,
        prompt_context: str = "",
        prefer_llm: bool = False,
        selected_face: Optional[Dict[str, Any]] = None,
        max_attempts: int = 2,
    ) -> Tuple[str, str, List[str]]:
        """Iteratively edit an existing 3D CAD script from a conversational natural-language instruction.

        1. Runs the deterministic `apply_nl_delta_offline` editor first (including 3D text engraving/embossing
           and clicked-face aware operations).
        2. If `prefer_llm` is True (or if `apply_nl_delta_offline` found no explicit pattern match) and
           the active LLM provider is ready, prompts the LLM with self-correction and falls back to
           `apply_nl_delta_offline` so edits NEVER fail.
        """
        det_tag, det_code, det_logs = apply_nl_delta_offline(
            current_code,
            instruction,
            selected_face=selected_face,
        )
        no_det_match = any("no delta tokens matched" in lg or "Preserved last valid" in lg for lg in det_logs)

        if (prefer_llm or no_det_match) and self.is_provider_ready():
            face_ctx = ""
            if selected_face:
                face_ctx = (
                    f"CURRENTLY SELECTED 3D B-REP FACE IN VIEWPORT:\n"
                    f"face_id={selected_face.get('face_id')}, geom_type={selected_face.get('geom_type')}, "
                    f"center={selected_face.get('center')}, normal={selected_face.get('normal')}\n\n"
                )
            edit_messages: List[Dict[str, Any]] = [
                {"role": "system", "content": CAD_SYNTHESIS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"CURRENT WORKING CADQUERY SCRIPT:\n```python\n{current_code}\n```\n\n"
                        + (f"PART CONTEXT: {prompt_context}\n\n" if prompt_context else "")
                        + face_ctx
                        + f"USER EDIT INSTRUCTION:\n{instruction}\n\n"
                        "Modify `PARAMS` and/or `build(p=PARAMS)` (using `fc.engrave_text`, `fc.emboss_text`, "
                        "`fc.cut_through_hole`, `fc.cylinder`, `fc.box`, etc.) to fulfill the user's edit instruction "
                        "while preserving all other existing geometry. Return ONLY the complete updated Python script."
                    ),
                },
            ]
            llm_logs: List[str] = []
            for attempt in range(1, max_attempts + 1):
                reply = self.chat_completion(edit_messages, temperature=0.1)
                if not reply:
                    break
                cand_code = normalize_cadquery_code(reply)
                exec_res = execute_cad_script(cand_code)
                if exec_res.success and exec_res.shape is not None:
                    brep = inspect_shape(exec_res.shape)
                    if brep.is_valid_brep and brep.volume > 1e-3:
                        llm_logs.append(
                            f"LLM edit ({self.provider_id}:{self.model}) verified: "
                            f"faces={brep.num_faces}, holes={len(brep.cylindrical_holes)}, bbox={tuple(round(x, 1) for x in brep.bbox_size)}"
                        )
                        return f"llm_edit:{self.provider_id}:{self.model}", cand_code, det_logs + llm_logs
                err_str = f"{exec_res.error}\n{exec_res.traceback_str or ''}".strip()
                edit_messages.append({"role": "assistant", "content": f"```python\n{cand_code}\n```"})
                edit_messages.append(
                    {
                        "role": "user",
                        "content": f"Compilation error during edit:\n```\n{err_str[-900:]}\n```\nFix the error and return ONLY the valid Python script.",
                    }
                )

        return det_tag, det_code, det_logs


_DEFAULT_LLM_MANAGER: Optional[FreeAndLocalLLMManager] = None


def get_default_llm_manager() -> FreeAndLocalLLMManager:
    """Return singleton `FreeAndLocalLLMManager` instance."""
    global _DEFAULT_LLM_MANAGER
    if _DEFAULT_LLM_MANAGER is None:
        _DEFAULT_LLM_MANAGER = FreeAndLocalLLMManager()
    return _DEFAULT_LLM_MANAGER

