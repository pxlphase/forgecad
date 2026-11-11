"""ForgeCAD Studio v2.0 FastAPI Server & Interactive 3D WebGL CAD Workstation (`http://localhost:8080`).

Provides:
1. Interactive 3D WebGL CAD Studio (`GET /`, served from `studio_ui.html`):
   - Real-time hardware-accelerated 3D WebGL viewport with Orbit/Pan/Zoom, Isometric/Orthographic camera presets (`Iso`, `Front`, `Back`, `Top`, `Bottom`, `Left`, `Right`, `Fit`), 4 render modes (`CAD Shaded+Edges`, `B-Rep Face Types`, `X-Ray Internal`, `Wireframe`), and real-time `Cut X/Y/Z` cross-section slicing plane.
   - Interactive 3D Raycast B-Rep Face Picker (`Face_i` selection with geometric surface type, area, center, outward normal, and hole/boss diameter).
   - Real-Time Parametric Sliders (`PARAMS`) with debounced OpenCascade B-Rep rebuilds (`POST /api/execute_code`).
   - SolidWorks/FreeCAD-Style Direct CAD Feature Operations (`POST /api/direct_op`): `+ Through Hole`, `+ Blind Hole`, `+ Counterbore`, `+ Extrude Boss`, `+ Cut Pocket`, `+ Polar Holes`, `+ Rect Holes`, `+ Cut Slot`, `+ Fillet`, `+ Chamfer`, `+ Shell`.
   - Conversational Live CAD Editor (`POST /api/chat_edit`) with self-correction and deterministic offline fallback.
   - Free Cloud & Local RTX 4060 AI Model Connector (`POST /api/config`): Pollinations Free Cloud (zero key), Local Ollama (`qwen2.5-coder:7b`, `deepseek-coder-v2`, `llama3.2-vision:11b`), Gemini 2.5 Flash Free Tier, Groq Free Tier, OpenRouter Free Tier.
2. REST API Endpoints:
   - `POST /api/generate`: Synthesize 3D B-Rep solid from any freeform prompt and/or image
   - `POST /api/execute_code`: Re-compile edited `PARAMS` sliders or custom `CadQuery` Python code
   - `POST /api/direct_op`: Apply interactive direct CAD feature operation to clicked 3D face or global datum
   - `POST /api/chat_edit`: Modify existing 3D CAD solid via natural-language edit instruction
   - `POST /api/config`: Configure Free Cloud / Local Ollama / VLM backend on the fly
   - `POST /api/evaluate`: Score candidate vs. target across `raw`, `normalized`, and `icp_24`
   - `POST /api/benchmark`: Run the 10-part hidden-target benchmark suite
   - `GET /api/templates`: Return all 18 industrial RAG templates
   - `GET /api/health`: Engine & LLM provider status
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import trimesh

from forgecad.agent.orchestrator import ForgeCADOrchestrator, GenerationRequest
from forgecad.agent.rag_library import get_default_rag_library
from forgecad.agent.standards_kb import compile_assertions_from_prompt
from forgecad.datasets.benchmark_suite import run_hidden_target_benchmark
from forgecad.datasets.hf_bootstrapper import (
    RECOMMENDED_DATASETS,
    RECOMMENDED_MODELS_RTX4060,
    RECOMMENDED_MODELS_SERVER_GPU,
)
from forgecad.eval.cad_tests import run_cad_tests
from forgecad.eval.metrics import compute_geometric_similarity
from forgecad.kernel.brep_tessellator import extract_interactive_3d_scene
from forgecad.kernel.direct_ops import SUPPORTED_DIRECT_OPS, apply_direct_cad_operation
from forgecad.kernel.inspector import inspect_shape
from forgecad.kernel.pose_normalizer import CanonicalPoseConfig, canonicalize_shape
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.reporting.report_engine import generate_part_audit_report
from forgecad.vision.renderer import render_diagnostic_sheet
from forgecad.agent.pipeline_v3 import ForgeCADPipelineV3, PipelineV3Result
from forgecad.agent.vram_orchestrator import StageVRAMOrchestrator
from forgecad.eval.sphere_forge_scorer import SphereForgeScorer
from forgecad.vision.segvigen_segmenter import SegmentedSubPart
import numpy as np


app = FastAPI(
    title="ForgeCAD Studio v3.0: 6-Stage Segmented 3D-to-CAD Workstation",
    version="3.0.0",
)

ORCHESTRATOR = ForgeCADOrchestrator()
PIPELINE_V3 = ForgeCADPipelineV3()
SPHERE_SCORER = SphereForgeScorer()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = Path(__file__).resolve().parent
STUDIO_UI_PATH = APP_DIR / "studio_ui.html"
WORKSPACE_OUT = REPO_ROOT / "outputs"
WORKSPACE_OUT.mkdir(parents=True, exist_ok=True)


class PipelineV3Payload(BaseModel):
    prompt: str = ""
    image_base64: Optional[str] = None
    image_path: Optional[str] = None
    part_name: str = "forge_part"
    max_parts: int = 6
    optimize_dimensions: bool = True
    num_views: int = 8


class PartVariationPayload(BaseModel):
    part_name: str
    part_id: str
    code: str
    op_type: str = "variations"  # "variations", "scale", "translate", "drill", "engrave"
    scale: Optional[List[float]] = None
    translate: Optional[List[float]] = None
    hole_diameter: Optional[float] = None
    engrave_text: Optional[str] = None


class SphereForgeScorePayload(BaseModel):
    pred_code: Optional[str] = None
    pred_path: Optional[str] = None
    gt_code: Optional[str] = None
    gt_path: Optional[str] = None
    gt_holes_count: Optional[int] = None
    gt_envelope: Optional[List[float]] = None


PipelineV3Payload.model_rebuild()
PartVariationPayload.model_rebuild()
SphereForgeScorePayload.model_rebuild()


class GeneratePayload(BaseModel):
    prompt: str = ""
    image_base64: Optional[str] = None
    image_path: Optional[str] = None
    part_name: str = "submission_part"
    n_candidates: int = 3
    enable_param_optimization: bool = True
    override_params: Optional[Dict[str, float]] = None


class ExecuteCodePayload(BaseModel):
    part_name: str = "custom_part"
    prompt: str = ""
    code: str
    override_params: Optional[Dict[str, float]] = None
    skip_diag_render: bool = False


class DirectOpPayload(BaseModel):
    part_name: str = "custom_part"
    prompt: str = ""
    code: str
    op_type: str
    op_params: Optional[Dict[str, Any]] = None
    selected_face: Optional[Dict[str, Any]] = None


class ChatEditPayload(BaseModel):
    part_name: str = "custom_part"
    current_code: str
    instruction: str
    prompt_context: str = ""
    prefer_llm: bool = False
    selected_face: Optional[Dict[str, Any]] = None


class BackendConfigPayload(BaseModel):
    provider: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    hf_token: Optional[str] = None
    enable_local_hf: Optional[bool] = None
    hf_model_id: Optional[str] = None


class DownloadModelPayload(BaseModel):
    source_type: str = "ollama"
    model_id: str
    hf_token: Optional[str] = None


class EvaluatePayload(BaseModel):
    candidate_code: str
    target_code: str


def _sanitize_part_name(name: Optional[str]) -> str:
    safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (name or "part")).strip("_")
    return safe or "part"


def _compile_export_and_package(
    code: str,
    part_name: str,
    prompt: str,
    selected_source: str,
    skip_diag_render: bool = False,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile `code`, canonicalize pose, tessellate 3D B-Rep scene, export `.step`/`.stl`/`.py`, and package response."""
    t0 = time.perf_counter()
    safe_name = _sanitize_part_name(part_name)
    part_dir = WORKSPACE_OUT / safe_name
    part_dir.mkdir(parents=True, exist_ok=True)

    exec_res = execute_cad_script(code)
    if not exec_res.success or exec_res.shape is None:
        raise HTTPException(
            status_code=400,
            detail=f"CadQuery Compilation Error: {exec_res.error}\n{exec_res.traceback_str or ''}",
        )

    canon_shape = canonicalize_shape(exec_res.shape, CanonicalPoseConfig(origin_mode="center"))
    canon_mesh = shape_to_trimesh(canon_shape, tolerance=0.04)
    final_brep = inspect_shape(canon_shape, watertight_mesh=canon_mesh.is_watertight)
    assertions = compile_assertions_from_prompt(prompt or "")
    final_tests = run_cad_tests(final_brep, assertions)
    scene_3d = extract_interactive_3d_scene(canon_shape)

    step_path = part_dir / f"{safe_name}.step"
    stl_path = part_dir / f"{safe_name}.stl"
    code_path = part_dir / f"{safe_name}.py"
    diag_path = part_dir / f"{safe_name}_diagnostic.png"

    cq.exporters.export(canon_shape, str(step_path), exportType="STEP")
    cq.exporters.export(canon_shape, str(stl_path), exportType="STL", tolerance=0.04)
    code_path.write_text(code, encoding="utf-8")

    if not skip_diag_render or not diag_path.exists():
        render_diagnostic_sheet(
            canon_mesh,
            output_path=diag_path,
            brep_report=final_brep,
            title=f"ForgeCAD Studio: {safe_name} ({selected_source} | Pass={final_tests.pass_rate*100:.0f}%)",
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not skip_diag_render:
        generate_part_audit_report(
            part_name=safe_name,
            prompt=prompt or f"Interactive CAD Edit ({selected_source})",
            output_dir=part_dir,
            brep_report=final_brep,
            cad_tests=final_tests,
            telemetry=None,
            opt_result=None,
            similarity=None,
            selected_source=selected_source,
            code=code,
            total_time_ms=elapsed_ms,
            internal_confidence_score=final_tests.pass_rate * 100.0,
        )

    b64_diag = None
    if diag_path.exists():
        b64_diag = f"data:image/png;base64,{base64.b64encode(diag_path.read_bytes()).decode('ascii')}"

    resp: Dict[str, Any] = {
        "success": True,
        "part_name": safe_name,
        "selected_source": selected_source,
        "internal_confidence_score": round(final_tests.pass_rate * 100.0, 2),
        "cad_tests_pass_rate": final_tests.pass_rate,
        "is_valid_brep": final_brep.is_valid_brep,
        "is_watertight": final_brep.is_watertight,
        "num_cylindrical_holes": len(final_brep.cylindrical_holes),
        "final_code": code,
        "final_params": exec_res.params,
        "brep_detail": final_brep.to_summary_dict(),
        "cad_tests_detail": final_tests.to_dict(),
        "scene_3d": scene_3d,
        "diagnostic_sheet_base64": b64_diag,
        "total_time_ms": round(elapsed_ms, 1),
    }
    if extra_fields:
        resp.update(extra_fields)
    return resp


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    llm_status = ORCHESTRATOR.backend.llm_manager.get_status()
    active_url, _ = ORCHESTRATOR.backend.llm_manager.get_active_endpoint_and_key()
    return {
        "status": "ok",
        "version": "3.0.0",
        "service": "ForgeCAD Studio v3.0 — 6-Stage Segmented 3D-to-CAD Workstation",
        "v3_pipeline_enabled": True,
        "vram_orchestrator": PIPELINE_V3.vram_mgr.get_status(),
        "vlm_api_configured": ORCHESTRATOR.backend.vlm.is_available() or llm_status["is_ready"],
        "vlm_base_url": active_url,
        "vlm_model": llm_status["active_model"],
        "active_provider": llm_status["active_provider"],
        "ollama_models": llm_status["ollama_installed_models"],
        "llm_status": llm_status,
        "local_hf_enabled": ORCHESTRATOR.backend.hf.is_available(),
        "local_hf_model": ORCHESTRATOR.backend.hf.model_id,
        "freeform_csg_enabled": True,
        "supported_direct_ops": list(SUPPORTED_DIRECT_OPS),
        "rag_templates_loaded": len(get_default_rag_library().templates),
        "outputs_dir": str(WORKSPACE_OUT),
        "rtx4060_recommended_models": llm_status["rtx_4060_recommended"],
        "hf_open_weight_cad_models": llm_status["hf_open_weight_cad_models"],
        "server_gpu_recommended_models": RECOMMENDED_MODELS_SERVER_GPU,
        "recommended_datasets": RECOMMENDED_DATASETS,
    }


@app.get("/api/models/catalog")
def get_models_catalog() -> Dict[str, Any]:
    """Return all newest 2025/2026 free cloud, local RTX 4060 Ollama, and Hugging Face CAD/VLM models (including gated models)."""
    return ORCHESTRATOR.backend.llm_manager.get_status()


@app.post("/api/models/download")
def download_model_weights(payload: DownloadModelPayload) -> Dict[str, Any]:
    """Download an Ollama model (`ollama pull`) or Hugging Face CAD/VLM repository (`snapshot_download` with optional `hf_token`)."""
    res = ORCHESTRATOR.backend.llm_manager.download_cad_model_weights(
        source_type=payload.source_type,
        model_id=payload.model_id,
        hf_token=payload.hf_token,
        models_dir=str(REPO_ROOT / "models"),
    )
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("error") or "Model download failed.")
    return res


@app.post("/api/config")
def update_backend_config(payload: BackendConfigPayload) -> Dict[str, Any]:
    provider_id = payload.provider or ORCHESTRATOR.backend.llm_manager.provider_id
    ORCHESTRATOR.backend.llm_manager.configure(
        provider_id=provider_id,
        model=payload.model.strip() if payload.model and payload.model.strip() else None,
        api_key=payload.api_key.strip() if payload.api_key is not None else None,
        base_url=payload.base_url.strip() if payload.base_url and payload.base_url.strip() else None,
        hf_token=payload.hf_token.strip() if payload.hf_token is not None else None,
    )
    if payload.provider is not None:
        # Enable LLM self-correction candidate generation when user explicitly configures a provider
        os.environ["FORGECAD_ENABLE_FREE_LLM"] = "1"
    if payload.api_key is not None:
        ORCHESTRATOR.backend.vlm.api_key = payload.api_key.strip() or None
    if payload.base_url is not None and payload.base_url.strip():
        ORCHESTRATOR.backend.vlm.base_url = payload.base_url.strip()
    if payload.model is not None and payload.model.strip():
        ORCHESTRATOR.backend.vlm.model = payload.model.strip()
    if payload.enable_local_hf is not None:
        os.environ["FORGECAD_ENABLE_LOCAL_HF"] = "1" if payload.enable_local_hf else "0"
    if payload.hf_model_id is not None and payload.hf_model_id.strip():
        ORCHESTRATOR.backend.hf.model_id = payload.hf_model_id.strip()
    return health_check()


@app.get("/api/templates")
def list_templates() -> Dict[str, Any]:
    lib = get_default_rag_library()
    return {
        "count": len(lib.templates),
        "templates": [
            {
                "template_id": t.template_id,
                "family": t.family,
                "description": t.description,
                "keywords": t.keywords,
                "default_params": t.default_params,
                "code": t.code,
            }
            for t in lib.templates
        ],
    }


@app.post("/api/generate")
def generate_cad(payload: GeneratePayload) -> Dict[str, Any]:
    safe_name = _sanitize_part_name(payload.part_name)
    part_dir = WORKSPACE_OUT / safe_name
    part_dir.mkdir(parents=True, exist_ok=True)

    img_path: Optional[Path] = None
    if payload.image_base64:
        raw_b64 = payload.image_base64.split(",")[-1]
        img_path = part_dir / "uploaded_input.png"
        img_path.write_bytes(base64.b64decode(raw_b64))
    elif payload.image_path:
        img_path = Path(payload.image_path)

    req = GenerationRequest(
        prompt=payload.prompt,
        image_path=img_path,
        output_dir=part_dir,
        part_name=safe_name,
        n_candidates=payload.n_candidates,
        enable_param_optimization=payload.enable_param_optimization,
    )
    resp = ORCHESTRATOR.run(req)
    out = resp.to_summary_dict()
    out["part_name"] = safe_name
    out["output_folder"] = str(part_dir)
    out["final_code"] = resp.final_code
    out["final_params"] = resp.final_params
    out["telemetry"] = resp.telemetry.to_dict() if resp.telemetry else None
    out["brep_detail"] = resp.brep_report.to_summary_dict() if resp.brep_report else None
    out["cad_tests_detail"] = resp.cad_tests_result.to_dict() if resp.cad_tests_result else None
    out["scene_3d"] = resp.scene_3d
    if resp.diagnostic_sheet_path and resp.diagnostic_sheet_path.exists():
        b64_diag = base64.b64encode(resp.diagnostic_sheet_path.read_bytes()).decode("ascii")
        out["diagnostic_sheet_base64"] = f"data:image/png;base64,{b64_diag}"
    return out


@app.post("/api/execute_code")
def execute_custom_code(payload: ExecuteCodePayload) -> Dict[str, Any]:
    """Re-compile user-edited PARAMS sliders or custom CadQuery Python code directly from the Studio UI."""
    code = payload.code
    if payload.override_params:
        params_formatted = json.dumps(payload.override_params, indent=4)
        if re.search(r"PARAMS\s*=\s*\{[^}]*\}", code):
            code = re.sub(
                r"PARAMS\s*=\s*\{[^}]*\}",
                f"PARAMS = {params_formatted}",
                code,
                count=1,
            )
    return _compile_export_and_package(
        code=code,
        part_name=payload.part_name,
        prompt=payload.prompt,
        selected_source="interactive_code_editor",
        skip_diag_render=payload.skip_diag_render,
    )


@app.post("/api/direct_op")
def execute_direct_cad_op(payload: DirectOpPayload) -> Dict[str, Any]:
    """Apply a SolidWorks/FreeCAD-style direct CAD feature operation onto a clicked 3D face or global datum."""
    op_res = apply_direct_cad_operation(
        code=payload.code,
        op_type=payload.op_type,
        op_params=payload.op_params or {},
        selected_face=payload.selected_face,
    )
    if not op_res.get("success"):
        raise HTTPException(
            status_code=400,
            detail=op_res.get("error") or f"Direct CAD operation '{payload.op_type}' failed.",
        )

    return _compile_export_and_package(
        code=op_res.get("code") or op_res["updated_code"],
        part_name=payload.part_name,
        prompt=payload.prompt,
        selected_source=f"direct_op:{payload.op_type}",
        skip_diag_render=False,
        extra_fields={
            "operation_summary": op_res.get("operation_summary", f"Applied {payload.op_type}"),
            "added_params": op_res.get("added_params", {}),
        },
    )


@app.post("/api/chat_edit")
def execute_chat_edit(payload: ChatEditPayload) -> Dict[str, Any]:
    """Modify the current 3D CAD solid via natural-language conversational editing with self-correction."""
    source_tag, updated_code, edit_logs = ORCHESTRATOR.backend.chat_edit_cad_code(
        current_code=payload.current_code,
        instruction=payload.instruction,
        prompt_context=payload.prompt_context,
        prefer_llm=payload.prefer_llm,
        selected_face=payload.selected_face,
    )
    return _compile_export_and_package(
        code=updated_code,
        part_name=payload.part_name,
        prompt=f"{payload.prompt_context} | Edit: {payload.instruction}".strip(" |"),
        selected_source=source_tag,
        skip_diag_render=False,
        extra_fields={
            "edit_logs": edit_logs,
            "operation_summary": "; ".join(edit_logs) if edit_logs else f"Applied edit: {payload.instruction}",
        },
    )


@app.post("/api/evaluate")
def evaluate_pair(payload: EvaluatePayload) -> Dict[str, Any]:
    cand_res = execute_cad_script(payload.candidate_code)
    if not cand_res.success or cand_res.mesh is None:
        raise HTTPException(status_code=400, detail=f"Candidate script failed: {cand_res.error}")
    tgt_res = execute_cad_script(payload.target_code)
    if not tgt_res.success or tgt_res.mesh is None:
        raise HTTPException(status_code=400, detail=f"Target script failed: {tgt_res.error}")
    sim = compute_geometric_similarity(cand_res.mesh, tgt_res.mesh)
    return sim.to_dict()


@app.post("/api/pipeline/v3/run")
def run_pipeline_v3(payload: PipelineV3Payload) -> Dict[str, Any]:
    """Execute ForgeCAD v3.0 6-Stage Segmented 3D-to-CAD Pipeline."""
    safe_name = _sanitize_part_name(payload.part_name)
    part_dir = WORKSPACE_OUT / safe_name
    part_dir.mkdir(parents=True, exist_ok=True)

    img_input = None
    if payload.image_base64:
        img_input = payload.image_base64
    elif payload.image_path:
        img_input = Path(payload.image_path)

    res = PIPELINE_V3.run(
        prompt=payload.prompt,
        reference_image=img_input,
        part_name=safe_name,
        output_dir=part_dir,
        max_parts=payload.max_parts,
        optimize_dimensions=payload.optimize_dimensions,
        num_views=payload.num_views,
    )

    b64_grid = None
    if res.grid_image_path and res.grid_image_path.exists():
        b64_grid = f"data:image/png;base64,{base64.b64encode(res.grid_image_path.read_bytes()).decode('ascii')}"

    b64_diag = None
    if res.stage6_assembly.diagnostic_png_path and res.stage6_assembly.diagnostic_png_path.exists():
        b64_diag = f"data:image/png;base64,{base64.b64encode(res.stage6_assembly.diagnostic_png_path.read_bytes()).decode('ascii')}"

    return {
        "success": res.success,
        "part_name": safe_name,
        "step_path": str(res.step_path),
        "py_path": str(res.py_path),
        "stl_path": str(res.stl_path),
        "glb_path": str(res.glb_path) if res.glb_path else None,
        "grid_image_base64": b64_grid,
        "diagnostic_sheet_base64": b64_diag,
        "final_code": res.stage6_assembly.code,
        "final_params": res.stage6_assembly.params,
        "is_valid_brep": res.stage6_assembly.is_valid_brep,
        "num_solids": res.stage6_assembly.num_solids,
        "num_parts": len(res.stage5_fitted_parts),
        "parts": [p.to_dict() for p in res.stage5_fitted_parts],
        "scene_3d": res.scene_3d,
        "total_time_ms": round(res.total_time_ms, 1),
        "stage_latencies_ms": res.stage_latencies_ms,
        "sphere_forge_score": res.sphere_forge_score.to_dict() if res.sphere_forge_score else None,
    }


@app.post("/api/pipeline/v3/part_variation")
def execute_part_variation(payload: PartVariationPayload) -> Dict[str, Any]:
    """Generate 3 design variations or modify a specific sub-part."""
    safe_name = _sanitize_part_name(payload.part_name)
    part_dir = WORKSPACE_OUT / safe_name
    part_dir.mkdir(parents=True, exist_ok=True)

    dummy_mesh = trimesh.creation.box(extents=(30.0, 30.0, 20.0))
    dummy_sub = SegmentedSubPart(
        part_id=payload.part_id,
        name=payload.part_id.replace("_", " ").title(),
        semantic_type="cylinder_boss" if "boss" in payload.part_id else "prismatic_box",
        color_rgb=(0.22, 0.74, 0.97),
        mesh=dummy_mesh,
        point_cloud=np.zeros((256, 3)),
        bbox_min=(-15, -15, -10),
        bbox_max=(15, 15, 10),
        center=(0, 0, 0),
        dimensions={},
    )
    fitted = PIPELINE_V3.stage5_fitter.fit_part(dummy_sub, optimize_dimensions=False)

    if payload.op_type == "variations":
        vars_list = PIPELINE_V3.stage5_fitter.generate_variations(dummy_sub, fitted, n_variants=3)
        return {
            "success": True,
            "part_id": payload.part_id,
            "variations": [
                {
                    "variation_id": v.variation_id,
                    "title": v.title,
                    "description": v.description,
                    "code_snippet": v.code_snippet,
                    "params": v.params,
                }
                for v in vars_list
            ],
        }

    mod = PIPELINE_V3.stage5_fitter.modify_sub_part(
        fitted,
        scale=payload.scale or (1.0, 1.0, 1.0),
        translate=payload.translate or (0.0, 0.0, 0.0),
        drill_hole_diameter=payload.hole_diameter,
        engrave_text=payload.engrave_text,
    )
    return {
        "success": True,
        "part_id": payload.part_id,
        "modified_part": mod.to_dict(),
    }


@app.post("/api/pipeline/v3/score_sphere_forge")
def score_sphere_forge_submission(payload: SphereForgeScorePayload) -> Dict[str, Any]:
    """Score a candidate STEP or CadQuery script using official Sphere Forge hackathon rules."""
    pred_inp: Any = payload.pred_path or payload.pred_code
    gt_inp: Any = payload.gt_path or payload.gt_code
    if not pred_inp:
        raise HTTPException(status_code=400, detail="Missing pred_code or pred_path")
    if not gt_inp:
        raise HTTPException(status_code=400, detail="Missing gt_code or gt_path")

    if payload.pred_code:
        exec_p = execute_cad_script(payload.pred_code)
        if not exec_p.success or exec_p.shape is None:
            raise HTTPException(status_code=400, detail=f"Candidate compilation error: {exec_p.error}")
        pred_inp = exec_p.shape

    if payload.gt_code:
        exec_g = execute_cad_script(payload.gt_code)
        if not exec_g.success or exec_g.shape is None:
            raise HTTPException(status_code=400, detail=f"Target compilation error: {exec_g.error}")
        gt_inp = exec_g.shape

    score_res = SPHERE_SCORER.score(
        pred=pred_inp,
        gt=gt_inp,
        gt_holes_count=payload.gt_holes_count,
        gt_envelope=payload.gt_envelope,
    )
    return score_res.to_dict()


@app.get("/api/vram/status")
def get_vram_status() -> Dict[str, Any]:
    """Return live VRAM and hardware tier telemetry."""
    return PIPELINE_V3.vram_mgr.get_status()


@app.get("/api/files/{part_name}/{filename}")
def download_generated_file(part_name: str, filename: str) -> FileResponse:
    fpath = WORKSPACE_OUT / part_name / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(fpath), filename=filename)


@app.get("/benchmark-dashboard", response_class=HTMLResponse)
def view_benchmark_dashboard() -> HTMLResponse:
    dash_path = REPO_ROOT / "benchmark_results" / "benchmark_dashboard.html"
    if dash_path.exists():
        return HTMLResponse(dash_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<html><body style='background:#0b1020;color:#fff;font-family:sans-serif;padding:40px'>"
        "<h2>Benchmark Dashboard Not Found Yet</h2>"
        "<p>Double-click <code>Run_Benchmark_Dashboard.bat</code> to generate it.</p>"
        "<p><a href='/' style='color:#38bdf8'>&larr; Back to ForgeCAD Studio</a></p></body></html>"
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if STUDIO_UI_PATH.exists():
        return HTMLResponse(STUDIO_UI_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>ForgeCAD Studio UI file missing</h1>", status_code=500)
