"""FastAPI Competition Server & Interactive 3D CAD Studio Backend (`forgecad/app/server.py`).

Provides:
1. Autonomous Hackathon Evaluation Endpoints:
   - `POST /api/generate`: Accepts `{prompt, image_base64/image_path, part_name, enable_param_opt}`
     and returns `.step`, `.stl`, `.py`, B-Rep telemetry, `CADTests` results, and 7-view diagnostic PNG.
   - `POST /api/evaluate`: Scores any generated `.step`/`.stl`/`.py` against a target `.step`/`.stl`/`.py`
     across all 3 regimes (ICP-24, Unit-Normalized, Raw World Coords).
   - `POST /api/benchmark`: Runs the local Hidden-Target Benchmark Suite and returns the full leaderboard.
   - `GET /api/templates`: Returns the Parametric RAG Library templates and hardware/model readiness status.
2. Interactive Web Dashboard (`GET /`): Serves the ForgeCAD Engineering Studio UI.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from forgecad.agent.orchestrator import ForgeCADOrchestrator, GenerationRequest
from forgecad.agent.rag_library import get_default_rag_library
from forgecad.datasets.benchmark_suite import run_hidden_target_benchmark
from forgecad.datasets.hf_bootstrapper import (
    RECOMMENDED_DATASETS,
    RECOMMENDED_MODELS_RTX4060,
    RECOMMENDED_MODELS_SERVER_GPU,
)
from forgecad.eval.metrics import compute_geometric_similarity
from forgecad.kernel.safe_cq import execute_cad_script


app = FastAPI(
    title="ForgeCAD: Hybrid Agentic Prompt & Image to CAD API",
    version="0.1.0",
)

ORCHESTRATOR = ForgeCADOrchestrator()
WORKSPACE_OUT = Path("/tmp/forgecad_api_out")
WORKSPACE_OUT.mkdir(parents=True, exist_ok=True)


class GeneratePayload(BaseModel):
    prompt: str = ""
    image_base64: Optional[str] = None
    image_path: Optional[str] = None
    part_name: str = "submission_part"
    n_candidates: int = 3
    enable_param_optimization: bool = True
    override_params: Optional[Dict[str, float]] = None


class EvaluatePayload(BaseModel):
    candidate_code: str
    target_code: str


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "ForgeCAD Agentic CAD Engine",
        "vlm_api_configured": ORCHESTRATOR.backend.is_available(),
        "rag_templates_loaded": len(get_default_rag_library().templates),
        "rtx4060_recommended_models": RECOMMENDED_MODELS_RTX4060,
        "server_gpu_recommended_models": RECOMMENDED_MODELS_SERVER_GPU,
        "recommended_datasets": RECOMMENDED_DATASETS,
    }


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
    part_dir = WORKSPACE_OUT / payload.part_name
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
        part_name=payload.part_name,
        n_candidates=payload.n_candidates,
        enable_param_optimization=payload.enable_param_optimization,
    )
    resp = ORCHESTRATOR.run(req)
    out = resp.to_summary_dict()
    out["final_code"] = resp.final_code
    if resp.diagnostic_sheet_path and resp.diagnostic_sheet_path.exists():
        b64_diag = base64.b64encode(resp.diagnostic_sheet_path.read_bytes()).decode("ascii")
        out["diagnostic_sheet_base64"] = f"data:image/png;base64,{b64_diag}"
    return out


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


@app.post("/api/benchmark")
def trigger_benchmark() -> Dict[str, Any]:
    summary = run_hidden_target_benchmark(output_dir=WORKSPACE_OUT / "benchmark")
    return summary.to_dict()


@app.get("/api/files/{part_name}/{filename}")
def download_generated_file(part_name: str, filename: str) -> FileResponse:
    fpath = WORKSPACE_OUT / part_name / filename
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(fpath))
