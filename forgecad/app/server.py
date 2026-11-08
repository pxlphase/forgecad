"""ForgeCAD FastAPI Server & Interactive Standalone Engineering Studio (`http://localhost:8080`).

Provides:
1. Interactive Standalone Web Studio (`GET /`):
   - Freeform Natural-Language Prompt & 2D Image synthesis (`FreeformCSGCompiler` + 18 Industrial Templates + VLM/Local GPU Ensemble)
   - Live Interactive Parameter Editor (`PARAMS`) & Editable `CadQuery` Python Code Box with 1-click Re-Compilation (`POST /api/execute_code`)
   - In-App AI Backend Configuration (`POST /api/config`) for Ollama (`localhost:11434`), vLLM, OpenAI, OpenRouter, Gemini, or RTX 4060 Local HF models
   - Live 7-View Orthographic & Isometric Diagnostic Sheet Viewer
   - 6-SubAgent Execution Telemetry & CSG Feature Plan Viewer
   - One-Click `.STEP`, `.STL`, `.PY`, and `_report.md` Downloads
2. REST API Endpoints:
   - `POST /api/generate`: Synthesize from prompt and/or image
   - `POST /api/execute_code`: Re-compile edited `PARAMS` or custom `CadQuery` Python code
   - `POST /api/config`: Configure VLM API / Ollama / Local GPU backend on the fly
   - `POST /api/evaluate`: Score candidate vs. target across `raw`, `normalized`, and `icp_24`
   - `POST /api/benchmark`: Run the 10-part hidden-target benchmark suite
   - `GET /api/templates`: Return all 18 industrial RAG templates
   - `GET /api/health`: Engine status
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional

import cadquery as cq
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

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
from forgecad.kernel.inspector import inspect_shape
from forgecad.kernel.pose_normalizer import CanonicalPoseConfig, canonicalize_shape
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.reporting.report_engine import generate_part_audit_report
from forgecad.vision.renderer import render_diagnostic_sheet


app = FastAPI(
    title="ForgeCAD: Hybrid Agentic Prompt & Image to CAD Studio",
    version="0.3.0",
)

ORCHESTRATOR = ForgeCADOrchestrator()
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE_OUT = REPO_ROOT / "outputs"
WORKSPACE_OUT.mkdir(parents=True, exist_ok=True)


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


class BackendConfigPayload(BaseModel):
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    enable_local_hf: Optional[bool] = None
    hf_model_id: Optional[str] = None


class EvaluatePayload(BaseModel):
    candidate_code: str
    target_code: str


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "ForgeCAD Agentic CAD Engine",
        "vlm_api_configured": ORCHESTRATOR.backend.vlm.is_available(),
        "vlm_base_url": ORCHESTRATOR.backend.vlm.base_url,
        "vlm_model": ORCHESTRATOR.backend.vlm.model,
        "local_hf_enabled": ORCHESTRATOR.backend.hf.is_available(),
        "local_hf_model": ORCHESTRATOR.backend.hf.model_id,
        "freeform_csg_enabled": True,
        "rag_templates_loaded": len(get_default_rag_library().templates),
        "outputs_dir": str(WORKSPACE_OUT),
        "rtx4060_recommended_models": RECOMMENDED_MODELS_RTX4060,
        "server_gpu_recommended_models": RECOMMENDED_MODELS_SERVER_GPU,
        "recommended_datasets": RECOMMENDED_DATASETS,
    }


@app.post("/api/config")
def update_backend_config(payload: BackendConfigPayload) -> Dict[str, Any]:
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
    safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (payload.part_name or "part")).strip("_") or "part"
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
    if resp.diagnostic_sheet_path and resp.diagnostic_sheet_path.exists():
        b64_diag = base64.b64encode(resp.diagnostic_sheet_path.read_bytes()).decode("ascii")
        out["diagnostic_sheet_base64"] = f"data:image/png;base64,{b64_diag}"
    return out


@app.post("/api/execute_code")
def execute_custom_code(payload: ExecuteCodePayload) -> Dict[str, Any]:
    """Re-compile user-edited PARAMS or custom CadQuery Python code directly from the Studio UI."""
    t0 = time.perf_counter()
    safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (payload.part_name or "part")).strip("_") or "part"
    part_dir = WORKSPACE_OUT / safe_name
    part_dir.mkdir(parents=True, exist_ok=True)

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

    exec_res = execute_cad_script(code)
    if not exec_res.success or exec_res.shape is None:
        raise HTTPException(
            status_code=400,
            detail=f"CadQuery Compilation Error: {exec_res.error}\n{exec_res.traceback_str}",
        )

    canon_shape = canonicalize_shape(exec_res.shape, CanonicalPoseConfig(origin_mode="center"))
    canon_mesh = shape_to_trimesh(canon_shape, tolerance=0.04)
    final_brep = inspect_shape(canon_shape, watertight_mesh=canon_mesh.is_watertight)
    assertions = compile_assertions_from_prompt(payload.prompt or "")
    final_tests = run_cad_tests(final_brep, assertions)

    step_path = part_dir / f"{safe_name}.step"
    stl_path = part_dir / f"{safe_name}.stl"
    code_path = part_dir / f"{safe_name}.py"
    diag_path = part_dir / f"{safe_name}_diagnostic.png"

    cq.exporters.export(canon_shape, str(step_path), exportType="STEP")
    cq.exporters.export(canon_shape, str(stl_path), exportType="STL", tolerance=0.04)
    code_path.write_text(code, encoding="utf-8")

    render_diagnostic_sheet(
        canon_mesh,
        output_path=diag_path,
        brep_report=final_brep,
        title=f"ForgeCAD Live Edit: {safe_name} (Pass={final_tests.pass_rate*100:.0f}%)",
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    generate_part_audit_report(
        part_name=safe_name,
        prompt=payload.prompt or "Custom Interactive Code / Parameter Edit",
        output_dir=part_dir,
        brep_report=final_brep,
        cad_tests=final_tests,
        telemetry=None,
        opt_result=None,
        similarity=None,
        selected_source="interactive_code_editor",
        code=code,
        total_time_ms=elapsed_ms,
        internal_confidence_score=final_tests.pass_rate * 100.0,
    )

    b64_diag = base64.b64encode(diag_path.read_bytes()).decode("ascii")
    return {
        "success": True,
        "part_name": safe_name,
        "selected_source": "interactive_code_editor",
        "internal_confidence_score": final_tests.pass_rate * 100.0,
        "cad_tests_pass_rate": final_tests.pass_rate,
        "is_valid_brep": final_brep.is_valid_brep,
        "is_watertight": final_brep.is_watertight,
        "num_cylindrical_holes": len(final_brep.cylindrical_holes),
        "final_code": code,
        "final_params": exec_res.params,
        "brep_detail": final_brep.to_summary_dict(),
        "cad_tests_detail": final_tests.to_dict(),
        "diagnostic_sheet_base64": f"data:image/png;base64,{b64_diag}",
        "total_time_ms": elapsed_ms,
    }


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
    bench_dir = REPO_ROOT / "benchmark_results"
    summary = run_hidden_target_benchmark(output_dir=bench_dir)
    return summary.to_dict()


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


STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ForgeCAD Studio — Agentic Prompt & Image to CAD</title>
<style>
  :root {
    --bg: #0b0f19;
    --panel: #131b2e;
    --panel-alt: #19233c;
    --border: #263554;
    --accent: #38bdf8;
    --green: #22c55e;
    --text: #f1f5f9;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 24px;
    background: #0f1629;
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge {
    background: rgba(56, 189, 248, 0.15);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }
  .nav-links a {
    color: var(--text);
    text-decoration: none;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 13px;
    margin-left: 8px;
  }
  .nav-links a:hover { border-color: var(--accent); color: var(--accent); }
  .layout {
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 20px;
    padding: 20px 24px;
    max-width: 1740px;
    margin: 0 auto;
  }
  @media (max-width: 1100px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 16px;
  }
  .card h3 {
    margin: 0 0 12px 0;
    font-size: 14px;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  label {
    display: block;
    font-size: 12px;
    color: var(--muted);
    margin: 10px 0 5px 0;
    font-weight: 600;
  }
  select, input[type="text"], input[type="password"], input[type="number"], textarea {
    width: 100%;
    background: #0b1020;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 13px;
    font-family: inherit;
  }
  textarea { min-height: 110px; resize: vertical; line-height: 1.45; }
  .code-editor {
    font-family: Consolas, "Courier New", monospace;
    min-height: 260px;
    font-size: 12.5px;
    background: #080c14;
  }
  .btn-primary {
    width: 100%;
    margin-top: 14px;
    padding: 12px 16px;
    background: linear-gradient(135deg, #0284c7, #2563eb);
    color: #fff;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
  }
  .btn-secondary {
    margin-top: 10px;
    padding: 9px 14px;
    background: var(--panel-alt);
    color: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-primary:hover, .btn-secondary:hover { filter: brightness(1.12); }
  .btn-primary:disabled, .btn-secondary:disabled { opacity: 0.55; cursor: wait; }
  .param-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .kpi .k-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kpi .k-val { font-size: 19px; font-weight: 700; margin-top: 4px; color: var(--text); }
  .dl-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 16px;
  }
  .dl-btn {
    background: var(--panel-alt);
    color: var(--accent);
    border: 1px solid var(--accent);
    padding: 8px 14px;
    border-radius: 8px;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
  }
  .dl-btn:hover { background: var(--accent); color: #000; }
  .diag-img {
    width: 100%;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: #090d16;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; background: #0f1629; }
  .status-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 99px;
    font-size: 11px;
    font-weight: 700;
    background: rgba(34, 197, 94, 0.18);
    color: var(--green);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h2 style="margin:0;font-size:20px;">ForgeCAD Studio</h2>
    <span class="badge">Freeform CSG + 18 Industrial Templates</span>
    <span class="badge">6-SubAgent Hybrid Engine</span>
  </div>
  <div class="nav-links">
    <a href="/benchmark-dashboard" target="_blank">10-Part Benchmark Dashboard</a>
    <a href="/docs" target="_blank">FastAPI Swagger (/docs)</a>
  </div>
</header>

<div class="layout">
  <!-- LEFT INPUT PANEL -->
  <div>
    <div class="card">
      <h3>1. Any Freeform Prompt or Image</h3>
      <label for="presetSelect">Optional Quick-Starter Examples (Or Type ANY Prompt Below!)</label>
      <select id="presetSelect" onchange="applyPreset()">
        <option value="">-- Type any freeform prompt below or pick an example --</option>
        <optgroup label="Freeform Everyday &amp; Structural Objects">
          <option value="ff_table">Table with 4 Corner Legs &amp; Rounded Top</option>
          <option value="ff_mug">Coffee Mug with Curved Side Handle</option>
          <option value="ff_knob">6-Lobe Star Handwheel Knob</option>
          <option value="ff_hex_cyl">Cylinder with Hexagonal Allen Socket &amp; Cross Hole</option>
          <option value="ff_dome">Hollow Hemisphere Dome with Top Hole</option>
          <option value="ff_pyramid">4-Tier Stepped Pyramid with Center Bore</option>
          <option value="ff_ibeam">Structural I-Beam Girder</option>
          <option value="ff_spool">Wire Spool / Dumbbell</option>
          <option value="ff_torus">Torus Donut Ring</option>
        </optgroup>
        <optgroup label="Industrial Mechanical &amp; Standards Parts">
          <option value="spur_gear">ISO Module 2 Spur Gear (18 Teeth + DIN 6885 Keyway)</option>
          <option value="flange">Flanged Pipe Coupling (110mm OD, 6x Bolt Circle)</option>
          <option value="pillow_block">Counterbored Pillow Block Bearing Housing</option>
          <option value="nema17">NEMA 17 Stepper Motor Standard Mount Plate</option>
          <option value="heatsink">7-Fin Extruded Aluminum Heatsink Block</option>
          <option value="l_bracket">Reinforced L-Bracket with Gusset Rib</option>
          <option value="u_clevis">Symmetric U-Channel Clevis Bracket</option>
          <option value="pulley">V-Belt Grooved Pulley Sheave Wheel</option>
          <option value="clamp_collar">Slotted Shaft Clamping Collar</option>
          <option value="elbow90">90-Degree Flanged Pipe Elbow Manifold</option>
          <option value="insulator">Ribbed Cylindrical Standoff Insulator</option>
        </optgroup>
      </select>

      <label for="partName">Part Output Name</label>
      <input type="text" id="partName" value="custom_part" />

      <label for="promptInput">Natural Language Prompt (Works with ANY Freeform Shape or Mechanical Part)</label>
      <textarea id="promptInput" placeholder="Describe any 3D object, dimensions, holes, bosses, legs, lobes, slots, or fillets...">Create a rectangular table with top 140 x 90 x 12 mm and 4 legs of height 70 mm and diameter 12 mm with rounded corners of 4 mm.</textarea>

      <label for="imageInput">Optional Reference Image / Blueprint (.png / .jpg)</label>
      <input type="file" id="imageInput" accept="image/*" style="color:var(--muted);font-size:12px;" />

      <button class="btn-primary" id="genBtn" onclick="runGenerate()">
        Generate 3D CAD Model (.STEP + .STL + .PY)
      </button>
      <div id="statusMsg" style="margin-top:10px;font-size:12.5px;color:var(--muted);"></div>
    </div>

    <div class="card">
      <h3>2. Live Parameter Editor (PARAMS)</h3>
      <div id="paramContainer" class="param-grid">
        <div style="color:var(--muted);font-size:12px;grid-column:1/-1;">
          Generate a part to unlock instant dimension tweaking sliders/inputs.
        </div>
      </div>
      <button class="btn-secondary" id="applyParamsBtn" style="width:100%;display:none;" onclick="runExecuteCode(true)">
        Update Dimensions &amp; Re-Build 3D Solid
      </button>
    </div>

    <div class="card">
      <h3>3. Optional LLM / VLM Backend Connection</h3>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px;">
        Works 100% offline out-of-the-box via <code>FreeformCSGCompiler</code> + 18 RAG Templates. Connect Ollama, OpenAI, OpenRouter, or Gemini below for LLM-powered synthesis:
      </div>
      <label for="cfgBaseUrl">API Base URL (e.g. http://localhost:11434/v1 for Ollama)</label>
      <input type="text" id="cfgBaseUrl" value="https://api.openai.com/v1" />
      <label for="cfgModel">Model Name (e.g. gpt-4o, qwen2.5-coder:7b)</label>
      <input type="text" id="cfgModel" value="gpt-4o" />
      <label for="cfgApiKey">API Key (leave blank for local Ollama)</label>
      <input type="password" id="cfgApiKey" placeholder="sk-..." />
      <button class="btn-secondary" style="width:100%;" onclick="saveBackendConfig()">Save Backend Settings</button>
      <div id="cfgStatus" style="margin-top:6px;font-size:12px;color:var(--green);"></div>
    </div>
  </div>

  <!-- RIGHT RESULTS PANEL -->
  <div>
    <div class="kpi-row">
      <div class="kpi"><div class="k-label">Selected Engine</div><div class="k-val" id="kpiSource" style="font-size:13.5px;">-</div></div>
      <div class="kpi"><div class="k-label">Confidence / Score</div><div class="k-val" id="kpiConf">-</div></div>
      <div class="kpi"><div class="k-label">CADTests Pass Rate</div><div class="k-val" id="kpiTests">-</div></div>
      <div class="kpi"><div class="k-label">B-Rep Valid / Solids</div><div class="k-val" id="kpiBrep">-</div></div>
      <div class="kpi"><div class="k-label">Cylindrical Holes</div><div class="k-val" id="kpiHoles">-</div></div>
      <div class="kpi"><div class="k-label">Total Latency</div><div class="k-val" id="kpiTime">-</div></div>
    </div>

    <div class="dl-bar" id="dlBar" style="display:none;">
      <a class="dl-btn" id="dlStep" href="#" download>Download .STEP (CAD)</a>
      <a class="dl-btn" id="dlStl" href="#" download>Download .STL (Mesh)</a>
      <a class="dl-btn" id="dlPy" href="#" download>Download .PY (CadQuery)</a>
      <a class="dl-btn" id="dlReport" href="#" download>Download Audit Report (.MD)</a>
      <span id="folderHint" style="font-size:12px;color:var(--muted);align-self:center;"></span>
    </div>

    <div class="card">
      <h3>7-View Orthographic &amp; Isometric Diagnostic Sheet</h3>
      <img id="diagImg" class="diag-img" style="display:none;" alt="7-View Diagnostic Sheet" />
      <div id="diagPlaceholder" style="padding:50px;text-align:center;color:var(--muted);">
        Your 7-view orthographic + isometric shaded render and B-Rep specification card will appear here.
      </div>
    </div>

    <div class="card">
      <h3>Interactive Parametric CadQuery Code Editor (Edit Any Line &amp; Re-Compile!)</h3>
      <textarea id="codeBox" class="code-editor" spellcheck="false"># Parametric CadQuery Python script will appear here. You can also write or edit any CadQuery script directly and click "Re-Compile Edited Python Code" below!</textarea>
      <button class="btn-secondary" onclick="runExecuteCode(false)">
        Re-Compile Edited Python Code (.STEP + .STL)
      </button>
    </div>

    <div class="card">
      <h3>6-SubAgent Execution Telemetry</h3>
      <table>
        <thead>
          <tr><th>Sub-Agent</th><th>Role</th><th>Status</th><th>Time (ms)</th><th>Diagnostic Summary</th></tr>
        </thead>
        <tbody id="telemetryBody">
          <tr><td colspan="5" style="color:var(--muted);">No run executed yet.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
const PRESETS = {
  ff_table: {
    name: "table_with_4_legs",
    prompt: "Create a rectangular table with top 140 x 90 x 12 mm and 4 legs of height 70 mm and diameter 12 mm with rounded corners of 4 mm."
  },
  ff_mug: {
    name: "coffee_mug_handle",
    prompt: "Design a coffee mug with outer diameter 80 mm, height 95 mm, wall thickness 5 mm, and a curved side handle."
  },
  ff_knob: {
    name: "star_handwheel_knob",
    prompt: "Build a 6-lobe star handwheel knob with outer diameter 64 mm, thickness 18 mm, and a 10 mm center hole."
  },
  ff_hex_cyl: {
    name: "cylinder_hex_socket",
    prompt: "Make a cylinder of diameter 55 mm and height 45 mm with a 22 mm hexagonal hole through the center and a cross hole."
  },
  ff_dome: {
    name: "hollow_hemisphere_dome",
    prompt: "Build a hollow hemisphere dome of diameter 70 mm and wall thickness 5 mm with a 12 mm top hole."
  },
  ff_pyramid: {
    name: "stepped_pyramid",
    prompt: "Build a 4-tier stepped pyramid with base 90 x 90 mm, height 64 mm, and a 12 mm central hole."
  },
  ff_ibeam: {
    name: "structural_i_beam",
    prompt: "Make a structural I-beam with length 150 mm, width 64 mm, height 84 mm, and web thickness 8 mm."
  },
  ff_spool: {
    name: "wire_spool_bobbin",
    prompt: "Create a wire spool bobbin with flange diameter 72 mm, total height 60 mm, and a 14 mm center bore."
  },
  ff_torus: {
    name: "torus_donut_ring",
    prompt: "Make a torus donut ring with outer diameter 80 mm and tube diameter 18 mm."
  },
  spur_gear: {
    name: "spur_gear_keyway",
    prompt: "Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot."
  },
  flange: {
    name: "flanged_hub_coupling",
    prompt: "Design a circular flanged pipe coupling with flange diameter 110 mm, flange thickness 14 mm, raised hub diameter 58 mm, total height 38 mm, central through bore diameter 32 mm, and 6 bolt holes of diameter 10 mm on a bolt circle diameter of 86 mm."
  },
  pillow_block: {
    name: "counterbored_pillow_block",
    prompt: "Create a counterbored bearing housing pillow block with base length 120 mm, base width 44 mm, base thickness 16 mm, boss outer diameter 60 mm, boss height 42 mm, through bore diameter 26 mm, counterbore diameter 42 mm with counterbore depth 12 mm, and 2 mounting bolt holes of diameter 11 mm with spacing 92 mm x 0 mm."
  },
  nema17: {
    name: "nema17_mount_plate",
    prompt: "Create a flat rectangular NEMA 17 stepper motor mounting plate with thickness 6 mm and corner fillet 3 mm."
  },
  heatsink: {
    name: "extruded_fin_heatsink",
    prompt: "Create an extruded aluminum heatsink block with length 76 mm, width 54 mm, base thickness 6 mm, 7 vertical cooling fins of fin height 22 mm and fin thickness 3 mm, with mounting holes of diameter 4.5 mm."
  },
  l_bracket: {
    name: "reinforced_l_bracket",
    prompt: "Build a reinforced L-bracket with base length 80 mm, width 56 mm, vertical height 70 mm, wall thickness 10 mm, central gusset rib, and mounting holes of diameter 9 mm."
  },
  u_clevis: {
    name: "u_clevis_bracket",
    prompt: "Create a symmetric U-channel clevis bracket with outer span 84 mm x 46 mm x 58 mm, wall thickness 10 mm, coaxial side pin holes of diameter 14 mm, and a bottom mounting hole of diameter 10 mm."
  },
  pulley: {
    name: "v_belt_pulley",
    prompt: "Design a V-belt pulley sheave wheel with outer diameter 96 mm, rim width 22 mm, groove depth 8 mm, groove width 10 mm, hub diameter 36 mm, hub height 28 mm, and central bore diameter 16 mm."
  },
  clamp_collar: {
    name: "shaft_clamp_collar",
    prompt: "Create a slotted shaft clamp collar with outer diameter 48 mm, inner bore diameter 20 mm, thickness 16 mm, slot width 3 mm, and clamp bolt hole of diameter 5.5 mm."
  },
  elbow90: {
    name: "flanged_90deg_elbow",
    prompt: "Create a 90-degree flanged pipe elbow manifold with flange diameter 84 mm, flange thickness 10 mm, pipe outer diameter 42 mm, central bore diameter 26 mm, and 4 bolt holes of diameter 8.5 mm on a bolt circle diameter of 66 mm."
  },
  insulator: {
    name: "ribbed_standoff_insulator",
    prompt: "Design a ribbed cylindrical standoff insulator bushing with core diameter 32 mm, rib outer diameter 64 mm, total height 72 mm, 4 radial ribs of thickness 6 mm, and a central bore diameter of 14 mm."
  }
};

function applyPreset() {
  const key = document.getElementById("presetSelect").value;
  if (PRESETS[key]) {
    document.getElementById("partName").value = PRESETS[key].name;
    document.getElementById("promptInput").value = PRESETS[key].prompt;
  }
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function renderParamInputs(params) {
  const container = document.getElementById("paramContainer");
  const btn = document.getElementById("applyParamsBtn");
  container.innerHTML = "";
  const keys = Object.keys(params || {});
  if (keys.length === 0) {
    btn.style.display = "none";
    return;
  }
  btn.style.display = "block";
  for (const k of keys) {
    const div = document.createElement("div");
    div.innerHTML = `<label style="margin:2px 0;">${k}</label><input type="number" step="0.5" data-param-key="${k}" value="${params[k]}" />`;
    container.appendChild(div);
  }
}

function updateUIWithResponse(data) {
  const pName = data.part_name;
  document.getElementById("kpiSource").textContent = data.selected_source;
  document.getElementById("kpiConf").textContent = (data.internal_confidence_score || 0).toFixed(1) + "%";
  document.getElementById("kpiTests").textContent = ((data.cad_tests_pass_rate || 0) * 100).toFixed(0) + "%";
  document.getElementById("kpiBrep").textContent = (data.is_valid_brep ? "VALID" : "INVALID") + " (" + (data.brep_detail ? data.brep_detail.num_solids : 1) + " solid)";
  document.getElementById("kpiHoles").textContent = data.num_cylindrical_holes ?? 0;
  document.getElementById("kpiTime").textContent = Math.round(data.total_time_ms || 0) + " ms";

  const dlBar = document.getElementById("dlBar");
  dlBar.style.display = "flex";
  const ts = Date.now();
  document.getElementById("dlStep").href = `/api/files/${pName}/${pName}.step?t=${ts}`;
  document.getElementById("dlStl").href = `/api/files/${pName}/${pName}.stl?t=${ts}`;
  document.getElementById("dlPy").href = `/api/files/${pName}/${pName}.py?t=${ts}`;
  document.getElementById("dlReport").href = `/api/files/${pName}/${pName}_report.md?t=${ts}`;
  document.getElementById("folderHint").textContent = `Saved in: outputs/${pName}/`;

  if (data.diagnostic_sheet_base64) {
    const img = document.getElementById("diagImg");
    img.src = data.diagnostic_sheet_base64;
    img.style.display = "block";
    document.getElementById("diagPlaceholder").style.display = "none";
  }

  if (data.telemetry) {
    const tbody = document.getElementById("telemetryBody");
    tbody.innerHTML = "";
    for (const t of (data.telemetry.traces || [])) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><b>${t.agent_name}</b></td><td>${t.role}</td><td><span class="status-pill">${t.status.toUpperCase()}</span></td><td>${(t.duration_ms || 0).toFixed(1)}</td><td>${t.summary}</td>`;
      tbody.appendChild(tr);
    }
  }

  document.getElementById("codeBox").value = data.final_code || "";
  renderParamInputs(data.final_params || {});
}

async function runGenerate() {
  const btn = document.getElementById("genBtn");
  const status = document.getElementById("statusMsg");
  btn.disabled = true;
  status.textContent = "Synthesizing 3D B-Rep Solid & Rendering 7-View Diagnostic Sheet...";

  try {
    let imgB64 = null;
    const fileInput = document.getElementById("imageInput");
    if (fileInput.files && fileInput.files[0]) {
      imgB64 = await fileToBase64(fileInput.files[0]);
    }
    const partName = document.getElementById("partName").value || "custom_part";
    const prompt = document.getElementById("promptInput").value || "";

    const res = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: prompt,
        part_name: partName,
        image_base64: imgB64,
        n_candidates: 3,
        enable_param_optimization: true
      })
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      status.textContent = "Error: " + (data.detail || "Generation failed");
      return;
    }
    updateUIWithResponse(data);
    status.textContent = `Completed! Saved .STEP, .STL, .PY, and Audit Report to outputs/${data.part_name}/`;
  } catch (err) {
    status.textContent = "Request failed: " + err;
  } finally {
    btn.disabled = false;
  }
}

async function runExecuteCode(useParamInputs) {
  const status = document.getElementById("statusMsg");
  status.textContent = "Re-compiling CadQuery solid & updating 7-view diagnostic sheet...";
  const partName = document.getElementById("partName").value || "custom_part";
  const prompt = document.getElementById("promptInput").value || "";
  const code = document.getElementById("codeBox").value || "";

  let overrides = null;
  if (useParamInputs) {
    overrides = {};
    document.querySelectorAll("[data-param-key]").forEach(inp => {
      overrides[inp.getAttribute("data-param-key")] = parseFloat(inp.value);
    });
  }

  try {
    const res = await fetch("/api/execute_code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        part_name: partName,
        prompt: prompt,
        code: code,
        override_params: overrides
      })
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      status.textContent = "Error: " + (data.detail || "Compilation failed");
      return;
    }
    updateUIWithResponse(data);
    status.textContent = `Updated 3D model in ${Math.round(data.total_time_ms)} ms!`;
  } catch (err) {
    status.textContent = "Re-compile failed: " + err;
  }
}

async function saveBackendConfig() {
  const baseUrl = document.getElementById("cfgBaseUrl").value;
  const model = document.getElementById("cfgModel").value;
  const apiKey = document.getElementById("cfgApiKey").value;
  const res = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_url: baseUrl, model: model, api_key: apiKey })
  });
  const data = await res.json();
  document.getElementById("cfgStatus").textContent =
    data.vlm_api_configured
      ? `Active: ${data.vlm_model} @ ${data.vlm_base_url}`
      : "Offline FreeformCSG + 18 RAG Templates Active";
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def studio_home() -> HTMLResponse:
    return HTMLResponse(STUDIO_HTML)
