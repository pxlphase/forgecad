"""ForgeCAD FastAPI Server & Interactive Standalone Engineering Studio (`http://localhost:8080`).

Provides:
1. Interactive Standalone Web Studio (`GET /`):
   - Prompt & 2D Image input with 18 one-click industrial CAD presets
   - Live 7-view diagnostic sheet viewer
   - 6-SubAgent execution telemetry & CSG Feature Decomposition Plan viewer
   - OpenCascade B-Rep topology & cylindrical hole inspector table
   - One-click `.STEP`, `.STL`, `.PY`, and `_report.md` downloads
   - Built-in link to the 10-part Hidden-Target Benchmark Dashboard (`GET /benchmark-dashboard`)
2. REST API Endpoints:
   - `POST /api/generate`: Prompt and/or Base64 image -> `.step`, `.stl`, `.py`, diagnostic render, and audit report.
   - `POST /api/evaluate`: Candidate vs. Target similarity across `raw`, `normalized`, and `icp_24`.
   - `POST /api/benchmark`: Runs the 10-part hidden-target benchmark suite.
   - `GET /api/templates`: Returns all 18 Parametric RAG Library templates.
   - `GET /api/health`: Hardware & backend status.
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
    title="ForgeCAD: Hybrid Agentic Prompt & Image to CAD Studio",
    version="0.2.0",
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
        "outputs_dir": str(WORKSPACE_OUT),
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
    out["telemetry"] = resp.telemetry.to_dict() if resp.telemetry else None
    out["brep_detail"] = resp.brep_report.to_dict() if resp.brep_report else None
    out["cad_tests_detail"] = resp.cad_tests_result.to_dict() if resp.cad_tests_result else None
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
        "<p>Click <b>Run 10-Part Benchmark</b> in the studio or double-click <code>Run_Benchmark_Dashboard.bat</code>.</p>"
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
    --accent-hover: #0ea5e9;
    --green: #22c55e;
    --amber: #f59e0b;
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
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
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
    grid-template-columns: 430px 1fr;
    gap: 20px;
    padding: 20px 24px;
    max-width: 1700px;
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
    font-size: 15px;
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
  select, input[type="text"], textarea {
    width: 100%;
    background: #0b1020;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 13px;
    font-family: inherit;
  }
  textarea { min-height: 115px; resize: vertical; line-height: 1.45; }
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
  .btn-primary:hover { filter: brightness(1.1); }
  .btn-primary:disabled { opacity: 0.55; cursor: wait; }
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
  .kpi .k-val { font-size: 20px; font-weight: 700; margin-top: 4px; color: var(--text); }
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
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }
  th, td {
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
  }
  th { color: var(--muted); font-weight: 600; background: #0f1629; }
  pre {
    background: #080c14;
    border: 1px solid var(--border);
    padding: 12px;
    border-radius: 8px;
    overflow-x: auto;
    font-size: 12px;
    color: #cbd5e1;
  }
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
    <span class="badge">6-SubAgent Hybrid Engine</span>
    <span class="badge">18 Parametric Templates</span>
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
      <h3>1. Synthesis Input (Prompt &amp; Image)</h3>
      <label for="presetSelect">Quick-Load Industrial Preset (18 Templates)</label>
      <select id="presetSelect" onchange="applyPreset()">
        <option value="">-- Select a preset or write your own prompt --</option>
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
        <option value="conical_nozzle">Hollow Conical Reducer Nozzle</option>
      </select>

      <label for="partName">Part Output Name</label>
      <input type="text" id="partName" value="custom_part" />

      <label for="promptInput">Natural Language Engineering Specification</label>
      <textarea id="promptInput">Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot.</textarea>

      <label for="imageInput">Optional Reference Image / Blueprint (.png / .jpg)</label>
      <input type="file" id="imageInput" accept="image/*" style="color:var(--muted);font-size:12px;" />

      <button class="btn-primary" id="genBtn" onclick="runGenerate()">
        Generate Verified CAD Model (.STEP + .STL + .PY)
      </button>
      <div id="statusMsg" style="margin-top:10px;font-size:12.5px;color:var(--muted);"></div>
    </div>

    <div class="card">
      <h3>2. CSG Feature Plan &amp; Standards</h3>
      <pre id="csgPlanBox" style="white-space:pre-wrap;">Click "Generate Verified CAD Model" to view the TopologyPlannerSubAgent CSG decomposition plan.</pre>
    </div>
  </div>

  <!-- RIGHT RESULTS PANEL -->
  <div>
    <div class="kpi-row">
      <div class="kpi"><div class="k-label">Selected Backend</div><div class="k-val" id="kpiSource" style="font-size:14px;">-</div></div>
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

    <div class="card">
      <h3>Synthesized Parametric CadQuery Code (PARAMS + build)</h3>
      <pre id="codeBox"># Parametric CadQuery Python script will appear here</pre>
    </div>
  </div>
</div>

<script>
const PRESETS = {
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
  },
  conical_nozzle: {
    name: "conical_reducer_nozzle",
    prompt: "Model a hollow conical reducer bushing with bottom diameter 80 mm, top diameter 44 mm, height 56 mm, and a central through bore diameter of 28 mm."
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

async function runGenerate() {
  const btn = document.getElementById("genBtn");
  const status = document.getElementById("statusMsg");
  btn.disabled = true;
  status.textContent = "Running 6-SubAgent Synthesis, OpenCascade B-Rep Verification & 7-View Rendering...";

  try {
    let imgB64 = null;
    const fileInput = document.getElementById("imageInput");
    if (fileInput.files && fileInput.files[0]) {
      imgB64 = await fileToBase64(fileInput.files[0]);
    }
    const partName = document.getElementById("partName").value || "submission_part";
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
      btn.disabled = false;
      return;
    }

    const pName = data.part_name;
    document.getElementById("kpiSource").textContent = data.selected_source;
    document.getElementById("kpiConf").textContent = (data.internal_confidence_score || 0).toFixed(1) + "%";
    document.getElementById("kpiTests").textContent = ((data.cad_tests_pass_rate || 0) * 100).toFixed(0) + "%";
    document.getElementById("kpiBrep").textContent = (data.is_valid_brep ? "VALID" : "INVALID") + " (" + (data.brep_detail ? data.brep_detail.num_solids : 1) + " solid)";
    document.getElementById("kpiHoles").textContent = data.num_cylindrical_holes ?? 0;
    document.getElementById("kpiTime").textContent = Math.round(data.total_time_ms || 0) + " ms";

    // Downloads
    const dlBar = document.getElementById("dlBar");
    dlBar.style.display = "flex";
    document.getElementById("dlStep").href = `/api/files/${pName}/${pName}.step`;
    document.getElementById("dlStl").href = `/api/files/${pName}/${pName}.stl`;
    document.getElementById("dlPy").href = `/api/files/${pName}/${pName}.py`;
    document.getElementById("dlReport").href = `/api/files/${pName}/${pName}_report.md`;
    document.getElementById("folderHint").textContent = `Saved in: outputs/${pName}/`;

    // Diagnostic Sheet
    if (data.diagnostic_sheet_base64) {
      const img = document.getElementById("diagImg");
      img.src = data.diagnostic_sheet_base64;
      img.style.display = "block";
      document.getElementById("diagPlaceholder").style.display = "none";
    }

    // Telemetry & CSG Plan
    if (data.telemetry) {
      const plan = data.telemetry.csg_plan || {};
      document.getElementById("csgPlanBox").textContent = JSON.stringify(plan, null, 2);
      const tbody = document.getElementById("telemetryBody");
      tbody.innerHTML = "";
      for (const t of (data.telemetry.traces || [])) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><b>${t.agent_name}</b></td><td>${t.role}</td><td><span class="status-pill">${t.status.toUpperCase()}</span></td><td>${(t.duration_ms || 0).toFixed(1)}</td><td>${t.summary}</td>`;
        tbody.appendChild(tr);
      }
    }

    document.getElementById("codeBox").textContent = data.final_code || "";
    status.textContent = `Completed! Saved .STEP, .STL, .PY, and Audit Report to outputs/${pName}/`;
  } catch (err) {
    status.textContent = "Request failed: " + err;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def studio_home() -> HTMLResponse:
    return HTMLResponse(STUDIO_HTML)
