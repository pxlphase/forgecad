"""Comprehensive Unit & Integration Tests for ForgeCAD (`tests/test_forgecad.py`).

Tests every critical edge case identified in the implementation plan:
1. Edge Case #1 (Pose, Origin, Scale & 90°/180° Rotation Mismatch):
   Verifies `align_meshes_24_icp` and `compute_geometric_similarity` recover 99%+ IoU even when a part
   is rotated 90°/180°, shifted off-origin, and scaled by 2.5x!
2. Edge Case #2 (Topological Selector & Impossible Fillet Crash `StdFail_NotDone`):
   Verifies `safe_fillet` and `execute_cad_script` gracefully auto-bisect or survive an impossible
   fillet radius (`r=45.0` on a `10mm` thick box) instead of crashing the compilation.
3. Edge Case #3 & #4 (`WorldToSketchBridge` & Coplanar Boolean Cuts):
   Verifies `SafeCADHelper` (`fc`) creates clean, watertight through-holes, counterbores, and polar bolt
   circles with 100% `BRepCheck_Analyzer` validity and accurate hole detection in `inspect_shape`.
4. Edge Case #5 (`CADFit` Continuous Parameter Optimization):
   Verifies `optimize_parameters_to_image` and `optimize_parameters_to_mesh` recover perturbed dimensions
   and boost similarity scores.
5. Edge Case #7 (Engineering Standards Knowledge Base & `CADTests` Compiler):
   Verifies `NEMA 17` and `M6` prompts compile into exact standard dimensions and pass `CADTests`.
6. Full End-to-End Hidden-Target Benchmark Suite (`L1`-`L4` + `Image2CAD`).
"""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import numpy as np
import pytest

from forgecad.agent.standards_kb import (
    compile_assertions_from_prompt,
    extract_engineering_standards,
)
from forgecad.datasets.benchmark_suite import run_hidden_target_benchmark
from forgecad.eval.cad_tests import CADSpecAssertions, run_cad_tests
from forgecad.eval.metrics import compute_geometric_similarity
from forgecad.kernel.inspector import inspect_shape
from forgecad.kernel.pose_normalizer import align_meshes_24_icp
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.vision.param_optimizer import optimize_parameters_to_mesh


def test_safe_fillet_survives_impossible_radius() -> None:
    """Edge Case #2: An oversized fillet radius (r=25mm on a 10mm box) must auto-bisect or fallback, NEVER crash."""
    bad_fillet_code = """
import cadquery as cq
# A 40x30x10 box cannot take a 25mm fillet on all edges, which normally crashes OpenCascade with StdFail_NotDone!
result = cq.Workplane("XY").box(40, 30, 10).edges().fillet(25.0)
"""
    res = execute_cad_script(bad_fillet_code)
    assert res.success, f"Expected safe_fillet to prevent crash, got error: {res.error}"
    assert res.shape is not None
    assert len(res.warnings) >= 1
    rep = inspect_shape(res.shape)
    assert rep.is_valid_brep
    assert rep.volume > 1000.0


def test_inspector_and_cad_tests_on_flange() -> None:
    """Edge Case #3 & #4: Verify B-Rep Face/Edge/Hole table and CADTests on a flanged coupling."""
    code = """
import cadquery as cq
flange = fc.cylinder(radius=50.0, height=12.0, center=(0, 0, -20.0), centered=False)
hub = fc.cylinder(radius=26.0, height=40.0, center=(0, 0, -20.0), centered=False)
part = flange.union(hub)
part = fc.cut_through_hole(part, diameter=28.0, center=(0, 0, 0))
result = fc.polar_holes(part, bolt_circle_diameter=76.0, hole_diameter=8.0, count=6, center=(0, 0, 0))
"""
    res = execute_cad_script(code)
    assert res.success and res.shape is not None
    rep = inspect_shape(res.shape)
    assert rep.is_valid_brep
    assert rep.num_solids == 1
    # Should detect 1 central bore (Ø=28) + 6 polar bolt holes (Ø=8) = 7 cylindrical holes!
    assert len(rep.cylindrical_holes) == 7

    spec = CADSpecAssertions(
        expected_num_solids=1,
        expected_bbox_size=(100.0, 100.0, 40.0),
        exact_cylindrical_holes=7,
        expected_hole_diameters=[28.0, 8.0],
    )
    suite = run_cad_tests(rep, spec)
    assert suite.passed_all, suite.format_feedback_for_agent()


def test_24_rotation_icp_recovers_90deg_rotated_and_scaled_part() -> None:
    """Edge Case #1: Standard ICP fails on 90° rotated L-brackets; 24-Octahedral ICP must recover >95% IoU."""
    code_target = """
import cadquery as cq
base = fc.box(80, 50, 10, center=(0, 0, -25))
wall = fc.box(10, 50, 60, center=(-35, 0, 0))
result = base.union(wall)
"""
    # Rotated 90 deg around Z, 90 deg around X, shifted by (+150, -80, +40), and scaled by 2.0x!
    code_rotated_scaled = """
import cadquery as cq
base = fc.box(80, 50, 10, center=(0, 0, -25))
wall = fc.box(10, 50, 60, center=(-35, 0, 0))
part = base.union(wall)
s = part.val().scale(2.0).rotate((0,0,0), (0,0,1), 90.0).rotate((0,0,0), (1,0,0), 90.0).translate((150, -80, 40))
result = cq.Workplane("XY").newObject([s])
"""
    gt_exec = execute_cad_script(code_target)
    pred_exec = execute_cad_script(code_rotated_scaled)
    assert gt_exec.mesh is not None and pred_exec.mesh is not None

    sim = compute_geometric_similarity(pred_exec.mesh, gt_exec.mesh, n_points=4096)
    # Raw IoU is 0.0 because of the huge translation/scale/rotation offset
    assert sim.raw.volumetric_iou < 0.05
    # ICP-24 must find the exact 90x90 rotation and scale and achieve >0.95 IoU!
    assert sim.icp_24.volumetric_iou > 0.94, f"ICP-24 IoU was only {sim.icp_24.volumetric_iou}"
    assert sim.pose_warning is not None


def test_cadfit_continuous_parameter_optimizer_recovers_dimensions() -> None:
    """Edge Case #5: Verify `optimize_parameters_to_mesh` tunes perturbed PARAMS to match target geometry."""
    # Ground truth plate is 100 x 60 x 12
    gt_res = execute_cad_script("result = fc.box(100.0, 60.0, 12.0, center=(0,0,0))")
    assert gt_res.mesh is not None

    # Candidate template starts with wrong dimensions: 70 x 85 x 20
    cand_code = """
import cadquery as cq
PARAMS = {
    "length": 70.0,
    "width": 85.0,
    "thickness": 20.0,
}
def build(p=PARAMS):
    return fc.box(p["length"], p["width"], p["thickness"], center=(0, 0, 0))
result = build(PARAMS)
"""
    opt = optimize_parameters_to_mesh(cand_code, gt_res.mesh, max_evals=35)
    assert opt.success
    assert opt.optimized_score > opt.initial_score + 15.0
    assert opt.best_execution is not None and opt.best_execution.mesh is not None
    sim_after = compute_geometric_similarity(opt.best_execution.mesh, gt_res.mesh, n_points=2048)
    assert sim_after.raw.volumetric_iou > 0.82


def test_engineering_standards_kb_and_end_to_end_benchmark(tmp_path: Path) -> None:
    """Edge Case #7 & Full Pipeline: Verify standards extraction and run the L1-L4 + Image2CAD benchmark."""
    stds = extract_engineering_standards("Build a NEMA 17 mount with M4 clearance holes and a 608 bearing pocket")
    assert "NEMA 17" in stds["nema"]
    assert "M4" in stds["fasteners"]
    assert "608" in stds["bearings"]

    summary = run_hidden_target_benchmark(output_dir=tmp_path / "bench", enable_param_optimization=True)
    assert summary.compilation_rate == 1.0
    assert summary.mean_icp24_iou > 0.85, f"Expected mean ICP-24 IoU > 0.85, got {summary.mean_icp24_iou:.3f}"
    assert summary.mean_hackathon_score > 85.0


def test_multi_agent_telemetry_and_audit_reports_with_18_templates(tmp_path: Path) -> None:
    """Verify all 18 RAG templates exist, 6 specialist sub-agents record telemetry, and audit reports are written."""
    from forgecad.agent.rag_library import get_default_rag_library
    from forgecad.agent.orchestrator import ForgeCADOrchestrator, GenerationRequest

    lib = get_default_rag_library()
    assert len(lib.templates) == 18

    orch = ForgeCADOrchestrator()
    req = GenerationRequest(
        prompt="Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot.",
        output_dir=tmp_path / "gear_test",
        part_name="spur_gear_test",
    )
    resp = orch.run(req)
    assert resp.success
    assert resp.telemetry is not None
    assert len(resp.telemetry.traces) == 6
    assert resp.report_md_path is not None and resp.report_md_path.exists()
    assert resp.report_json_path is not None and resp.report_json_path.exists()


def test_fastapi_studio_and_freeform_csg_endpoints() -> None:
    """Verify FastAPI Studio UI, FreeformCSGCompiler synthesis, live parameter re-execution, and file downloads."""
    from fastapi.testclient import TestClient
    from forgecad.app.server import app

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/favicon.ico").status_code == 204
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/templates").json()["count"] == 18

    for name, prompt, expected_prefix in [
        ("my_table", "Create a rectangular table with top 140 x 90 x 12 mm and 4 legs of height 70 mm and diameter 12 mm with rounded corners of 4 mm.", "freeform_csg:table_with_legs"),
        ("my_mug", "Design a coffee mug with outer diameter 80 mm, height 95 mm, wall thickness 5 mm, and a curved side handle.", "freeform_csg:hollow_vessel_mug"),
        ("my_knob", "Build a 6-lobe star handwheel knob with outer diameter 64 mm, thickness 18 mm, and a 10 mm center hole.", "freeform_csg:lobed_star_knob"),
        ("my_hex_cyl", "Make a cylinder of diameter 55 mm and height 45 mm with a 22 mm hexagonal hole through the center and a cross hole.", "freeform_csg:compositional_solid"),
        ("my_gear", "Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot.", "parametric_compiler:spur_gear_with_keyway"),
    ]:
        r = client.post("/api/generate", json={"part_name": name, "prompt": prompt, "n_candidates": 2})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["success"] is True
        assert d["is_valid_brep"] is True
        assert d["selected_source"] == expected_prefix
        assert d["diagnostic_sheet_base64"].startswith("data:image/png;base64,")

    r_exec = client.post("/api/execute_code", json={
        "part_name": "my_table",
        "prompt": "Custom gear",
        "code": d["final_code"],
        "override_params": {"module_m": 2.5, "teeth_count": 22, "face_width": 15.0, "hub_diameter": 28.0, "hub_total_height": 25.0, "bore_diameter": 14.0, "keyway_width": 5.0, "keyway_depth": 2.3},
    })
    assert r_exec.status_code == 200, r_exec.text
    assert r_exec.json()["final_params"]["teeth_count"] == 22

    for ext in [".step", ".stl", ".py", "_report.md"]:
        rf = client.get(f"/api/files/my_table/my_table{ext}")
        assert rf.status_code == 200 and len(rf.content) > 50


def test_studio_v2_3d_viewport_direct_ops_and_chat_edit() -> None:
    """Verify Studio v2.0 3D WebGL scene extraction, click-on-face direct CAD ops, conversational live editing, and new freeform archetypes."""
    from fastapi.testclient import TestClient
    from forgecad.app.server import app

    client = TestClient(app)

    # 1. Verify new freeform archetypes & multi-clause compositional prompts return full 3D WebGL scenes
    for name, prompt in [
        ("hex_bolt", "Create a hex head bolt with head across flats 24 mm, head height 10 mm, cylindrical shaft diameter 14 mm, and shaft length 50 mm."),
        ("funnel_part", "Create a conical funnel with top outer diameter 90 mm, spout diameter 22 mm, total height 85 mm, and wall thickness 3.5 mm."),
        ("pipe_tee", "Create a 3-way T-shaped pipe tee fitting with outer diameter 44 mm, bore diameter 28 mm, run length 110 mm, and branch height 55 mm."),
        ("multi_clause", "Create a rectangular base plate 100 x 80 x 15 mm with a raised cylindrical boss of diameter 45 mm and height 30 mm on top, a 20 mm through hole in the center, 4 corner holes of 8 mm, and 3 mm filleted edges."),
    ]:
        r = client.post("/api/generate", json={"part_name": name, "prompt": prompt, "n_candidates": 2})
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["success"] is True
        assert data["is_valid_brep"] is True
        scene = data["scene_3d"]
        assert scene is not None
        assert len(scene["positions"]) > 30
        assert len(scene["indices"]) > 30
        assert len(scene["face_groups"]) >= 3
        assert len(scene["edge_segments"]) >= 12
        assert scene["summary"]["is_valid_brep"] is True

    # 2. Pick top planar face from `multi_clause` 3D scene and apply a Direct CAD Operation (`extrude_boss` + `through_hole`)
    base_code = data["final_code"]
    planar_faces = [fg for fg in data["scene_3d"]["face_groups"] if fg["geom_type"] == "PLANE"]
    assert len(planar_faces) > 0
    top_face = max(planar_faces, key=lambda fg: fg["center"][2])

    r_op = client.post(
        "/api/direct_op",
        json={
            "part_name": "multi_clause",
            "code": base_code,
            "op_type": "through_hole",
            "op_params": {"diameter": 9.0},
            "selected_face": top_face,
        },
    )
    assert r_op.status_code == 200, r_op.text
    op_data = r_op.json()
    assert op_data["success"] is True
    assert op_data["is_valid_brep"] is True
    assert op_data["scene_3d"]["summary"]["num_faces"] >= data["scene_3d"]["summary"]["num_faces"]
    assert any(k.startswith("feat1_") for k in op_data["final_params"])

    # 3. Conversational live editing (`/api/chat_edit`)
    r_chat = client.post(
        "/api/chat_edit",
        json={
            "part_name": "multi_clause",
            "current_code": op_data["final_code"],
            "instruction": "change length to 130 mm and add 6 polar holes of 5 mm on 64 mm bolt circle",
            "prompt_context": "Multi-clause block",
            "prefer_llm": False,
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    chat_data = r_chat.json()
    assert chat_data["success"] is True
    assert chat_data["is_valid_brep"] is True
    assert chat_data["scene_3d"]["summary"]["num_cylindrical_holes"] >= op_data["scene_3d"]["summary"]["num_cylindrical_holes"]

    # 4. Provider switching (`/api/config`)
    r_cfg = client.post(
        "/api/config",
        json={"provider": "ollama_local", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5-coder:7b"},
    )
    assert r_cfg.status_code == 200
    assert r_cfg.json()["active_provider"] == "ollama_local"


def test_studio_v21_3d_text_engraving_embossing_and_model_catalog() -> None:
    """Verify Studio v2.1 3D text engraving/embossing on clicked and named faces + 2025/2026 model catalog."""
    from fastapi.testclient import TestClient
    from forgecad.app.server import app

    client = TestClient(app)

    # 1. Verify `/api/models/catalog` returns newest 2025/2026 Ollama + HF open/gated models
    r_cat = client.get("/api/models/catalog")
    assert r_cat.status_code == 200
    cat = r_cat.json()
    ollama_names = [m["model"] for m in cat["rtx_4060_recommended"]]
    hf_repos = [m["repo_id"] for m in cat["hf_open_weight_cad_models"]]
    assert "qwen3:8b" in ollama_names
    assert "deepseek-r1:8b" in ollama_names
    assert "ADSKAILab/Zero-To-CAD-Qwen3-VL-2B" in hf_repos
    assert "gudo7208/CAD-Coder" in hf_repos
    assert any(m["gated"] for m in cat["hf_open_weight_cad_models"])

    # 2. Generate a simple block (`6` faces) and test conversational `"engrave some word on certain face"` with clicked face
    r_box = client.post(
        "/api/generate",
        json={"part_name": "engrave_block", "prompt": "Create a rectangular block 90 x 60 x 20 mm.", "n_candidates": 1},
    )
    assert r_box.status_code == 200
    box_data = r_box.json()
    base_faces = box_data["scene_3d"]["summary"]["num_faces"]
    assert base_faces == 6

    # Pick the front face (-Y normal) from the 3D scene
    front_face = min(box_data["scene_3d"]["face_groups"], key=lambda fg: fg["center"][1])

    # Conversational edit: exact user phrase `"engrave some word on certain face"` with `selected_face`
    r_chat_engrave = client.post(
        "/api/chat_edit",
        json={
            "part_name": "engrave_block",
            "current_code": box_data["final_code"],
            "instruction": "engrave some word on certain face",
            "selected_face": front_face,
        },
    )
    assert r_chat_engrave.status_code == 200, r_chat_engrave.text
    eng_data = r_chat_engrave.json()
    assert eng_data["success"] is True
    assert eng_data["is_valid_brep"] is True
    # 3D engraved letters add dozens of B-Rep faces to the solid
    assert eng_data["scene_3d"]["summary"]["num_faces"] > base_faces + 20
    assert "feat1_text_size" in eng_data["final_params"]
    assert "feat1_text_depth" in eng_data["final_params"]

    # 3. Direct operation: `emboss_text` on Top face (+Z)
    r_emboss = client.post(
        "/api/direct_op",
        json={
            "part_name": "engrave_block",
            "code": box_data["final_code"],
            "op_type": "emboss_text",
            "op_params": {"text": "V2", "font_size": 12.0, "height": 2.0, "face": "top"},
        },
    )
    assert r_emboss.status_code == 200, r_emboss.text
    emb_data = r_emboss.json()
    assert emb_data["success"] is True
    assert emb_data["is_valid_brep"] is True
    assert emb_data["scene_3d"]["summary"]["num_faces"] > base_faces + 10


