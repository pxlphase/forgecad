"""Comprehensive Unit & Integration Test Suite for ForgeCAD v3.0 Pipeline (`tests/test_v3_pipeline.py`).

Verifies all 6 stages of the Segmented 3D-to-CAD pipeline, the StageVRAMOrchestrator,
the official Sphere Forge hackathon scoring engine, and the FastAPI REST endpoints:
1. Stage 1 (MultiViewGenerator): 4-view and 8-view synthesis, grid splitting, camera extrinsics.
2. Stage 2 (Pixal3DReconstructor): Fast ray back-projection SDF carver + marching cubes.
3. Stage 3 (ManifoldRemesher): Watertight manifold repair, Taubin smoothing, canonical pose.
4. Stage 4 (SegviGenPartSegmenter): Semantic part segmentation + concave crease graph cuts.
5. Stage 5 (PartBRepFitter): Analytical RANSAC + Powell parameter fitting, sub-part variations & modifications.
6. Stage 6 (SegmentedAssemblyMerger): Boolean merge into single valid solid, STEP & GLB export.
7. StageVRAMOrchestrator: Staged lifecycle transitions, GPU/CPU profiling.
8. SphereForgeScorer: Official 4-term hackathon formula (0.30 vol + 0.30 surf + 0.20 dim + 0.20 holes).
9. End-to-End Pipeline & FastAPI endpoints (/api/pipeline/v3/run, /api/pipeline/v3/score_sphere_forge).
"""

from __future__ import annotations

from pathlib import Path
import cadquery as cq
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from forgecad.agent.part_brep_fitter import PartBRepFitter
from forgecad.agent.pipeline_v3 import ForgeCADPipelineV3
from forgecad.agent.segmented_assembly_merger import SegmentedAssemblyMerger
from forgecad.agent.vram_orchestrator import StageVRAMOrchestrator
from forgecad.app.server import app
from forgecad.eval.sphere_forge_scorer import SphereForgeScorer
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.vision.multiview_generator import MultiViewBundle, MultiViewGenerator
from forgecad.vision.pixal3d_reconstructor import Pixal3DReconstructor
from forgecad.vision.remesher import ManifoldRemesher
from forgecad.vision.segvigen_segmenter import SegviGenPartSegmenter


def test_stage1_multiview_generator(tmp_path: Path) -> None:
    """Stage 1: Verify multi-view generator synthesizes 8 canonical views, masks, and extrinsics."""
    gen = MultiViewGenerator(use_gpu=False)
    prompt = "Create a mounting plate 80 x 60 x 12 mm with a 30 mm center boss and 4 corner holes of 6 mm"
    bundle = gen.generate_from_prompt(prompt, resolution=256, num_views=8, output_dir=tmp_path / "mv")

    assert isinstance(bundle, MultiViewBundle)
    assert len(bundle.views_rgb) == 8
    assert "front" in bundle.views_rgb
    assert "right" in bundle.views_rgb
    assert "back" in bundle.views_rgb
    assert "left" in bundle.views_rgb
    assert "top" in bundle.views_rgb
    assert "bottom" in bundle.views_rgb
    assert "iso1" in bundle.views_rgb
    assert "iso2" in bundle.views_rgb

    # Check resolutions
    for name, img in bundle.views_rgb.items():
        assert img.shape == (256, 256, 3)
        assert img.dtype == np.uint8

    # Check masks
    for name, mask in bundle.views_mask.items():
        assert mask.shape == (256, 256)
        assert np.any(mask > 0), f"Mask for {name} was completely empty"

    # Check extrinsics
    for name, pose in bundle.camera_poses.items():
        assert pose.shape == (4, 4)

    # Check saved grid preview sheet
    assert bundle.grid_image_path is not None
    assert bundle.grid_image_path.exists()


def test_stage2_pixal3d_sdf_carver(tmp_path: Path) -> None:
    """Stage 2: Verify fast ray back-projection SDF carver extracts a closed 3D mesh from multi-view bundle."""
    gen = MultiViewGenerator(use_gpu=False)
    bundle = gen.generate_from_prompt("Cylindrical spacer 40 mm diameter, 25 mm height", resolution=256, num_views=4)

    recon = Pixal3DReconstructor(use_gpu=False)
    mesh = recon.reconstruct_via_sdf_carver(bundle, grid_resolution=64, output_dir=tmp_path / "recon")

    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.vertices) > 50
    assert len(mesh.faces) > 50
    # The bounding box should be reasonably non-zero
    ext = mesh.extents
    assert ext[0] > 5.0 and ext[1] > 5.0 and ext[2] > 5.0


def test_stage3_manifold_remesher(tmp_path: Path) -> None:
    """Stage 3: Verify watertight manifold repair, Taubin smoothing, and canonical pose normalization."""
    # Create raw mesh with floating fragment
    main_box = trimesh.creation.box(extents=(60.0, 40.0, 20.0))
    noise_tri = trimesh.Trimesh(
        vertices=[[100, 100, 100], [101, 100, 100], [100, 101, 100]],
        faces=[[0, 1, 2]],
    )
    noisy_mesh = trimesh.util.concatenate([main_box, noise_tri])

    remesher = ManifoldRemesher(target_faces=4000)
    clean = remesher.clean_and_remesh(noisy_mesh, part_name="test_part", output_dir=tmp_path / "remesh")

    assert isinstance(clean, trimesh.Trimesh)
    assert clean.is_watertight
    # Centered at (0, 0, 0)
    assert np.all(np.abs(clean.centroid) < 1.0)
    # Floating triangle was filtered out
    assert clean.bounds[1][0] < 80.0


def test_stage4_segvigen_part_segmenter(tmp_path: Path) -> None:
    """Stage 4: Verify semantic part segmentation decomposes a compound CAD solid into structured sub-parts."""
    # Build compound solid: base plate + raised cylinder boss
    code = """
base = fc.box(90.0, 60.0, 15.0, center=(0, 0, -10.0))
boss = fc.cylinder(radius=20.0, height=25.0, center=(0, 0, 10.0))
result = base.union(boss)
"""
    exec_res = execute_cad_script(code)
    assert exec_res.success and exec_res.shape is not None
    mesh = shape_to_trimesh(exec_res.shape, tolerance=0.04)

    segmenter = SegviGenPartSegmenter(use_gpu=False)
    seg_res = segmenter.segment_via_geometric_decomposer(mesh, max_parts=4, output_dir=tmp_path / "seg")

    assert len(seg_res.parts) >= 2
    # Verify parts have names, semantic types, bounding boxes, and distinct RGB colors
    types = [p.semantic_type for p in seg_res.parts]
    assert any("box" in t or "prismatic" in t for t in types)
    assert any("boss" in t or "cylinder" in t or "flange" in t for t in types)

    for p in seg_res.parts:
        assert len(p.color_rgb) == 3
        assert len(p.point_cloud) == 256
        assert p.mesh.is_watertight or len(p.mesh.faces) >= 12


def test_stage5_part_brep_fitter_and_variations() -> None:
    """Stage 5: Verify per-part analytical B-Rep fitting, 3 variations generation, and modification."""
    # Create cylindrical sub-part
    cyl_mesh = trimesh.creation.cylinder(radius=15.0, height=30.0)
    cyl_mesh.apply_translation((0, 0, 15.0))
    pts, _ = trimesh.sample.sample_surface(cyl_mesh, count=256)

    from forgecad.vision.segvigen_segmenter import SegmentedSubPart

    sub = SegmentedSubPart(
        part_id="part_1_cylinder_boss",
        name="Upper Hub Boss",
        semantic_type="cylinder_boss",
        color_rgb=(0.98, 0.62, 0.16),
        mesh=cyl_mesh,
        point_cloud=np.asarray(pts, dtype=np.float64),
        bbox_min=(-15, -15, 0),
        bbox_max=(15, 15, 30),
        center=(0, 0, 15),
        dimensions={"diameter": 30.0, "height": 30.0},
    )

    fitter = PartBRepFitter(use_gpu=False)
    fitted = fitter.fit_part(sub, optimize_dimensions=True, max_opt_evals=15)

    assert fitted.is_brep
    assert fitted.shape is not None
    assert fitted.iou_score > 0.80
    assert "part_1_cylinder_boss_diameter" in fitted.params

    # Verify 3 design variations
    variants = fitter.generate_variations(sub, fitted, n_variants=3)
    assert len(variants) == 3
    assert variants[0].title == "Filleted Edges"
    assert "Hexagonal" in variants[1].title or "Chamfered" in variants[1].title

    # Verify interactive modification (scale and engrave)
    mod = fitter.modify_sub_part(fitted, scale=(1.2, 1.2, 1.2), engrave_text="TEST")
    assert mod.shape is not None
    assert mod.code_snippet is not None


def test_stage6_assembly_merger_and_exports(tmp_path: Path) -> None:
    """Stage 6: Verify boolean assembly merges sub-parts into single solid and exports STEP, PY, STL, GLB."""
    fitter = PartBRepFitter(use_gpu=False)

    box_mesh = trimesh.creation.box(extents=(80.0, 50.0, 12.0))
    box_mesh.apply_translation((0, 0, -6.0))
    from forgecad.vision.segvigen_segmenter import SegmentedSubPart

    part_base = SegmentedSubPart(
        part_id="part_0_base",
        name="Base Plate",
        semantic_type="prismatic_box",
        color_rgb=(0.22, 0.74, 0.97),
        mesh=box_mesh,
        point_cloud=np.zeros((256, 3)),
        bbox_min=(-40, -25, -12),
        bbox_max=(40, 25, 0),
        center=(0, 0, -6),
        dimensions={"length": 80.0, "width": 50.0, "height": 12.0},
    )
    fitted_base = fitter.fit_part(part_base, optimize_dimensions=False)

    cyl_mesh = trimesh.creation.cylinder(radius=16.0, height=20.0)
    cyl_mesh.apply_translation((0, 0, 10.0))
    part_boss = SegmentedSubPart(
        part_id="part_1_boss",
        name="Center Hub",
        semantic_type="cylinder_boss",
        color_rgb=(0.98, 0.62, 0.16),
        mesh=cyl_mesh,
        point_cloud=np.zeros((256, 3)),
        bbox_min=(-16, -16, 0),
        bbox_max=(16, 16, 20),
        center=(0, 0, 10),
        dimensions={"diameter": 32.0, "height": 20.0},
    )
    fitted_boss = fitter.fit_part(part_boss, optimize_dimensions=False)

    merger = SegmentedAssemblyMerger()
    res = merger.merge_and_export(
        fitted_parts=[fitted_base, fitted_boss],
        part_name="test_assembly",
        output_dir=tmp_path / "assembly",
    )

    assert res.success
    assert res.is_valid_brep
    assert res.num_solids == 1
    assert res.step_path.exists()
    assert res.py_path.exists()
    assert res.stl_path.exists()
    assert res.glb_path is not None and res.glb_path.exists()
    assert res.scene_3d is not None
    assert "segmented_parts" in res.scene_3d


def test_sphere_forge_official_scorer() -> None:
    """Verify Sphere Forge hackathon official 4-term scoring engine against reference standards."""
    scorer = SphereForgeScorer(n_points=2048)

    # 1. Exact Part Match: Must score ~1.00
    gt_code = """
flange = fc.cylinder(radius=40.0, height=10.0, center=(0, 0, -10.0), centered=False)
hub = fc.cylinder(radius=20.0, height=30.0, center=(0, 0, -10.0), centered=False)
part = flange.union(hub)
result = fc.cut_through_hole(part, diameter=16.0, center=(0, 0, 0))
"""
    exec_gt = execute_cad_script(gt_code)
    assert exec_gt.success and exec_gt.shape is not None

    score_exact = scorer.score(pred=exec_gt.shape, gt=exec_gt.shape, gt_holes_count=1)
    assert score_exact.total_score > 0.98
    assert score_exact.dimensions_score == 1.0
    assert score_exact.holes_score == 1.0

    # 2. Part with 2% Dimension Error: Should score ~0.90 per hackathon spec
    code_2pct_large = """
flange = fc.cylinder(radius=40.8, height=10.2, center=(0, 0, -10.0), centered=False)
hub = fc.cylinder(radius=20.4, height=30.6, center=(0, 0, -10.0), centered=False)
part = flange.union(hub)
result = fc.cut_through_hole(part, diameter=16.0, center=(0, 0, 0))
"""
    exec_2pct = execute_cad_script(code_2pct_large)
    score_2pct = scorer.score(pred=exec_2pct.shape, gt=exec_gt.shape, gt_holes_count=1)
    assert 0.88 <= score_2pct.total_score <= 0.96

    # 3. Missing Holes Error: Should lose 20% hole points
    code_no_holes = """
flange = fc.cylinder(radius=40.0, height=10.0, center=(0, 0, -10.0), centered=False)
hub = fc.cylinder(radius=20.0, height=30.0, center=(0, 0, -10.0), centered=False)
result = flange.union(hub)
"""
    exec_no_holes = execute_cad_script(code_no_holes)
    score_no_holes = scorer.score(pred=exec_no_holes.shape, gt=exec_gt.shape, gt_holes_count=1)
    assert score_no_holes.holes_score == 0.0
    assert score_no_holes.total_score < 0.82

    # 4. Broken or Non-Solid Part: Must score 0.00
    score_disqualified = scorer.score(pred=trimesh.Trimesh(), gt=exec_gt.shape)
    assert score_disqualified.total_score == 0.0


def test_vram_orchestrator_lifecycle() -> None:
    """Verify StageVRAMOrchestrator tracks hardware tier and stage entry/exit transitions."""
    orch = StageVRAMOrchestrator.get_instance()
    status = orch.get_status()

    assert "hardware" in status
    assert status["hardware"]["hardware_tier"] in ("ultra_brev_40_100gb", "server_16_24gb", "local_8gb", "cpu_only")

    # Enter and exit stages
    orch.enter_stage("test_stage_1", required_vram_gb=4.0)
    assert orch.current_stage == "test_stage_1"
    orch.exit_stage("test_stage_1")
    assert orch.current_stage is None


def test_pipeline_v3_fastapi_endpoints() -> None:
    """Verify v3.0 REST API endpoints: /api/pipeline/v3/run, /api/pipeline/v3/score_sphere_forge, /api/vram/status."""
    client = TestClient(app)

    # 1. Health check reports v3.0
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["version"] == "3.0.0"
    assert h.json()["v3_pipeline_enabled"] is True

    # 2. VRAM status endpoint
    v = client.get("/api/vram/status")
    assert v.status_code == 200
    assert "hardware" in v.json()

    # 3. Official Sphere Forge scoring endpoint
    s = client.post(
        "/api/pipeline/v3/score_sphere_forge",
        json={
            "pred_code": "result = fc.box(100.0, 60.0, 20.0, center=(0, 0, 0))",
            "gt_code": "result = fc.box(100.0, 60.0, 20.0, center=(0, 0, 0))",
            "gt_holes_count": 0,
        },
    )
    assert s.status_code == 200, s.text
    s_data = s.json()
    assert s_data["total_score"] > 0.95
    assert s_data["is_solid"] is True

    # 4. End-to-end 6-stage pipeline endpoint
    r_pipe = client.post(
        "/api/pipeline/v3/run",
        json={
            "part_name": "api_test_part",
            "prompt": "Create a flanged bearing block 80 x 60 x 14 mm with a raised hub of 32 mm diameter and 18 mm height",
            "max_parts": 4,
            "optimize_dimensions": False,
            "num_views": 4,
        },
    )
    assert r_pipe.status_code == 200, r_pipe.text
    p_data = r_pipe.json()
    assert p_data["success"] is True
    assert p_data["is_valid_brep"] is True
    assert p_data["num_solids"] == 1
    assert p_data["num_parts"] >= 2
    assert len(p_data["stage_latencies_ms"]) == 6
    assert p_data["grid_image_base64"] is not None
    assert p_data["scene_3d"] is not None
    assert len(p_data["scene_3d"]["segmented_parts"]) >= 2

    # 5. Part variation endpoint
    r_var = client.post(
        "/api/pipeline/v3/part_variation",
        json={
            "part_name": "api_test_part",
            "part_id": "part_1_cylinder_boss",
            "code": p_data["final_code"],
            "op_type": "variations",
        },
    )
    assert r_var.status_code == 200, r_var.text
    v_data = r_var.json()
    assert v_data["success"] is True
    assert len(v_data["variations"]) == 3
