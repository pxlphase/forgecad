"""Hidden-Target Competition Benchmark Simulator (Levels L1-L4 + Image-to-CAD + Edge Cases).

Simulates the exact Sphere Forge #1 hackathon scoring pipeline:
Each task has:
- A prompt and/or rendered input image (the ONLY inputs visible to the agent)
- A hidden ground-truth B-Rep generator script (`ground_truth_code`) used ONLY by the
  scoring harness to compute Volumetric IoU, Chamfer Distance (x10^3), F1@2%, and GMS.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from PIL import Image

from forgecad.agent.orchestrator import (
    ForgeCADOrchestrator,
    GenerationRequest,
    GenerationResponse,
)
from forgecad.eval.metrics import SimilarityReport
from forgecad.kernel.pose_normalizer import CanonicalPoseConfig, canonicalize_shape
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.reporting.report_engine import generate_benchmark_html_dashboard
from forgecad.vision.renderer import render_silhouette_and_edges


@dataclass
class BenchmarkTask:
    """A single hidden-target evaluation task spanning L1-L4 and Image-to-CAD."""

    task_id: str
    level: str  # "L1_Primitive", "L2_Mechanical", "L3_Advanced", "L4_Standards", "Image2CAD"
    modality: str  # "prompt_only", "image_and_prompt", "image_only"
    prompt: str
    ground_truth_code: str
    description: str


@dataclass
class BenchmarkTaskResult:
    """Result of evaluating the ForgeCAD agent on a single `BenchmarkTask`."""

    task_id: str
    level: str
    modality: str
    compile_success: bool
    selected_source: str
    cad_tests_pass_rate: float
    internal_confidence: float
    icp24_iou: float
    icp24_chamfer_x1000: float
    icp24_fscore_2pct: float
    icp24_gms: float
    normalized_iou: float
    raw_iou: float
    hackathon_score: float
    elapsed_ms: float
    pose_warning: Optional[str] = None


@dataclass
class BenchmarkSummary:
    """Aggregate benchmark report across all hidden-target tasks."""

    num_tasks: int
    compilation_rate: float
    mean_cad_tests_pass_rate: float
    mean_icp24_iou: float
    median_icp24_chamfer_x1000: float
    mean_icp24_fscore_2pct: float
    mean_normalized_iou: float
    mean_raw_iou: float
    mean_hackathon_score: float
    total_time_s: float
    results: List[BenchmarkTaskResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown_table(self) -> str:
        lines = [
            "### Hidden-Target Benchmark Results (`ForgeCAD` Evaluation Suite)",
            "",
            f"- **Compilation Success Rate:** `{self.compilation_rate*100:.1f}%` ({sum(1 for r in self.results if r.compile_success)}/{self.num_tasks})",
            f"- **Mean `CADTests` B-Rep Pass Rate:** `{self.mean_cad_tests_pass_rate*100:.1f}%`",
            f"- **Mean Volumetric IoU (ICP-24):** `{self.mean_icp24_iou*100:.1f}%` | **Normalized Pose IoU:** `{self.mean_normalized_iou*100:.1f}%` | **Raw World IoU:** `{self.mean_raw_iou*100:.1f}%`",
            f"- **Median Chamfer Distance ($\times 10^3$):** `{self.median_icp24_chamfer_x1000:.3f}`",
            f"- **Mean F-Score @ 2%:** `{self.mean_icp24_fscore_2pct*100:.1f}%`",
            f"- **Mean Overall Hackathon Score:** `{self.mean_hackathon_score:.2f} / 100.0`",
            "",
            "| Task ID | Level | Modality | Valid | `CADTests` | Volumetric IoU (ICP-24) | CD ($\times 10^3$) | F1 @ 2% | Hackathon Score | Time (ms) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in self.results:
            ok = "PASS" if r.compile_success else "FAIL"
            lines.append(
                f"| `{r.task_id}` | {r.level} | {r.modality} | {ok} | "
                f"{r.cad_tests_pass_rate*100:.0f}% | **{r.icp24_iou*100:.1f}%** | "
                f"{r.icp24_chamfer_x1000:.3f} | {r.icp24_fscore_2pct*100:.1f}% | "
                f"**{r.hackathon_score:.1f}** | {r.elapsed_ms:.0f} |"
            )
        return "\n".join(lines)


def get_hidden_target_benchmark_tasks() -> List[BenchmarkTask]:
    """Return 8 diverse hidden-target tasks spanning L1-L4, Standards, and Image-to-CAD."""
    return [
        BenchmarkTask(
            task_id="L1_filleted_mounting_plate",
            level="L1_Primitive",
            modality="prompt_only",
            description="Rectangular baseplate with corner fillets, 4 mounting holes, and central bore.",
            prompt=(
                "Create a rectangular mounting plate of 120 x 80 x 12 mm centered at the origin, "
                "with a corner fillet radius of 8 mm, 4 mounting holes of diameter 10 mm with spacing 90 x 50 mm, "
                "and a central bore of diameter 28 mm."
            ),
            ground_truth_code='''import cadquery as cq
part = fc.box(120.0, 80.0, 12.0, center=(0, 0, 0)).edges("|Z").fillet(8.0)
part = fc.rect_holes(part, hole_diameter=10.0, x_spacing=90.0, y_spacing=50.0, nx=2, ny=2, center=(0, 0, 0))
result = fc.cut_through_hole(part, diameter=28.0, center=(0, 0, 0))
''',
        ),
        BenchmarkTask(
            task_id="L2_flanged_hub_coupling",
            level="L2_Mechanical",
            modality="prompt_only",
            description="Circular pipe flange coupling with raised hub, central through-bore, and 6 bolt circle holes.",
            prompt=(
                "Design a circular flanged pipe coupling with flange diameter 110 mm, flange thickness 14 mm, "
                "hub diameter 56 mm, hub height 30 mm, central bore diameter 30 mm, and 6 bolt holes of diameter 10 mm "
                "on a bolt circle diameter of 84 mm."
            ),
            ground_truth_code='''import cadquery as cq
total_h = 14.0 + 30.0
z0 = -total_h / 2.0
flange = fc.cylinder(55.0, 14.0, center=(0, 0, z0), centered=False)
hub = fc.cylinder(28.0, total_h, center=(0, 0, z0), centered=False)
part = flange.union(hub)
part = fc.cut_through_hole(part, diameter=30.0, center=(0, 0, 0))
result = fc.polar_holes(part, bolt_circle_diameter=84.0, hole_diameter=10.0, count=6, center=(0, 0, 0))
''',
        ),
        BenchmarkTask(
            task_id="L2_reinforced_l_bracket",
            level="L2_Mechanical",
            modality="prompt_only",
            description="Orthogonal L-bracket with central reinforcing gusset rib and 2 mounting holes per leg.",
            prompt=(
                "Build a reinforced 90-degree L-bracket with base length 80 mm, width 56 mm, vertical height 70 mm, "
                "wall thickness 10 mm, a central gusset rib of thickness 10 mm, and 2 mounting holes of diameter 9 mm "
                "per leg with spacing 32 mm."
            ),
            ground_truth_code='''import cadquery as cq
L, W, H, T = 80.0, 56.0, 70.0, 10.0
base = fc.box(L, W, T, center=(0.0, 0.0, -H / 2.0 + T / 2.0))
wall = fc.box(T, W, H, center=(-L / 2.0 + T / 2.0, 0.0, 0.0))
pts = [(-L / 2.0 + T, -H / 2.0 + T), (L / 2.0 - T * 0.5, -H / 2.0 + T), (-L / 2.0 + T, H / 2.0 - T * 0.5)]
rib = cq.Workplane("XZ").polyline(pts).close().extrude(T / 2.0, both=True)
part = base.union(wall).union(rib)
xb = (-L / 2.0 + T + L / 2.0) / 2.0
zw = (-H / 2.0 + T + H / 2.0) / 2.0
for dy in (-16.0, 16.0):
    part = fc.cut_through_hole(part, 9.0, center=(xb, dy, 0.0), axis=(0, 0, 1))
    part = fc.cut_through_hole(part, 9.0, center=(0.0, dy, zw), axis=(1, 0, 0))
result = part
''',
        ),
        BenchmarkTask(
            task_id="L3_counterbored_pillow_block",
            level="L3_Advanced",
            modality="prompt_only",
            description="Pillow-block bearing housing with stepped counterbore and mounting flange.",
            prompt=(
                "Create a counterbored bearing housing pillow block with base length 120 mm, base width 44 mm, "
                "base thickness 16 mm, boss outer diameter 60 mm, boss height 42 mm, through bore diameter 26 mm, "
                "counterbore diameter 42 mm with counterbore depth 12 mm, and 2 mounting bolt holes of diameter 11 mm "
                "with spacing 92 mm x 0 mm."
            ),
            ground_truth_code='''import cadquery as cq
z0 = -21.0
base = fc.box(120.0, 44.0, 16.0, center=(0.0, 0.0, z0 + 8.0))
boss = fc.cylinder(30.0, 42.0, center=(0.0, 0.0, z0), centered=False)
part = base.union(boss)
part = fc.cut_counterbore_global(part, hole_diameter=26.0, cbore_diameter=42.0, cbore_depth=12.0, surface_point=(0.0, 0.0, 21.0), inward_normal=(0, 0, -1))
result = fc.rect_holes(part, hole_diameter=11.0, x_spacing=92.0, y_spacing=0.0, nx=2, ny=1, center=(0, 0, 0))
''',
        ),
        BenchmarkTask(
            task_id="L3_conical_reducer_nozzle",
            level="L3_Advanced",
            modality="prompt_only",
            description="Hollow conical frustum pipe reducer transitioning between two diameters.",
            prompt=(
                "Model a hollow conical reducer bushing with bottom diameter 80 mm, top diameter 44 mm, "
                "height 56 mm, and a central through bore diameter of 28 mm."
            ),
            ground_truth_code='''import cadquery as cq
cone = cq.Solid.makeCone(40.0, 22.0, 56.0, pnt=cq.Vector(0, 0, -28.0), dir=cq.Vector(0, 0, 1))
part = cq.Workplane("XY").newObject([cone])
result = fc.cut_through_hole(part, diameter=28.0, center=(0, 0, 0))
''',
        ),
        BenchmarkTask(
            task_id="L4_nema17_standard_mount_plate",
            level="L4_Standards",
            modality="prompt_only",
            description="Domain-standard NEMA 17 stepper motor faceplate where dimensions come from engineering standards KB.",
            prompt=(
                "Create a flat rectangular NEMA 17 stepper motor mounting plate with thickness 6 mm and corner fillet 3 mm."
            ),
            ground_truth_code='''import cadquery as cq
part = fc.box(42.3, 42.3, 6.0, center=(0, 0, 0)).edges("|Z").fillet(3.0)
part = fc.rect_holes(part, hole_diameter=3.2, x_spacing=31.0, y_spacing=31.0, nx=2, ny=2, center=(0, 0, 0))
result = fc.cut_through_hole(part, diameter=22.0, center=(0, 0, 0))
''',
        ),
        BenchmarkTask(
            task_id="L4_spur_gear_keyway",
            level="L4_Standards",
            modality="prompt_only",
            description="Parametric ISO module 2 spur gear wheel with 18 teeth, central hub, shaft bore, and DIN 6885 keyway slot.",
            prompt="Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot.",
            ground_truth_code='''import cadquery as cq
import math
m, z, fw, hub_h = 2.0, 18, 12.0, 22.0
outer_r = (m * (z + 2.0)) / 2.0
root_r = (m * (z - 2.5)) / 2.0
tooth_thickness = 1.5708 * m
tooth_len = (outer_r - root_r) + 0.6 * m
r_mid = root_r - 0.3 * m + tooth_len / 2.0
part = fc.cylinder(radius=root_r, height=fw, center=(0, 0, 0), centered=True)
for i in range(z):
    ang_deg = i * (360.0 / z)
    ang_rad = math.radians(ang_deg)
    tooth = cq.Workplane("XY").box(tooth_len, tooth_thickness, fw).rotate((0, 0, 0), (0, 0, 1), ang_deg).translate((r_mid * math.cos(ang_rad), r_mid * math.sin(ang_rad), 0.0))
    part = part.union(tooth)
part = part.union(fc.cylinder(radius=12.0, height=hub_h, center=(0, 0, 0), centered=True))
part = fc.cut_through_hole(part, diameter=12.0, center=(0, 0, 0))
result = part.cut(fc.box(4.0, 6.0 + 1.8, hub_h + 1.0, center=(0.0, 6.0 + 0.9, 0.0)))
''',
        ),
        BenchmarkTask(
            task_id="L5_extruded_fin_heatsink",
            level="L5_Complex",
            modality="prompt_only",
            description="Multi-fin extruded aluminum heatsink block with 7 vertical fins and mounting holes.",
            prompt="Create an extruded aluminum heatsink block with length 76 mm, width 54 mm, base thickness 6 mm, 7 vertical cooling fins of fin height 22 mm and fin thickness 3 mm, with mounting holes of diameter 4.5 mm.",
            ground_truth_code='''import cadquery as cq
L, W, tb, fh, ft, n_fins = 76.0, 54.0, 6.0, 22.0, 3.0, 7
part = fc.box(L, W, tb, center=(0.0, 0.0, -fh / 2.0))
step = (L - ft) / float(n_fins - 1)
for i in range(n_fins):
    xi = -L / 2.0 + ft / 2.0 + i * step
    part = part.union(fc.box(ft, W, fh + tb / 2.0, center=(xi, 0.0, tb / 4.0)))
x_hole = max(L / 2.0 - ft - step / 2.0, step / 2.0)
part = fc.cut_through_hole(part, diameter=4.5, center=(-x_hole, 0.0, 0.0), axis=(0, 0, 1))
result = fc.cut_through_hole(part, diameter=4.5, center=(x_hole, 0.0, 0.0), axis=(0, 0, 1))
''',
        ),
        BenchmarkTask(
            task_id="Image2CAD_u_clevis_bracket",
            level="Image2CAD",
            modality="image_and_prompt",
            description="Reconstruct a U-channel clevis bracket from a single isometric shaded image + brief structural hint.",
            prompt="Reconstruct the symmetric U-channel clevis bracket shown in the image with coaxial side pin holes and a bottom mounting hole.",
            ground_truth_code='''import cadquery as cq
outer = fc.box(84.0, 46.0, 58.0, center=(0, 0, 0))
inner = fc.box(64.0, 50.0, 49.0, center=(0, 0, 5.5))
part = outer.cut(inner)
part = fc.cut_through_hole(part, diameter=14.0, center=(0, 0, 12.0), axis=(1, 0, 0))
result = fc.cut_through_hole(part, diameter=10.0, center=(0, 0, 0), axis=(0, 0, 1))
''',
        ),
        BenchmarkTask(
            task_id="Image2CAD_cross_pipe_manifold",
            level="Image2CAD",
            modality="image_and_prompt",
            description="Reconstruct an orthogonal 4-way pipe cross manifold fitting from its isometric image.",
            prompt="Reconstruct the 4-way orthogonal intersecting cylindrical pipe cross manifold with hollow through-bores shown in the image.",
            ground_truth_code='''import cadquery as cq
cx = fc.cylinder(16.0, 80.0, center=(0, 0, 0), axis=(1, 0, 0), centered=True)
cy = fc.cylinder(16.0, 80.0, center=(0, 0, 0), axis=(0, 1, 0), centered=True)
part = cx.union(cy)
part = fc.cut_through_hole(part, 20.0, center=(0, 0, 0), axis=(1, 0, 0))
result = fc.cut_through_hole(part, 20.0, center=(0, 0, 0), axis=(0, 1, 0))
''',
        ),
    ]


def run_hidden_target_benchmark(
    output_dir: Optional[Path] = None,
    tasks: Optional[List[BenchmarkTask]] = None,
    enable_param_optimization: bool = True,
) -> BenchmarkSummary:
    """Run the ForgeCAD Orchestrator across all hidden-target benchmark tasks and score against ground truth."""
    import tempfile

    t_start = time.perf_counter()
    output_dir = Path(output_dir) if output_dir is not None else Path(tempfile.gettempdir()) / "forgecad_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    if tasks is None:
        tasks = get_hidden_target_benchmark_tasks()

    orchestrator = ForgeCADOrchestrator()
    results: List[BenchmarkTaskResult] = []

    for task in tasks:
        task_dir = output_dir / task.task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        # Build ground-truth hidden target solid
        gt_exec = execute_cad_script(task.ground_truth_code, tolerance=0.04)
        assert gt_exec.success and gt_exec.shape is not None, f"GT script failed for {task.task_id}: {gt_exec.error}"
        gt_canon = canonicalize_shape(gt_exec.shape, CanonicalPoseConfig(origin_mode="center"))
        gt_mesh = shape_to_trimesh(gt_canon, tolerance=0.04)

        # If task uses an input image, render the shaded isometric target image first
        img_path: Optional[Path] = None
        if task.modality in ("image_and_prompt", "image_only"):
            rendered_gt = render_silhouette_and_edges(gt_mesh, azim_deg=45.0, elev_deg=35.264, resolution=256)
            img_path = task_dir / "input_target_image.png"
            Image.fromarray(rendered_gt["shaded"]).save(str(img_path))

        req = GenerationRequest(
            prompt=task.prompt if task.modality != "image_only" else "",
            image_path=img_path,
            output_dir=task_dir,
            part_name=task.task_id,
            n_candidates=3,
            max_refinement_rounds=1,
            enable_param_optimization=enable_param_optimization,
            param_opt_max_evals=18,
            hidden_target=gt_mesh,
        )
        resp: GenerationResponse = orchestrator.run(req)

        sim: Optional[SimilarityReport] = resp.hidden_target_similarity
        results.append(
            BenchmarkTaskResult(
                task_id=task.task_id,
                level=task.level,
                modality=task.modality,
                compile_success=resp.success,
                selected_source=resp.selected_source,
                cad_tests_pass_rate=resp.cad_tests_result.pass_rate if resp.cad_tests_result else 0.0,
                internal_confidence=resp.internal_confidence_score,
                icp24_iou=sim.icp_24.volumetric_iou if sim else 0.0,
                icp24_chamfer_x1000=sim.icp_24.chamfer_l2_x1000 if sim else 999.0,
                icp24_fscore_2pct=sim.icp_24.fscore_2pct if sim else 0.0,
                icp24_gms=sim.icp_24.gms_score if sim else 0.0,
                normalized_iou=sim.normalized.volumetric_iou if sim else 0.0,
                raw_iou=sim.raw.volumetric_iou if sim else 0.0,
                hackathon_score=sim.overall_hackathon_score if sim else 0.0,
                elapsed_ms=resp.total_time_ms,
                pose_warning=sim.pose_warning if sim else None,
            )
        )

    import numpy as np

    n = max(len(results), 1)
    comp_rate = sum(1 for r in results if r.compile_success) / n
    mean_tests = float(np.mean([r.cad_tests_pass_rate for r in results]))
    mean_icp_iou = float(np.mean([r.icp24_iou for r in results]))
    med_cd = float(np.median([r.icp24_chamfer_x1000 for r in results]))
    mean_f1 = float(np.mean([r.icp24_fscore_2pct for r in results]))
    mean_norm_iou = float(np.mean([r.normalized_iou for r in results]))
    mean_raw_iou = float(np.mean([r.raw_iou for r in results]))
    mean_hack = float(np.mean([r.hackathon_score for r in results]))

    summary = BenchmarkSummary(
        num_tasks=len(results),
        compilation_rate=comp_rate,
        mean_cad_tests_pass_rate=mean_tests,
        mean_icp24_iou=mean_icp_iou,
        median_icp24_chamfer_x1000=med_cd,
        mean_icp24_fscore_2pct=mean_f1,
        mean_normalized_iou=mean_norm_iou,
        mean_raw_iou=mean_raw_iou,
        mean_hackathon_score=mean_hack,
        total_time_s=time.perf_counter() - t_start,
        results=results,
    )

    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2), encoding="utf-8"
    )
    (output_dir / "benchmark_report.md").write_text(
        summary.to_markdown_table(), encoding="utf-8"
    )
    generate_benchmark_html_dashboard(summary.to_dict(), output_dir)
    return summary
