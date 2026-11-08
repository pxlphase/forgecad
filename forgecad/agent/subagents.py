"""Multi-Agent Specialist Architecture & Structured Execution Telemetry for ForgeCAD.

Decomposes multimodal CAD synthesis and verification into 6 deterministic, observable specialist sub-agents:
1. `MetrologyAndStandardsSubAgent`: OpenCV silhouette/ellipse metrology + ISO/DIN/NEMA/AGMA standards & `CADTests` spec compiler.
2. `TopologyPlannerSubAgent`: Synthesizes an explicit `CSGFeaturePlan` (datum, primary stock, additive bosses/ribs/teeth, subtractive holes/counterbores/slots, polar/rectangular patterns, and guarded finishing fillets/chamfers).
3. `ParametricSynthesisSubAgent`: Retrieves few-shot parametric exemplars from `RAGLibrary` and orchestrates `HybridEnsembleBackend` candidate generation.
4. `BRepVerificationAndRepairSubAgent`: Executes candidates in the hardened OpenCascade sandbox, runs `inspect_shape` + `run_cad_tests` + `render_diagnostic_sheet`, and performs self-healing repair rounds.
5. `CADFitOptimizationSubAgent`: Runs derivative-free continuous parameter optimization (`optimize_parameters_to_image` / `optimize_parameters_to_mesh`) on the winning parametric script.
6. `PoseCanonicalizerAndJudgeSubAgent`: Normalizes coordinate datum/pose (`canonicalize_shape`), exports `.STEP` / `.STL` / `.PY` / 7-view diagnostic sheet, and evaluates multi-regime 3D similarity (`raw`, `normalized`, `icp_24`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
import trimesh

from forgecad.agent.backends import HybridEnsembleBackend, ModelBackend
from forgecad.agent.rag_library import ParametricTemplate, RAGLibrary, get_default_rag_library
from forgecad.agent.standards_kb import (
    compile_assertions_from_prompt,
    extract_engineering_standards,
)
from forgecad.eval.cad_tests import CADSpecAssertions, CADTestSuiteResult, run_cad_tests
from forgecad.eval.metrics import SimilarityReport, compute_geometric_similarity
from forgecad.kernel.inspector import BRepReport, inspect_shape
from forgecad.kernel.pose_normalizer import CanonicalPoseConfig, canonicalize_shape
from forgecad.kernel.safe_cq import (
    ExecutionResult,
    execute_cad_script,
    shape_to_trimesh,
)
from forgecad.vision.metrology import ImageMetrologyReport, analyze_input_image
from forgecad.vision.param_optimizer import (
    OptimizationResult,
    optimize_parameters_to_image,
    optimize_parameters_to_mesh,
)
from forgecad.vision.renderer import (
    render_diagnostic_sheet,
    render_silhouette_and_edges,
    render_visual_diff,
)


@dataclass
class SubAgentTraceEntry:
    """Execution trace entry for a single specialist sub-agent invocation."""

    agent_name: str
    role: str
    status: str  # "success" | "warning" | "repaired" | "skipped"
    duration_ms: float
    summary: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "role": self.role,
            "status": self.status,
            "duration_ms": round(float(self.duration_ms), 2),
            "summary": self.summary,
            "metrics": self.metrics,
        }


@dataclass
class CSGFeaturePlan:
    """Explicit Constructive Solid Geometry (CSG) feature decomposition plan."""

    part_family: str = "general_mechanical_solid"
    coordinate_datum: str = "Origin (0, 0, 0) at bounding-box center; principal axis +Z"
    primary_stock: str = "Centered prismatic or cylindrical base solid"
    additive_features: List[str] = field(default_factory=list)
    subtractive_features: List[str] = field(default_factory=list)
    patterns: List[str] = field(default_factory=list)
    finishing_ops: List[str] = field(default_factory=list)
    engineering_standards_applied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_prompt_block(self) -> str:
        """Render the CSG feature plan as a structured engineering prompt block for code synthesis."""
        add_str = "; ".join(self.additive_features) if self.additive_features else "None (single base body)"
        sub_str = "; ".join(self.subtractive_features) if self.subtractive_features else "None"
        pat_str = "; ".join(self.patterns) if self.patterns else "None"
        fin_str = "; ".join(self.finishing_ops) if self.finishing_ops else "None (sharp edges preserved)"
        std_str = "; ".join(self.engineering_standards_applied) if self.engineering_standards_applied else "Direct metric dimensions (mm)"
        return (
            "=== STRUCTURED CSG FEATURE DECOMPOSITION PLAN ===\n"
            f"- Part Family: {self.part_family}\n"
            f"- Coordinate Datum: {self.coordinate_datum}\n"
            f"- Primary Stock (Base Solid): {self.primary_stock}\n"
            f"- Additive Features (Unions): {add_str}\n"
            f"- Subtractive Features (Boolean Cuts w/ EPS=0.02mm overcut): {sub_str}\n"
            f"- Feature Patterns (Polar / Rectangular): {pat_str}\n"
            f"- Late-Stage Finishing Ops (Guarded Fillets / Chamfers): {fin_str}\n"
            f"- Engineering Standards Applied: {std_str}"
        )


@dataclass
class MultiAgentTelemetry:
    """Complete telemetry trace across all 6 specialist sub-agents in a ForgeCAD run."""

    traces: List[SubAgentTraceEntry] = field(default_factory=list)
    csg_plan: CSGFeaturePlan = field(default_factory=CSGFeaturePlan)
    total_subagent_calls: int = 0

    def record(self, entry: SubAgentTraceEntry) -> None:
        self.traces.append(entry)
        self.total_subagent_calls += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_subagent_calls": self.total_subagent_calls,
            "csg_plan": self.csg_plan.to_dict(),
            "traces": [t.to_dict() for t in self.traces],
        }


@dataclass
class CandidateAttempt:
    """Telemetry for a single synthesized, verified, and repaired CAD program candidate."""

    source_tag: str
    code: str
    compile_success: bool
    internal_selection_score: float
    cad_tests: Optional[CADTestSuiteResult] = None
    brep_report: Optional[BRepReport] = None
    image_silhouette_iou: Optional[float] = None
    param_optimization: Optional[OptimizationResult] = None
    execution: Optional[ExecutionResult] = None
    error: Optional[str] = None
    repair_rounds: int = 0
    diagnostic_sheet_path: Optional[Path] = None


def evaluate_against_target(
    pred: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
    target: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
    n_points: int = 8192,
) -> SimilarityReport:
    """Evaluate a predicted CAD solid/mesh against a hidden ground-truth target across `raw`, `normalized`, and `icp_24` regimes."""
    return compute_geometric_similarity(pred, target, n_points=n_points)


def score_candidate_internally(
    exec_res: ExecutionResult,
    cad_tests: CADTestSuiteResult,
    metrology: Optional[ImageMetrologyReport] = None,
) -> Tuple[float, Optional[float]]:
    """Compute internal self-verification confidence score in [0, 100] WITHOUT access to the hidden target."""
    if not exec_res.success or exec_res.mesh is None:
        return 0.0, None

    test_score = cad_tests.pass_rate * 100.0
    img_iou: Optional[float] = None

    if metrology is not None and metrology.silhouette_256 is not None:
        best_2d = 0.0
        for az, el in (
            (metrology.estimated_camera_azim_deg, metrology.estimated_camera_elev_deg),
            (45.0, 35.264),
            (-45.0, 35.264),
            (-90.0, 0.0),
            (-90.0, 89.9),
        ):
            r = render_silhouette_and_edges(exec_res.mesh, azim_deg=az, elev_deg=el, resolution=256)
            _, stats = render_visual_diff(
                metrology.silhouette_256, r["silhouette"], metrology.edges_256, r["edges"]
            )
            sc = 0.80 * stats["silhouette_iou"] + 0.20 * max(0.0, 1.0 - 4.0 * stats["edge_chamfer_norm"])
            if sc > best_2d:
                best_2d = sc
        img_iou = best_2d
        combined = 0.45 * test_score + 0.55 * (best_2d * 100.0)
    else:
        warn_penalty = min(10.0, 2.5 * len(exec_res.warnings))
        combined = max(0.0, test_score - warn_penalty)

    return float(np.clip(combined, 0.0, 100.0)), img_iou


class MetrologyAndStandardsSubAgent:
    """Sub-Agent 1: Multimodal CV Metrology & Engineering Standards Spec Compiler."""

    agent_name = "MetrologyAndStandardsSubAgent"
    role = "Multimodal CV Metrology & ISO/DIN/NEMA/AGMA Standards Compiler"

    def run(
        self,
        prompt: str,
        image_path: Optional[Union[str, Path]] = None,
        custom_assertions: Optional[CADSpecAssertions] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[Optional[ImageMetrologyReport], Dict[str, Any], CADSpecAssertions, SubAgentTraceEntry]:
        t0 = time.perf_counter()
        img_p = Path(image_path) if image_path else None
        metrology: Optional[ImageMetrologyReport] = None
        if img_p is not None and img_p.exists():
            metrology = analyze_input_image(img_p, target_res=256)

        standards = extract_engineering_standards(prompt)
        assertions = custom_assertions or compile_assertions_from_prompt(prompt)

        # If image-only or image+prompt without explicit hole count in prompt, use metrology hole hint softly
        if (
            metrology is not None
            and assertions.min_cylindrical_holes is None
            and assertions.exact_cylindrical_holes is None
            and metrology.estimated_internal_holes > 0
            and not prompt.strip()
        ):
            assertions.min_cylindrical_holes = min(metrology.estimated_internal_holes, 2)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        std_notes = standards.get("notes", [])

        parts_summary: List[str] = []
        if metrology is not None:
            parts_summary.append(
                f"CV Metrology: modality={metrology.modality}, W/H={metrology.fg_aspect_width_over_height:.2f}, "
                f"holes={metrology.estimated_internal_holes}, ellipses={len(metrology.detected_ellipses)}"
            )
        else:
            parts_summary.append("Text-only intake (no input image)")

        parts_summary.append(f"Standards matched={len(std_notes)}")
        if assertions.expected_bbox_size is not None:
            b = assertions.expected_bbox_size
            parts_summary.append(f"Target BBox=({b[0]:.1f}x{b[1]:.1f}x{b[2]:.1f} mm)")
        if assertions.exact_cylindrical_holes is not None:
            parts_summary.append(f"Exact holes={assertions.exact_cylindrical_holes}")
        elif assertions.min_cylindrical_holes is not None:
            parts_summary.append(f"Min holes>={assertions.min_cylindrical_holes}")

        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status="success",
            duration_ms=elapsed_ms,
            summary=" | ".join(parts_summary),
            metrics={
                "has_image": metrology is not None,
                "modality": metrology.modality if metrology else "prompt_only",
                "fg_aspect_wh": round(metrology.fg_aspect_width_over_height, 3) if metrology else None,
                "standards_count": len(std_notes),
                "expected_bbox_size": list(assertions.expected_bbox_size) if assertions.expected_bbox_size else None,
                "exact_cylindrical_holes": assertions.exact_cylindrical_holes,
                "min_cylindrical_holes": assertions.min_cylindrical_holes,
                "expected_hole_diameters": assertions.expected_hole_diameters,
            },
        )
        if telemetry is not None:
            telemetry.record(entry)
        return metrology, standards, assertions, entry

    def __call__(
        self,
        prompt: str,
        image_path: Optional[Union[str, Path]] = None,
        custom_assertions: Optional[CADSpecAssertions] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[Optional[ImageMetrologyReport], Dict[str, Any], CADSpecAssertions, SubAgentTraceEntry]:
        return self.run(
            prompt=prompt,
            image_path=image_path,
            custom_assertions=custom_assertions,
            telemetry=telemetry,
        )


class TopologyPlannerSubAgent:
    """Sub-Agent 2: CSG Feature Decomposition & Coordinate Datum Planner."""

    agent_name = "TopologyPlannerSubAgent"
    role = "CSG Feature Tree & Datum Architect"

    def run(
        self,
        prompt: str,
        metrology: Optional[ImageMetrologyReport] = None,
        standards: Optional[Dict[str, Any]] = None,
        assertions: Optional[CADSpecAssertions] = None,
        rag_library: Optional[RAGLibrary] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[CSGFeaturePlan, str, SubAgentTraceEntry]:
        t0 = time.perf_counter()
        rag = rag_library or get_default_rag_library()
        p_low = (prompt or "").lower()

        top_matches: List[ParametricTemplate] = rag.retrieve(prompt, top_k=2) if prompt.strip() else rag.templates[:2]
        top_match = top_matches[0] if top_matches else None

        # 1. Classify part family
        if any(w in p_low for w in ("gear", "spur", "pinion", "tooth", "teeth", "sprocket")):
            part_family = "gears_and_power_transmission"
        elif any(w in p_low for w in ("flange", "coupling", "bolt circle")):
            part_family = "flanges_and_fittings"
        elif any(w in p_low for w in ("pillow block", "bearing housing", "plummer")):
            part_family = "bearing_housings"
        elif any(w in p_low for w in ("clevis", "u-bracket", "u-channel", "fork")):
            part_family = "u_clevis_brackets"
        elif any(w in p_low for w in ("l-bracket", "angle bracket", "gusset")):
            part_family = "l_brackets_reinforced"
        elif any(w in p_low for w in ("cross", "manifold", "4-way", "tee")):
            part_family = "pipe_manifolds"
        elif any(w in p_low for w in ("cone", "conical", "reducer", "nozzle", "frustum")):
            part_family = "conical_reducers"
        elif any(w in p_low for w in ("shaft", "stepped", "spindle", "axle")):
            part_family = "rotational_shafts"
        elif any(w in p_low for w in ("enclosure", "housing box", "tray", "shelled")):
            part_family = "shelled_enclosures"
        elif any(w in p_low for w in ("slot", "link", "stadium", "turnbuckle")):
            part_family = "slotted_links"
        elif any(w in p_low for w in ("t-slot", "extrusion", "strut", "t-profile")):
            part_family = "structural_profiles"
        elif top_match is not None:
            part_family = f"{top_match.family} ({top_match.template_id})"
        else:
            part_family = "prismatic_mechanical_part"

        # 2. Coordinate datum
        datum = (
            "Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; "
            "right-handed millimeter (mm) coordinate system"
        )

        # 3. Primary stock
        if assertions and assertions.expected_bbox_size:
            bx, by, bz = assertions.expected_bbox_size
            primary_stock = f"Prismatic/cylindrical stock bounded by ({bx:.1f} x {by:.1f} x {bz:.1f} mm) centered at (0, 0, 0)"
        elif any(w in p_low for w in ("cone", "conical", "frustum", "reducer")):
            primary_stock = "Conical frustum solid (`cq.Solid.makeCone`) centered on Z axis"
        elif any(w in p_low for w in ("flange", "cylinder", "hub", "gear", "shaft", "bushing", "disc")):
            primary_stock = "Coaxial cylindrical stock (`fc.cylinder`) centered on Z axis"
        elif metrology is not None:
            primary_stock = (
                f"3D base stock matching 2D silhouette aspect W/H={metrology.fg_aspect_width_over_height:.2f} "
                f"and fill ratio={metrology.fg_fill_ratio:.2f}"
            )
        else:
            primary_stock = "Centered base plate or prismatic block (`fc.box`) at origin (0, 0, 0)"

        # 4. Additive features
        additive: List[str] = []
        if any(w in p_low for w in ("hub", "boss", "collar", "stepped")):
            additive.append("Raised coaxial cylindrical boss/hub unioned to base stock")
        if any(w in p_low for w in ("rib", "gusset", "web", "stiffener")):
            additive.append("Triangular reinforcing gusset rib / structural web (`Workplane('XZ').polyline(...).extrude`)")
        if any(w in p_low for w in ("wall", "l-bracket", "upright", "leg", "clevis")):
            additive.append("Orthogonal structural wall/legs forming bracket profile")
        if any(w in p_low for w in ("tooth", "teeth", "gear", "pinion", "serration")):
            additive.append("Radial involute/trapezoidal gear teeth unioned around pitch circle")
        if any(w in p_low for w in ("cross", "4-way", "intersecting", "manifold")):
            additive.append("Orthogonal intersecting cylindrical pipe arms along X and Y axes")
        if any(w in p_low for w in ("rim", "lip")):
            additive.append("Top perimeter reinforcing rim/collar")

        # 5. Subtractive features
        subtractive: List[str] = []
        if any(w in p_low for w in ("bore", "central hole", "through-bore", "through bore", "hollow", "pipe", "pilot")):
            subtractive.append("Central axial through-bore (`fc.cut_through_hole` with EPS=0.02mm overcut)")
        if any(w in p_low for w in ("counterbore", "counterbored", "cbore", "socket head")):
            subtractive.append("Stepped coaxial counterbore (`fc.cut_counterbore_global`)")
        if any(w in p_low for w in ("keyway", "keyslot", "keyed", "din 6885", "flat")):
            subtractive.append("Axial keyway / D-shaft flat cutout intersecting bore or shaft")
        if any(w in p_low for w in ("slot", "elongated", "stadium", "t-slot")):
            subtractive.append("Elongated stadium slot / T-slot channel cutout")
        if any(w in p_low for w in ("clevis", "u-channel", "pocket", "cavity", "shell", "hollow box")):
            subtractive.append("Interior channel/cavity boolean cut (`outer.cut(inner)`)")
        if any(w in p_low for w in ("hole", "holes", "mount", "bolt", "pin")):
            subtractive.append("Through mounting/pin holes (`fc.cut_through_hole`)")
        elif metrology is not None and metrology.estimated_internal_holes > 0:
            subtractive.append(
                f"{metrology.estimated_internal_holes} topological through-hole(s) detected in silhouette"
            )

        # 6. Patterns
        patterns: List[str] = []
        if any(w in p_low for w in ("bolt circle", "bcd", "polar", "equally spaced", "flange")):
            patterns.append("Polar bolt-circle hole array (`fc.polar_holes`)")
        if any(w in p_low for w in ("tooth", "teeth", "gear", "fins", "splines")):
            patterns.append("Circular polar array of radial teeth/features (`360 / N` angular pitch)")
        if any(w in p_low for w in ("4 mounting", "four mounting", "spacing", "corner holes", "nema", "grid")):
            patterns.append("Symmetric rectangular hole pattern (`fc.rect_holes`)")
        elif re.search(r"\b2\s+mounting\s+(?:bolt\s+)?holes\b", p_low):
            patterns.append("2-hole symmetric linear bolt pattern (`fc.rect_holes` or bilateral pair)")

        # 7. Finishing ops
        finishing: List[str] = []
        if any(w in p_low for w in ("fillet", "rounded corner", "radius")):
            finishing.append("Late-stage vertical/edge fillet via `safe_fillet` (`part.edges('|Z').fillet(r)`)")
        if any(w in p_low for w in ("chamfer", "bevel")):
            finishing.append("Late-stage edge chamfer via `safe_chamfer`")
        if not finishing:
            finishing.append("Preserve crisp analytical B-Rep edges (no unrequested fillets)")

        std_notes = list((standards or {}).get("notes", []))

        plan = CSGFeaturePlan(
            part_family=part_family,
            coordinate_datum=datum,
            primary_stock=primary_stock,
            additive_features=additive,
            subtractive_features=subtractive,
            patterns=patterns,
            finishing_ops=finishing,
            engineering_standards_applied=std_notes,
        )

        few_shot = rag.format_few_shot_context(prompt, top_k=2)
        enriched_rag_context = plan.to_prompt_block() + "\n\n" + few_shot

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status="success",
            duration_ms=elapsed_ms,
            summary=(
                f"Family={part_family} | Top RAG={top_match.template_id if top_match else 'none'} | "
                f"+{len(additive)} additive, -{len(subtractive)} subtractive, {len(patterns)} pattern(s)"
            ),
            metrics={
                "part_family": part_family,
                "top_rag_template": top_match.template_id if top_match else None,
                "num_additive": len(additive),
                "num_subtractive": len(subtractive),
                "num_patterns": len(patterns),
                "num_finishing": len(finishing),
            },
        )
        if telemetry is not None:
            telemetry.csg_plan = plan
            telemetry.record(entry)

        return plan, enriched_rag_context, entry

    def __call__(
        self,
        prompt: str,
        metrology: Optional[ImageMetrologyReport] = None,
        standards: Optional[Dict[str, Any]] = None,
        assertions: Optional[CADSpecAssertions] = None,
        rag_library: Optional[RAGLibrary] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[CSGFeaturePlan, str, SubAgentTraceEntry]:
        return self.run(
            prompt=prompt,
            metrology=metrology,
            standards=standards,
            assertions=assertions,
            rag_library=rag_library,
            telemetry=telemetry,
        )


class ParametricSynthesisSubAgent:
    """Sub-Agent 3: Multi-Candidate Parametric CadQuery Code Generator."""

    agent_name = "ParametricSynthesisSubAgent"
    role = "Multi-Candidate Parametric Code Generator (RAG + Rules + VLM/LLM)"

    def run(
        self,
        backend: ModelBackend,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        csg_plan: Optional[CSGFeaturePlan] = None,
        n_candidates: int = 3,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[List[Tuple[str, str]], SubAgentTraceEntry]:
        t0 = time.perf_counter()
        full_context = rag_context
        if csg_plan is not None and "STRUCTURED CSG FEATURE DECOMPOSITION PLAN" not in full_context:
            full_context = csg_plan.to_prompt_block() + "\n\n" + full_context

        raw_candidates = backend.generate_candidates(
            prompt=prompt,
            image_path=image_path,
            metrology=metrology,
            rag_context=full_context,
            standards_notes=standards_notes or [],
            n_candidates=n_candidates,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sources = [src for src, _ in raw_candidates]

        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status="success" if raw_candidates else "warning",
            duration_ms=elapsed_ms,
            summary=f"Synthesized {len(raw_candidates)} parametric candidate(s): {', '.join(sources)}",
            metrics={
                "num_candidates": len(raw_candidates),
                "sources": sources,
            },
        )
        if telemetry is not None:
            telemetry.record(entry)
        return raw_candidates, entry

    def __call__(
        self,
        backend: ModelBackend,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        csg_plan: Optional[CSGFeaturePlan] = None,
        n_candidates: int = 3,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[List[Tuple[str, str]], SubAgentTraceEntry]:
        return self.run(
            backend=backend,
            prompt=prompt,
            image_path=image_path,
            metrology=metrology,
            rag_context=rag_context,
            standards_notes=standards_notes,
            csg_plan=csg_plan,
            n_candidates=n_candidates,
            telemetry=telemetry,
        )


class BRepVerificationAndRepairSubAgent:
    """Sub-Agent 4: OpenCascade B-Rep Sandbox, Executable `CADTests` Verifier & Self-Healing Critic."""

    agent_name = "BRepVerificationAndRepairSubAgent"
    role = "OpenCascade B-Rep Inspector, CADTests Verifier & Self-Healing Critic"

    def run(
        self,
        candidates: List[Tuple[str, str]],
        backend: ModelBackend,
        prompt: str,
        assertions: CADSpecAssertions,
        metrology: Optional[ImageMetrologyReport] = None,
        image_path: Optional[Path] = None,
        max_refinement_rounds: int = 2,
        output_dir: Optional[Path] = None,
        part_name: str = "part",
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[List[CandidateAttempt], Optional[CandidateAttempt], SubAgentTraceEntry]:
        t0 = time.perf_counter()
        evaluated: List[CandidateAttempt] = []
        total_repairs = 0
        any_repaired_success = False

        for idx, (src_tag, code) in enumerate(candidates):
            cand_repairs = 0
            exec_res = execute_cad_script(code)
            if not exec_res.success or exec_res.shape is None:
                cand_repairs += 1
                total_repairs += 1
                repaired_code = backend.refine_candidate(
                    code=code,
                    prompt=prompt,
                    feedback_text=f"Compilation Error:\n{exec_res.error}\n{exec_res.traceback_str}",
                    target_image_path=image_path,
                )
                if repaired_code and repaired_code != code:
                    code = repaired_code
                    exec_res = execute_cad_script(code)
                    if exec_res.success and exec_res.shape is not None:
                        any_repaired_success = True

            if not exec_res.success or exec_res.shape is None:
                evaluated.append(
                    CandidateAttempt(
                        source_tag=src_tag,
                        code=code,
                        compile_success=False,
                        internal_selection_score=0.0,
                        execution=exec_res,
                        error=exec_res.error,
                        repair_rounds=cand_repairs,
                    )
                )
                continue

            brep_rep = inspect_shape(
                exec_res.shape,
                watertight_mesh=exec_res.mesh.is_watertight if exec_res.mesh is not None else None,
            )
            test_res = run_cad_tests(brep_rep, assertions)

            round_num = 0
            while not test_res.passed_all and round_num < max_refinement_rounds:
                round_num += 1
                cand_repairs += 1
                total_repairs += 1

                diag_img: Optional[Path] = None
                if output_dir is not None and exec_res.mesh is not None:
                    diag_img = Path(output_dir) / f"{part_name}_cand{idx}_r{round_num}_diag.png"
                    try:
                        render_diagnostic_sheet(
                            exec_res.mesh,
                            output_path=diag_img,
                            brep_report=brep_rep,
                            title=f"Repair Critic {part_name} ({src_tag} round {round_num})",
                        )
                    except Exception:
                        diag_img = None

                feedback_str = (
                    test_res.format_feedback_for_agent()
                    + "\n\n"
                    + brep_rep.to_prompt_table(max_faces=12)
                )
                refined_code = backend.refine_candidate(
                    code=code,
                    prompt=prompt,
                    feedback_text=feedback_str,
                    target_image_path=image_path or diag_img,
                )
                if not refined_code or refined_code == code:
                    break
                new_exec = execute_cad_script(refined_code)
                if new_exec.success and new_exec.shape is not None:
                    new_brep = inspect_shape(
                        new_exec.shape,
                        watertight_mesh=new_exec.mesh.is_watertight if new_exec.mesh is not None else None,
                    )
                    new_tests = run_cad_tests(new_brep, assertions)
                    if new_tests.pass_rate >= test_res.pass_rate:
                        if new_tests.pass_rate > test_res.pass_rate:
                            any_repaired_success = True
                        code = refined_code
                        exec_res = new_exec
                        brep_rep = new_brep
                        test_res = new_tests

            sel_score, img_iou = score_candidate_internally(exec_res, test_res, metrology)
            evaluated.append(
                CandidateAttempt(
                    source_tag=src_tag,
                    code=code,
                    compile_success=True,
                    internal_selection_score=sel_score,
                    cad_tests=test_res,
                    brep_report=brep_rep,
                    image_silhouette_iou=img_iou,
                    execution=exec_res,
                    repair_rounds=cand_repairs,
                )
            )

        valid_cands = [
            c
            for c in evaluated
            if c.compile_success and c.execution is not None and c.execution.shape is not None
        ]
        winner: Optional[CandidateAttempt] = None
        if valid_cands:
            valid_cands.sort(key=lambda c: c.internal_selection_score, reverse=True)
            winner = valid_cands[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if winner is None:
            status = "warning"
            summary = f"0/{len(evaluated)} candidates compiled into a valid B-Rep solid."
        else:
            status = "repaired" if any_repaired_success else "success"
            tr_str = (
                f"{winner.cad_tests.num_passed}/{winner.cad_tests.num_total} ({winner.cad_tests.pass_rate*100:.0f}%)"
                if winner.cad_tests
                else "N/A"
            )
            summary = (
                f"Verified {len(valid_cands)}/{len(evaluated)} valid B-Rep candidates | "
                f"Winner={winner.source_tag} (CADTests={tr_str}, Score={winner.internal_selection_score:.1f}%, "
                f"Repairs={total_repairs})"
            )

        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status=status,
            duration_ms=elapsed_ms,
            summary=summary,
            metrics={
                "candidates_evaluated": len(evaluated),
                "candidates_compiled": len(valid_cands),
                "total_repair_rounds": total_repairs,
                "winner_source": winner.source_tag if winner else None,
                "winner_internal_score": round(winner.internal_selection_score, 2) if winner else 0.0,
                "winner_cad_tests_pass_rate": round(winner.cad_tests.pass_rate, 3)
                if (winner and winner.cad_tests)
                else 0.0,
            },
        )
        if telemetry is not None:
            telemetry.record(entry)
        return evaluated, winner, entry

    def __call__(
        self,
        candidates: List[Tuple[str, str]],
        backend: ModelBackend,
        prompt: str,
        assertions: CADSpecAssertions,
        metrology: Optional[ImageMetrologyReport] = None,
        image_path: Optional[Path] = None,
        max_refinement_rounds: int = 2,
        output_dir: Optional[Path] = None,
        part_name: str = "part",
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[List[CandidateAttempt], Optional[CandidateAttempt], SubAgentTraceEntry]:
        return self.run(
            candidates=candidates,
            backend=backend,
            prompt=prompt,
            assertions=assertions,
            metrology=metrology,
            image_path=image_path,
            max_refinement_rounds=max_refinement_rounds,
            output_dir=output_dir,
            part_name=part_name,
            telemetry=telemetry,
        )


class CADFitOptimizationSubAgent:
    """Sub-Agent 5: Continuous Parameter Optimization (`CADFit` Derivative-Free Search)."""

    agent_name = "CADFitOptimizationSubAgent"
    role = "Derivative-Free Continuous Parameter Optimizer (2D Silhouette & 3D Mesh Fitting)"

    def run(
        self,
        winner: CandidateAttempt,
        assertions: CADSpecAssertions,
        metrology: Optional[ImageMetrologyReport] = None,
        target_mesh: Optional[Union[trimesh.Trimesh, cq.Workplane, cq.Shape]] = None,
        enable_optimization: bool = True,
        max_evals: int = 28,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[CandidateAttempt, Optional[OptimizationResult], SubAgentTraceEntry]:
        t0 = time.perf_counter()
        if (
            not enable_optimization
            or winner.execution is None
            or not winner.execution.params
        ):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            reason = (
                "Continuous parameter optimization disabled by request"
                if not enable_optimization
                else "Winning candidate has no continuous PARAMS dict to tune"
            )
            entry = SubAgentTraceEntry(
                agent_name=self.agent_name,
                role=self.role,
                status="skipped",
                duration_ms=elapsed_ms,
                summary=reason,
                metrics={"enabled": enable_optimization, "num_params": 0},
            )
            if telemetry is not None:
                telemetry.record(entry)
            return winner, None, entry

        opt_res: Optional[OptimizationResult] = None
        mode = "parametric_lock"

        if target_mesh is not None:
            mode = "mesh_3d_cadfit"
            opt_res = optimize_parameters_to_mesh(
                code=winner.code,
                target_mesh_or_shape=target_mesh,
                max_evals=max_evals,
            )
        elif metrology is not None:
            mode = "image_2d_cadfit"
            opt_res = optimize_parameters_to_image(
                code=winner.code,
                target_image_or_report=metrology,
                max_evals=max_evals,
            )

        if (
            opt_res is not None
            and opt_res.success
            and opt_res.best_execution is not None
            and opt_res.best_execution.shape is not None
            and opt_res.optimized_score > opt_res.initial_score + 0.005
        ):
            winner.execution = opt_res.best_execution
            winner.param_optimization = opt_res
            winner.brep_report = inspect_shape(
                winner.execution.shape,
                watertight_mesh=winner.execution.mesh.is_watertight
                if winner.execution.mesh is not None
                else None,
            )
            winner.cad_tests = run_cad_tests(winner.brep_report, assertions)
            sel_score, img_iou = score_candidate_internally(
                winner.execution, winner.cad_tests, metrology
            )
            winner.internal_selection_score = sel_score
            winner.image_silhouette_iou = img_iou
        elif opt_res is not None:
            winner.param_optimization = opt_res

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if opt_res is not None:
            summary = (
                f"Mode={mode} | Evaluations={opt_res.num_evaluations} | "
                f"Score: {opt_res.initial_score:.3f} -> {opt_res.optimized_score:.3f} "
                f"({len(winner.execution.params)} PARAMS tuned)"
            )
            status = "success"
            metrics = {
                "mode": mode,
                "num_evaluations": opt_res.num_evaluations,
                "initial_score": round(opt_res.initial_score, 4),
                "optimized_score": round(opt_res.optimized_score, 4),
                "optimized_params": opt_res.optimized_params,
            }
        else:
            summary = (
                f"Verified {len(winner.execution.params)} analytical PARAMS directly against prompt/standards "
                f"(no 2D image silhouette target required)"
            )
            status = "success"
            metrics = {
                "mode": mode,
                "num_evaluations": 1,
                "locked_params": winner.execution.params,
            }

        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status=status,
            duration_ms=elapsed_ms,
            summary=summary,
            metrics=metrics,
        )
        if telemetry is not None:
            telemetry.record(entry)
        return winner, opt_res, entry

    def __call__(
        self,
        winner: CandidateAttempt,
        assertions: CADSpecAssertions,
        metrology: Optional[ImageMetrologyReport] = None,
        target_mesh: Optional[Union[trimesh.Trimesh, cq.Workplane, cq.Shape]] = None,
        enable_optimization: bool = True,
        max_evals: int = 28,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[CandidateAttempt, Optional[OptimizationResult], SubAgentTraceEntry]:
        return self.run(
            winner=winner,
            assertions=assertions,
            metrology=metrology,
            target_mesh=target_mesh,
            enable_optimization=enable_optimization,
            max_evals=max_evals,
            telemetry=telemetry,
        )


class PoseCanonicalizerAndJudgeSubAgent:
    """Sub-Agent 6: Canonical Pose Normalizer, Artifact Exporter & Multi-Regime 3D Judge."""

    agent_name = "PoseCanonicalizerAndJudgeSubAgent"
    role = "SO(3) Pose Normalizer, STEP/STL Exporter & Multi-Regime Geometric Judge"

    def evaluate_against_target(
        self,
        pred: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
        target: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
        n_points: int = 8192,
    ) -> SimilarityReport:
        """Run multi-regime geometric evaluation (`raw`, `normalized`, `icp_24`) against a hidden target."""
        return evaluate_against_target(pred, target, n_points=n_points)

    def run(
        self,
        winner: CandidateAttempt,
        assertions: CADSpecAssertions,
        output_dir: Union[str, Path],
        part_name: str,
        pose_config: Optional[CanonicalPoseConfig] = None,
        image_path: Optional[Path] = None,
        hidden_target: Optional[Union[trimesh.Trimesh, cq.Workplane, cq.Shape]] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[Dict[str, Any], SubAgentTraceEntry]:
        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = pose_config or CanonicalPoseConfig()

        assert winner.execution is not None and winner.execution.shape is not None
        canon_shape = canonicalize_shape(winner.execution.shape, cfg)
        canon_mesh = shape_to_trimesh(canon_shape, tolerance=0.04)
        final_brep = inspect_shape(canon_shape, watertight_mesh=canon_mesh.is_watertight)
        final_tests = run_cad_tests(final_brep, assertions)

        step_path = out_dir / f"{part_name}.step"
        stl_path = out_dir / f"{part_name}.stl"
        code_path = out_dir / f"{part_name}.py"
        diag_path = out_dir / f"{part_name}_diagnostic.png"

        cq.exporters.export(canon_shape, str(step_path), exportType="STEP")
        cq.exporters.export(canon_shape, str(stl_path), exportType="STL", tolerance=0.04)
        code_path.write_text(winner.code, encoding="utf-8")

        tgt_img_arr = None
        if image_path is not None and Path(image_path).exists():
            from PIL import Image

            tgt_img_arr = np.array(Image.open(image_path).convert("RGB"))

        render_diagnostic_sheet(
            canon_mesh,
            output_path=diag_path,
            brep_report=final_brep,
            title=f"ForgeCAD: {part_name} ({winner.source_tag} | Score={winner.internal_selection_score:.1f}%)",
            target_image=tgt_img_arr,
        )

        sim_report: Optional[SimilarityReport] = None
        if hidden_target is not None:
            sim_report = self.evaluate_against_target(canon_mesh, hidden_target)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if sim_report is not None:
            summary = (
                f"Exported STEP/STL/PY | Hackathon Score={sim_report.overall_hackathon_score:.2f}/100 "
                f"(ICP-24 IoU={sim_report.icp_24.volumetric_iou*100:.1f}%, "
                f"Norm IoU={sim_report.normalized.volumetric_iou*100:.1f}%, "
                f"Raw IoU={sim_report.raw.volumetric_iou*100:.1f}%, "
                f"CDx10^3={sim_report.icp_24.chamfer_l2_x1000:.3f})"
            )
        else:
            summary = (
                f"Canonicalized pose (origin={cfg.origin_mode}) & exported STEP/STL/PY | "
                f"Vol={final_brep.volume:.1f} mm^3, CADTests={final_tests.num_passed}/{final_tests.num_total}"
            )

        entry = SubAgentTraceEntry(
            agent_name=self.agent_name,
            role=self.role,
            status="success",
            duration_ms=elapsed_ms,
            summary=summary,
            metrics={
                "origin_mode": cfg.origin_mode,
                "scale_mode": cfg.scale_mode,
                "volume_mm3": round(final_brep.volume, 2),
                "surface_area_mm2": round(final_brep.surface_area, 2),
                "cad_tests_pass_rate": round(final_tests.pass_rate, 3),
                "hackathon_score": round(sim_report.overall_hackathon_score, 2) if sim_report else None,
                "icp24_iou": round(sim_report.icp_24.volumetric_iou, 4) if sim_report else None,
                "normalized_iou": round(sim_report.normalized.volumetric_iou, 4) if sim_report else None,
                "raw_iou": round(sim_report.raw.volumetric_iou, 4) if sim_report else None,
                "chamfer_l2_x1000": round(sim_report.icp_24.chamfer_l2_x1000, 4) if sim_report else None,
            },
        )
        if telemetry is not None:
            telemetry.record(entry)

        bundle = {
            "canon_shape": canon_shape,
            "canon_mesh": canon_mesh,
            "final_brep": final_brep,
            "final_tests": final_tests,
            "step_path": step_path,
            "stl_path": stl_path,
            "code_path": code_path,
            "diagnostic_sheet_path": diag_path,
            "similarity_report": sim_report,
        }
        return bundle, entry

    def __call__(
        self,
        winner: CandidateAttempt,
        assertions: CADSpecAssertions,
        output_dir: Union[str, Path],
        part_name: str,
        pose_config: Optional[CanonicalPoseConfig] = None,
        image_path: Optional[Path] = None,
        hidden_target: Optional[Union[trimesh.Trimesh, cq.Workplane, cq.Shape]] = None,
        telemetry: Optional[MultiAgentTelemetry] = None,
    ) -> Tuple[Dict[str, Any], SubAgentTraceEntry]:
        return self.run(
            winner=winner,
            assertions=assertions,
            output_dir=output_dir,
            part_name=part_name,
            pose_config=pose_config,
            image_path=image_path,
            hidden_target=hidden_target,
            telemetry=telemetry,
        )
