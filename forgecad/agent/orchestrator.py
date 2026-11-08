"""ForgeCAD Multi-Stage Agent Orchestrator (Intake -> Swarm Synthesis -> B-Rep Sandbox -> CADFit Optimization -> Canonical Export)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
import trimesh

from forgecad.agent.backends import HybridEnsembleBackend, ModelBackend
from forgecad.agent.rag_library import RAGLibrary, get_default_rag_library
from forgecad.agent.subagents import (
    MultiAgentTelemetry,
    SubAgentTraceEntry,
    TopologyPlannerSubAgent,
)
from forgecad.reporting.report_engine import generate_part_audit_report
from forgecad.agent.standards_kb import (
    compile_assertions_from_prompt,
    extract_engineering_standards,
)
from forgecad.eval.cad_tests import CADSpecAssertions, CADTestSuiteResult, run_cad_tests
from forgecad.eval.metrics import SimilarityReport, compute_geometric_similarity
from forgecad.kernel.brep_tessellator import extract_interactive_3d_scene
from forgecad.kernel.inspector import BRepReport, inspect_shape
from forgecad.kernel.pose_normalizer import (
    CanonicalPoseConfig,
    canonicalize_shape,
)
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
class GenerationRequest:
    """Input request for turning a prompt and/or image into a verified CAD model."""

    prompt: str = ""
    image_path: Optional[Union[str, Path]] = None
    output_dir: Union[str, Path] = "/tmp/forgecad_out"
    part_name: str = "part"
    n_candidates: int = 3
    max_refinement_rounds: int = 2
    enable_param_optimization: bool = True
    param_opt_max_evals: int = 28
    pose_config: CanonicalPoseConfig = field(default_factory=CanonicalPoseConfig)
    custom_assertions: Optional[CADSpecAssertions] = None
    # Optional hidden target for local benchmark evaluation
    hidden_target: Optional[Union[trimesh.Trimesh, cq.Workplane, cq.Shape]] = None


@dataclass
class CandidateRecord:
    """Telemetry for a single synthesized & evaluated CAD program candidate."""

    source_tag: str
    code: str
    compile_success: bool
    internal_selection_score: float  # [0, 100] self-verification score (used when hidden target is unknown!)
    cad_tests: Optional[CADTestSuiteResult] = None
    brep_report: Optional[BRepReport] = None
    image_silhouette_iou: Optional[float] = None
    param_optimization: Optional[OptimizationResult] = None
    execution: Optional[ExecutionResult] = None
    error: Optional[str] = None


@dataclass
class GenerationResponse:
    """Complete output from the ForgeCAD Agent Orchestrator."""

    success: bool
    part_name: str
    selected_source: str
    final_code: str
    final_params: Dict[str, float]
    internal_confidence_score: float
    step_path: Optional[Path] = None
    stl_path: Optional[Path] = None
    code_path: Optional[Path] = None
    diagnostic_sheet_path: Optional[Path] = None
    brep_report: Optional[BRepReport] = None
    cad_tests_result: Optional[CADTestSuiteResult] = None
    metrology_report: Optional[ImageMetrologyReport] = None
    standards_extracted: Dict[str, Any] = field(default_factory=dict)
    candidates_evaluated: List[CandidateRecord] = field(default_factory=list)
    hidden_target_similarity: Optional[SimilarityReport] = None
    telemetry: Optional[MultiAgentTelemetry] = None
    report_md_path: Optional[Path] = None
    report_json_path: Optional[Path] = None
    scene_3d: Optional[Dict[str, Any]] = None
    total_time_ms: float = 0.0

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "part_name": self.part_name,
            "selected_source": self.selected_source,
            "final_params": self.final_params,
            "internal_confidence_score": round(self.internal_confidence_score, 2),
            "cad_tests_pass_rate": self.cad_tests_result.pass_rate if self.cad_tests_result else 0.0,
            "is_valid_brep": self.brep_report.is_valid_brep if self.brep_report else False,
            "is_watertight": self.brep_report.is_watertight if self.brep_report else False,
            "num_cylindrical_holes": len(self.brep_report.cylindrical_holes) if self.brep_report else 0,
            "step_path": str(self.step_path) if self.step_path else None,
            "stl_path": str(self.stl_path) if self.stl_path else None,
            "code_path": str(self.code_path) if self.code_path else None,
            "diagnostic_sheet_path": str(self.diagnostic_sheet_path) if self.diagnostic_sheet_path else None,
            "brep_summary": self.brep_report.to_summary_dict(max_entities=12) if self.brep_report else None,
            "cad_tests": self.cad_tests_result.to_dict() if self.cad_tests_result else None,
            "hidden_target_similarity": self.hidden_target_similarity.to_dict() if self.hidden_target_similarity else None,
            "num_candidates_evaluated": len(self.candidates_evaluated),
            "scene_3d": self.scene_3d,
            "total_time_ms": round(self.total_time_ms, 1),
        }


class ForgeCADOrchestrator:
    """End-to-End Multimodal CAD Generation, Verification, and Optimization Agent."""

    def __init__(
        self,
        backend: Optional[ModelBackend] = None,
        rag_library: Optional[RAGLibrary] = None,
    ) -> None:
        self.rag = rag_library or get_default_rag_library()
        self.backend = backend or HybridEnsembleBackend(rule_backend=None)

    def _score_candidate_internally(
        self,
        exec_res: ExecutionResult,
        cad_tests: CADTestSuiteResult,
        metrology: Optional[ImageMetrologyReport] = None,
    ) -> Tuple[float, Optional[float]]:
        """Compute internal self-verification score in [0, 100] WITHOUT access to the hidden target."""
        if not exec_res.success or exec_res.mesh is None:
            return 0.0, None

        # 1. CADTests pass rate (up to 60 points, or 85 points if text-only)
        test_score = cad_tests.pass_rate * 100.0

        # 2. Image 2D Silhouette + Edge match (if input image provided)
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
            # Penalty if warnings occurred during safe_fillet fallback
            warn_penalty = min(10.0, 2.5 * len(exec_res.warnings))
            combined = max(0.0, test_score - warn_penalty)

        return float(np.clip(combined, 0.0, 100.0)), img_iou

    def run(self, req: GenerationRequest) -> GenerationResponse:
        """Execute the full 5-Stage ForgeCAD pipeline for a `GenerationRequest`."""
        t0 = time.perf_counter()
        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # === STAGE 1: MULTIMODAL INTAKE, METROLOGY & SPEC COMPILATION ===
        img_path = Path(req.image_path) if req.image_path else None
        metrology: Optional[ImageMetrologyReport] = None
        if img_path is not None and img_path.exists():
            metrology = analyze_input_image(img_path, target_res=256)

        t_s1 = time.perf_counter()
        standards = extract_engineering_standards(req.prompt)
        assertions = req.custom_assertions or compile_assertions_from_prompt(req.prompt)
        telemetry = MultiAgentTelemetry()
        telemetry.record(
            SubAgentTraceEntry(
                agent_name="MetrologyAndStandardsSubAgent",
                role="2D CV Metrology & Engineering Standards KB",
                status="success",
                duration_ms=(time.perf_counter() - t_s1) * 1000.0,
                summary=f"Extracted {len(standards.get('notes', []))} standard note(s); modality={getattr(metrology, 'modality', 'image') if metrology else 'text_only'}",
                metrics={"notes": len(standards.get("notes", []))},
            )
        )
        planner = TopologyPlannerSubAgent()
        csg_plan, rag_context, _ = planner.run(
            prompt=req.prompt,
            metrology=metrology,
            standards=standards,
            assertions=assertions,
            rag_library=self.rag,
            telemetry=telemetry,
        )

        # === STAGE 2: MULTI-PATH CANDIDATE SWARM ===
        t_s2 = time.perf_counter()
        raw_candidates = self.backend.generate_candidates(
            prompt=req.prompt,
            image_path=img_path,
            metrology=metrology,
            rag_context=rag_context,
            standards_notes=standards.get("notes", []),
            n_candidates=req.n_candidates,
        )
        telemetry.record(
            SubAgentTraceEntry(
                agent_name="ParametricSynthesisSubAgent",
                role="Multi-Candidate Parametric Code Synthesis",
                status="success" if raw_candidates else "warning",
                duration_ms=(time.perf_counter() - t_s2) * 1000.0,
                summary=f"Synthesized {len(raw_candidates)} candidate program(s) ({[c[0] for c in raw_candidates]})",
                metrics={"n_candidates": len(raw_candidates)},
            )
        )

        evaluated: List[CandidateRecord] = []

        # === STAGE 3 & 4: B-REP SANDBOX, CADTests & CONTINUOUS PARAMETER OPTIMIZATION ===
        for idx, (src_tag, code) in enumerate(raw_candidates):
            exec_res = execute_cad_script(code)
            if not exec_res.success or exec_res.shape is None:
                # Attempt 1 immediate repair round if compilation failed
                repaired_code = self.backend.refine_candidate(
                    code=code,
                    prompt=req.prompt,
                    feedback_text=f"Compilation Error:\n{exec_res.error}\n{exec_res.traceback_str}",
                    target_image_path=img_path,
                )
                if repaired_code:
                    code = repaired_code
                    exec_res = execute_cad_script(code)

            if not exec_res.success or exec_res.shape is None:
                evaluated.append(
                    CandidateRecord(
                        source_tag=src_tag,
                        code=code,
                        compile_success=False,
                        internal_selection_score=0.0,
                        execution=exec_res,
                        error=exec_res.error,
                    )
                )
                continue

            # Run CADFit Continuous Parameter Optimization if enabled and image/target is present
            opt_res: Optional[OptimizationResult] = None
            if req.enable_param_optimization and exec_res.params:
                if metrology is not None:
                    opt_res = optimize_parameters_to_image(
                        code=code,
                        target_image_or_report=metrology,
                        max_evals=req.param_opt_max_evals,
                    )
                    if (
                        opt_res.success
                        and opt_res.best_execution is not None
                        and opt_res.optimized_score > opt_res.initial_score + 0.005
                    ):
                        exec_res = opt_res.best_execution

            brep_rep = inspect_shape(
                exec_res.shape,
                watertight_mesh=exec_res.mesh.is_watertight if exec_res.mesh is not None else None,
            )
            test_res = run_cad_tests(brep_rep, assertions)

            # Iterative refinement if CADTests failed
            round_num = 0
            while not test_res.passed_all and round_num < req.max_refinement_rounds:
                round_num += 1
                feedback_str = (
                    test_res.format_feedback_for_agent()
                    + "\n\n"
                    + brep_rep.to_prompt_table(max_faces=12)
                )
                refined_code = self.backend.refine_candidate(
                    code=code,
                    prompt=req.prompt,
                    feedback_text=feedback_str,
                    target_image_path=img_path,
                )
                if not refined_code or refined_code == code:
                    break
                new_exec = execute_cad_script(refined_code)
                if new_exec.success and new_exec.shape is not None:
                    new_brep = inspect_shape(new_exec.shape)
                    new_tests = run_cad_tests(new_brep, assertions)
                    if new_tests.pass_rate >= test_res.pass_rate:
                        code = refined_code
                        exec_res = new_exec
                        brep_rep = new_brep
                        test_res = new_tests

            sel_score, img_iou = self._score_candidate_internally(exec_res, test_res, metrology)
            rank_bonus = 0.25 if idx == 0 else 0.0
            sel_score = min(100.0, sel_score + rank_bonus)
            evaluated.append(
                CandidateRecord(
                    source_tag=src_tag,
                    code=code,
                    compile_success=True,
                    internal_selection_score=sel_score,
                    cad_tests=test_res,
                    brep_report=brep_rep,
                    image_silhouette_iou=img_iou,
                    param_optimization=opt_res,
                    execution=exec_res,
                )
            )

        # Pick best candidate by `internal_selection_score`
        valid_cands = [c for c in evaluated if c.compile_success and c.execution is not None and c.execution.shape is not None]
        if not valid_cands:
            return GenerationResponse(
                success=False,
                part_name=req.part_name,
                selected_source="none",
                final_code=raw_candidates[0][1] if raw_candidates else "",
                final_params={},
                internal_confidence_score=0.0,
                metrology_report=metrology,
                standards_extracted=standards,
                candidates_evaluated=evaluated,
                total_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        valid_cands.sort(key=lambda c: c.internal_selection_score, reverse=True)
        winner = valid_cands[0]
        assert winner.execution is not None and winner.execution.shape is not None

        # === STAGE 5: CANONICAL POSE NORMALIZATION & EXPORT ===
        canon_shape = canonicalize_shape(winner.execution.shape, req.pose_config)
        canon_mesh = shape_to_trimesh(canon_shape, tolerance=0.04)
        final_brep = inspect_shape(canon_shape, watertight_mesh=canon_mesh.is_watertight)
        final_tests = run_cad_tests(final_brep, assertions)

        step_path = out_dir / f"{req.part_name}.step"
        stl_path = out_dir / f"{req.part_name}.stl"
        code_path = out_dir / f"{req.part_name}.py"
        diag_path = out_dir / f"{req.part_name}_diagnostic.png"

        cq.exporters.export(canon_shape, str(step_path), exportType="STEP")
        cq.exporters.export(canon_shape, str(stl_path), exportType="STL", tolerance=0.04)
        code_path.write_text(winner.code, encoding="utf-8")

        tgt_img_arr = None
        if img_path is not None and img_path.exists():
            from PIL import Image

            tgt_img_arr = np.array(Image.open(img_path).convert("RGB"))

        render_diagnostic_sheet(
            canon_mesh,
            output_path=diag_path,
            brep_report=final_brep,
            title=f"ForgeCAD: {req.part_name} ({winner.source_tag} | Score={winner.internal_selection_score:.1f}%)",
            target_image=tgt_img_arr,
        )

        telemetry.record(
            SubAgentTraceEntry(
                agent_name="BRepVerificationAndRepairSubAgent",
                role="OpenCascade Sandbox & Executable CADTests Critic",
                status="success" if final_tests.passed_all else "warning",
                duration_ms=winner.execution.execution_time_ms if winner.execution else 0.0,
                summary=f"Winner {winner.source_tag}: CADTests={final_tests.pass_rate*100:.0f}% ({final_tests.num_passed}/{final_tests.num_total}), faces={final_brep.num_faces}, holes={len(final_brep.cylindrical_holes)}",
                metrics={"pass_rate": final_tests.pass_rate, "num_faces": final_brep.num_faces},
            )
        )
        telemetry.record(
            SubAgentTraceEntry(
                agent_name="CADFitOptimizationSubAgent",
                role="Derivative-Free Continuous Parameter Optimizer",
                status="success" if winner.param_optimization else "skipped",
                duration_ms=0.0,
                summary=(
                    f"Optimized score {winner.param_optimization.initial_score:.3f} -> {winner.param_optimization.optimized_score:.3f}"
                    if winner.param_optimization
                    else "Direct parametric match (no continuous shift required)"
                ),
                metrics={},
            )
        )
        t_s6 = time.perf_counter()
        sim_report: Optional[SimilarityReport] = None
        if req.hidden_target is not None:
            sim_report = compute_geometric_similarity(canon_mesh, req.hidden_target)
        telemetry.record(
            SubAgentTraceEntry(
                agent_name="PoseCanonicalizerAndJudgeSubAgent",
                role="Origin/Scale Canonicalizer & 24-Octahedral ICP Judge",
                status="success",
                duration_ms=(time.perf_counter() - t_s6) * 1000.0,
                summary=(
                    f"Canonicalized to {req.pose_config.origin_mode}; ICP-24 IoU={sim_report.icp_24.volumetric_iou*100:.1f}%, Hackathon Score={sim_report.overall_hackathon_score:.1f}"
                    if sim_report
                    else f"Canonicalized to {req.pose_config.origin_mode}; Confidence={winner.internal_selection_score:.1f}%"
                ),
                metrics={"hackathon_score": sim_report.overall_hackathon_score if sim_report else winner.internal_selection_score},
            )
        )
        scene_3d = extract_interactive_3d_scene(canon_shape)
        total_ms = (time.perf_counter() - t0) * 1000.0
        rep_md, rep_json = generate_part_audit_report(
            part_name=req.part_name,
            prompt=req.prompt,
            output_dir=out_dir,
            brep_report=final_brep,
            cad_tests=final_tests,
            telemetry=telemetry,
            opt_result=winner.param_optimization,
            similarity=sim_report,
            selected_source=winner.source_tag,
            code=winner.code,
            total_time_ms=total_ms,
            internal_confidence_score=winner.internal_selection_score,
        )

        return GenerationResponse(
            success=True,
            part_name=req.part_name,
            selected_source=winner.source_tag,
            final_code=winner.code,
            final_params=winner.execution.params,
            internal_confidence_score=winner.internal_selection_score,
            step_path=step_path,
            stl_path=stl_path,
            code_path=code_path,
            diagnostic_sheet_path=diag_path,
            brep_report=final_brep,
            cad_tests_result=final_tests,
            metrology_report=metrology,
            standards_extracted=standards,
            candidates_evaluated=evaluated,
            hidden_target_similarity=sim_report,
            telemetry=telemetry,
            report_md_path=rep_md,
            report_json_path=rep_json,
            scene_3d=scene_3d,
            total_time_ms=total_ms,
        )
