"""ForgeCAD Studio v3.0: 6-Stage Segmented 3D-to-CAD Pipeline Coordinator (`ForgeCADPipelineV3`).

Coordinates the 6 stages documented in Sections 3, 4, 5, and 6 of `MASTER_ARCHITECTURE_BLUEPRINT_2026.md`:
1. Stage 1: Multi-View Orthographic Generator & VLM Spec Extractor (`MultiViewGenerator`)
2. Stage 2: Pixel-Aligned 3D Rough Mesh Reconstructor (`Pixal3DReconstructor`)
3. Stage 3: Watertight Manifold Remesher & Feature-Preserving Smoother (`ManifoldRemesher`)
4. Stage 4: 3D Semantic Part Segmentation (`SegviGenPartSegmenter`)
5. Stage 5: Per-Part B-Rep Reverse Engineering & Variation Generator (`PartBRepFitter`)
6. Stage 6: Segmented Assembly Merger & Multi-Format Dual Exporter (`SegmentedAssemblyMerger`)
Managed dynamically across 40-100GB (Brev), 16-24GB, and 8GB VRAM with `StageVRAMOrchestrator`.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
import trimesh

from forgecad.agent.part_brep_fitter import FittedPartBRep, PartBRepFitter, PartVariation
from forgecad.agent.segmented_assembly_merger import MergedAssemblyResult, SegmentedAssemblyMerger
from forgecad.agent.vram_orchestrator import StageVRAMOrchestrator
from forgecad.eval.sphere_forge_scorer import SphereForgeScoreBreakdown, SphereForgeScorer
from forgecad.vision.multiview_generator import MultiViewBundle, MultiViewGenerator
from forgecad.vision.pixal3d_reconstructor import Pixal3DReconstructor
from forgecad.vision.remesher import ManifoldRemesher
from forgecad.vision.segvigen_segmenter import SegmentationResult, SegmentedSubPart, SegviGenPartSegmenter


@dataclass
class PipelineV3Result:
    """Full execution output of the ForgeCAD v3.0 6-Stage Pipeline."""

    success: bool
    part_name: str
    stage1_bundle: MultiViewBundle
    stage2_rough_mesh: trimesh.Trimesh
    stage3_clean_mesh: trimesh.Trimesh
    stage4_segmentation: SegmentationResult
    stage5_fitted_parts: List[FittedPartBRep]
    stage6_assembly: MergedAssemblyResult
    step_path: Path
    py_path: Path
    stl_path: Path
    glb_path: Optional[Path]
    grid_image_path: Optional[Path]
    scene_3d: Optional[Dict[str, Any]]
    total_time_ms: float
    stage_latencies_ms: Dict[str, float]
    sphere_forge_score: Optional[SphereForgeScoreBreakdown] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "part_name": self.part_name,
            "step_path": str(self.step_path),
            "py_path": str(self.py_path),
            "stl_path": str(self.stl_path),
            "glb_path": str(self.glb_path) if self.glb_path else None,
            "grid_image_path": str(self.grid_image_path) if self.grid_image_path else None,
            "total_time_ms": round(self.total_time_ms, 1),
            "stage_latencies_ms": {k: round(v, 1) for k, v in self.stage_latencies_ms.items()},
            "num_parts": len(self.stage5_fitted_parts),
            "parts_summary": [p.to_dict() for p in self.stage5_fitted_parts],
            "sphere_forge_score": self.sphere_forge_score.to_dict() if self.sphere_forge_score else None,
            "error": self.error,
            "metadata": self.metadata,
        }


class ForgeCADPipelineV3:
    """Master coordinator executing the end-to-end 6-stage Segmented 3D-to-CAD pipeline."""

    def __init__(self, use_gpu: bool = True, models_dir: Optional[Path] = None):
        self.use_gpu = use_gpu
        self.models_dir = models_dir or (Path(__file__).resolve().parent.parent.parent / "models")
        self.vram_mgr = StageVRAMOrchestrator.get_instance()

        self.stage1_generator = MultiViewGenerator(use_gpu=use_gpu, models_dir=self.models_dir)
        self.stage2_reconstructor = Pixal3DReconstructor(use_gpu=use_gpu, models_dir=self.models_dir)
        self.stage3_remesher = ManifoldRemesher(target_faces=8000)
        self.stage4_segmenter = SegviGenPartSegmenter(use_gpu=use_gpu, models_dir=self.models_dir)
        self.stage5_fitter = PartBRepFitter(use_gpu=use_gpu, models_dir=self.models_dir)
        self.stage6_merger = SegmentedAssemblyMerger()
        self.scorer = SphereForgeScorer()

    def run(
        self,
        prompt: str = "",
        reference_image: Optional[Union[Path, str, np.ndarray]] = None,
        part_name: str = "forge_part",
        output_dir: Optional[Path] = None,
        max_parts: int = 6,
        optimize_dimensions: bool = True,
        num_views: int = 8,
        ground_truth: Optional[Any] = None,
    ) -> PipelineV3Result:
        """Execute all 6 stages sequentially with VRAM management and export STEP deliverable."""
        t_start = time.perf_counter()
        output_dir = output_dir or (Path(__file__).resolve().parent.parent.parent / "outputs" / part_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        latencies: Dict[str, float] = {}

        # -------------------------------------------------------------
        # STAGE 1: Multi-View Orthographic Synthesis & Spec Extraction
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage1_multiview", required_vram_gb=8.0)
        bundle = self.stage1_generator.generate(
            prompt=prompt,
            reference_image=reference_image,
            resolution=512,
            output_dir=output_dir,
            num_views=num_views,
        )
        self.vram_mgr.exit_stage("stage1_multiview", unload_model=True)
        latencies["stage1_multiview"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # STAGE 2: Pixel-Aligned 3D Rough Mesh Reconstruction (Pixal3D)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage2_pixal3d", required_vram_gb=12.0)
        rough_mesh = self.stage2_reconstructor.reconstruct(
            bundle=bundle,
            part_name=part_name,
            output_dir=output_dir,
            grid_resolution=96,
        )
        self.vram_mgr.exit_stage("stage2_pixal3d", unload_model=True)
        latencies["stage2_pixal3d"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # STAGE 3: Watertight Manifold Remeshing & Sharp Feature Recovery
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage3_remesh", required_vram_gb=1.0)
        clean_mesh = self.stage3_remesher.clean_and_remesh(
            mesh=rough_mesh,
            part_name=part_name,
            output_dir=output_dir,
        )
        self.vram_mgr.exit_stage("stage3_remesh")
        latencies["stage3_remesh"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # STAGE 4: 3D Semantic Part Segmentation (SegviGen)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage4_segvigen", required_vram_gb=10.0)
        seg_result = self.stage4_segmenter.segment(
            mesh=clean_mesh,
            part_name=part_name,
            output_dir=output_dir,
            max_parts=max_parts,
        )
        self.vram_mgr.exit_stage("stage4_segvigen", unload_model=True)
        latencies["stage4_segvigen"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # STAGE 5: Per-Part B-Rep Reverse Engineering & Variations
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage5_brep_fitter", required_vram_gb=4.0)
        fitted_parts: List[FittedPartBRep] = []
        for sub_part in seg_result.parts:
            f_part = self.stage5_fitter.fit_part(
                sub_part,
                optimize_dimensions=optimize_dimensions,
                max_opt_evals=20,
            )
            fitted_parts.append(f_part)
        self.vram_mgr.exit_stage("stage5_brep_fitter")
        latencies["stage5_brep_fitter"] = (time.perf_counter() - t0) * 1000.0

        # -------------------------------------------------------------
        # STAGE 6: Assembly Merge, Verification & Multi-Format Dual Export
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        self.vram_mgr.enter_stage("stage6_assembly_merge", required_vram_gb=2.0)
        assembly_res = self.stage6_merger.merge_and_export(
            fitted_parts=fitted_parts,
            part_name=part_name,
            output_dir=output_dir,
            target_mesh_proxy=clean_mesh,
        )
        self.vram_mgr.exit_stage("stage6_assembly_merge")
        latencies["stage6_assembly_merge"] = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0

        # Optional Sphere Forge evaluation if ground truth or clean mesh is used
        eval_target = ground_truth if ground_truth is not None else clean_mesh
        score_res = None
        if assembly_res.shape is not None and eval_target is not None:
            try:
                score_res = self.scorer.score(assembly_res.shape, eval_target)
            except Exception:
                pass

        # Build full result
        return PipelineV3Result(
            success=assembly_res.success,
            part_name=part_name,
            stage1_bundle=bundle,
            stage2_rough_mesh=rough_mesh,
            stage3_clean_mesh=clean_mesh,
            stage4_segmentation=seg_result,
            stage5_fitted_parts=fitted_parts,
            stage6_assembly=assembly_res,
            step_path=assembly_res.step_path,
            py_path=assembly_res.py_path,
            stl_path=assembly_res.stl_path,
            glb_path=assembly_res.glb_path,
            grid_image_path=bundle.grid_image_path,
            scene_3d=assembly_res.scene_3d,
            total_time_ms=total_ms,
            stage_latencies_ms=latencies,
            sphere_forge_score=score_res,
            metadata={
                "hardware_tier": self.vram_mgr.profile.hardware_tier,
                "vram_gb": self.vram_mgr.profile.total_vram_gb,
            },
        )
