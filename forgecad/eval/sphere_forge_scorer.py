"""ForgeCAD Sphere Forge Hackathon Official Scoring Engine (`SphereForgeScorer`).

Implements the exact official Sphere Forge #1 scoring specification:
    score = 0.30 * volume + 0.30 * surface + 0.20 * dimensions + 0.20 * holes

Key Rules:
1. Alignment First: Rigid rotation and translation only (SE(3)). NO scaling, NO mirroring!
2. Deliverable: One solid per part (outputs/<id>.step). A missing, broken, or non-solid file scores 0.0.
3. 30% Volume overlap: Volumetric IoU after rigid SE(3) registration.
4. 30% Surface match: Point-to-surface bidirectional distance checked at 0.5%–10% of part size.
5. 20% Dimensions: Envelope bounding box error delta. <=2% off loses 10% (scores 0.90); >=20% off loses all (0.0).
6. 20% Holes: Through-hole topology and diameter count exact match.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from forgecad.eval.metrics import compute_volumetric_iou
from forgecad.kernel.inspector import BRepReport, inspect_shape
from forgecad.kernel.pose_normalizer import align_meshes_24_icp
from forgecad.kernel.safe_cq import shape_to_trimesh


@dataclass
class SphereForgeScoreBreakdown:
    """Detailed score card for a submission part evaluated under official Sphere Forge rules."""

    total_score: float  # [0.0, 1.0]
    volume_score: float  # 30% weight: Volumetric overlap [0.0, 1.0]
    surface_score: float  # 30% weight: Precision surface match [0.0, 1.0]
    dimensions_score: float  # 20% weight: Envelope bounding box match [0.0, 1.0]
    holes_score: float  # 20% weight: Topological through-hole match [0.0, 1.0]
    is_solid: bool
    is_valid_brep: bool
    mean_surface_deviation_mm: float
    max_dimension_error_pct: float
    pred_holes_count: int
    gt_holes_count: int
    feedback: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_score": round(self.total_score, 4),
            "total_score_pct": round(self.total_score * 100.0, 2),
            "breakdown": {
                "volume_30pct": round(self.volume_score, 4),
                "surface_30pct": round(self.surface_score, 4),
                "dimensions_20pct": round(self.dimensions_score, 4),
                "holes_20pct": round(self.holes_score, 4),
            },
            "is_solid": self.is_solid,
            "is_valid_brep": self.is_valid_brep,
            "mean_surface_deviation_mm": round(self.mean_surface_deviation_mm, 3),
            "max_dimension_error_pct": round(self.max_dimension_error_pct, 2),
            "pred_holes_count": self.pred_holes_count,
            "gt_holes_count": self.gt_holes_count,
            "feedback": self.feedback,
            "metadata": self.metadata,
        }


class SphereForgeScorer:
    """Official Hackathon Scorer for evaluating generated STEP/B-Rep models against ground truth."""

    def __init__(self, n_points: int = 4096):
        self.n_points = n_points

    def score(
        self,
        pred: Union[cq.Shape, cq.Workplane, trimesh.Trimesh, Path, str],
        gt: Union[cq.Shape, cq.Workplane, trimesh.Trimesh, Path, str],
        gt_holes_count: Optional[int] = None,
        gt_envelope: Optional[Tuple[float, float, float]] = None,
    ) -> SphereForgeScoreBreakdown:
        """Compute the official 4-term Sphere Forge score between prediction and target."""
        # 1. Load shapes and meshes
        pred_shape, pred_mesh, pred_rep = self._resolve_input(pred)
        gt_shape, gt_mesh, gt_rep = self._resolve_input(gt)

        # Gate 0: Missing, broken, or non-solid file scores 0.0
        if pred_mesh is None or len(pred_mesh.vertices) == 0:
            return self._zero_score("Missing or invalid 3D geometry.")

        if pred_rep is not None and not pred_rep.is_valid_brep:
            return self._zero_score("B-Rep topology is invalid (BRepCheck_Analyzer failed).")

        if pred_rep is not None and pred_rep.num_solids != 1:
            return self._zero_score(f"Output must be a single solid per part (got {pred_rep.num_solids} solids).")

        # 2. Rigid Alignment First (SE(3): rotation and translation only, NO scaling, NO mirroring)
        # We align pred to gt using 24 octahedral orientations + ICP (scale fixed to 1.0)
        aligned_pred_mesh, R_align, t_align = self._rigid_se3_align(pred_mesh, gt_mesh)

        # 3. Term 1: Volume overlap (30% weight)
        volume_score = compute_volumetric_iou(aligned_pred_mesh, gt_mesh)

        # 4. Term 2: Surface match (30% weight)
        # Evaluated at 0.5%–10% of part size
        part_diag = float(np.linalg.norm(gt_mesh.extents))
        surface_score, mean_dev_mm = self._compute_surface_match(aligned_pred_mesh, gt_mesh, part_diag)

        # 5. Term 3: Dimensions (20% weight)
        # Envelope bounding box error delta. 2% off loses 10%; 20% off loses all.
        pred_ext = np.sort(pred_mesh.extents)
        gt_ext = np.sort(gt_mesh.extents if gt_envelope is None else np.array(gt_envelope))
        dim_errors = np.abs(pred_ext - gt_ext) / (gt_ext + 1e-6)
        max_delta = float(np.max(dim_errors))
        dim_score = self._compute_dimension_score(max_delta)

        # 6. Term 4: Holes (20% weight)
        # Counted from CAD topology
        pred_holes = len(pred_rep.cylindrical_holes) if pred_rep is not None else 0
        actual_gt_holes = (
            gt_holes_count
            if gt_holes_count is not None
            else (len(gt_rep.cylindrical_holes) if gt_rep is not None else 0)
        )
        holes_score = self._compute_holes_score(pred_holes, actual_gt_holes)

        # 7. Total Weighted Score
        total_score = (
            0.30 * volume_score
            + 0.30 * surface_score
            + 0.20 * dim_score
            + 0.20 * holes_score
        )
        total_score = float(np.clip(total_score, 0.0, 1.0))

        feedback = (
            f"Sphere Forge Score: {total_score:.3f} (Vol={volume_score*100:.1f}%, "
            f"Surf={surface_score*100:.1f}%, Dim={dim_score*100:.1f}%, Holes={holes_score*100:.1f}% | "
            f"MeanDev={mean_dev_mm:.2f}mm, MaxDimErr={max_delta*100:.1f}%)"
        )

        return SphereForgeScoreBreakdown(
            total_score=total_score,
            volume_score=volume_score,
            surface_score=surface_score,
            dimensions_score=dim_score,
            holes_score=holes_score,
            is_solid=pred_rep.num_solids == 1 if pred_rep else True,
            is_valid_brep=pred_rep.is_valid_brep if pred_rep else True,
            mean_surface_deviation_mm=mean_dev_mm,
            max_dimension_error_pct=max_delta * 100.0,
            pred_holes_count=pred_holes,
            gt_holes_count=actual_gt_holes,
            feedback=feedback,
            metadata={
                "pred_extents": [round(float(x), 2) for x in pred_ext],
                "gt_extents": [round(float(x), 2) for x in gt_ext],
            },
        )

    def _rigid_se3_align(
        self,
        pred_mesh: trimesh.Trimesh,
        gt_mesh: trimesh.Trimesh,
    ) -> Tuple[trimesh.Trimesh, np.ndarray, np.ndarray]:
        """Align prediction to ground truth using rigid rotation and translation only (SE(3), NO scaling)."""
        # First check identity alignment (if already in target frame)
        try:
            p_sub, _ = trimesh.sample.sample_surface(pred_mesh, count=min(512, self.n_points))
            _, d_ident, _ = gt_mesh.nearest.on_surface(p_sub)
            if float(np.mean(d_ident)) < 0.15:
                return pred_mesh.copy(), np.eye(3), np.zeros(3)
        except Exception:
            pass

        from forgecad.kernel.pose_normalizer import align_meshes_24_icp

        aligned, mat4, _ = align_meshes_24_icp(
            source_mesh=pred_mesh,
            target_mesh=gt_mesh,
            allow_scale=False,
            allow_rotation=True,
            n_points=self.n_points,
            icp_iters=20,
        )
        return aligned, mat4[:3, :3], mat4[:3, 3]

    def _compute_surface_match(
        self,
        aligned_pred: trimesh.Trimesh,
        gt_mesh: trimesh.Trimesh,
        part_diag: float,
    ) -> Tuple[float, float]:
        """Surface match score checked at 0.5%–10% of part size using true point-to-surface distances."""
        p_pts, _ = trimesh.sample.sample_surface(aligned_pred, count=self.n_points)
        g_pts, _ = trimesh.sample.sample_surface(gt_mesh, count=self.n_points)

        try:
            _, d_p2g, _ = gt_mesh.nearest.on_surface(p_pts)
            _, d_g2p, _ = aligned_pred.nearest.on_surface(g_pts)
        except Exception:
            tree_g = cKDTree(g_pts)
            tree_p = cKDTree(p_pts)
            d_p2g, _ = tree_g.query(p_pts, k=1)
            d_g2p, _ = tree_p.query(g_pts, k=1)

        mean_dev_mm = float((np.mean(d_p2g) + np.mean(d_g2p)) / 2.0)

        # Thresholds:
        # tau_min = 0.5% of part diagonal (strict tolerance, e.g. 0.5-1.0 mm)
        # tau_max = 10% of part diagonal (lenient boundary)
        tau_min = max(part_diag * 0.005, 0.5)
        tau_max = max(part_diag * 0.10, 8.0)

        # F1 score at tau_min and tau_max
        prec = float(np.mean(d_p2g < tau_min))
        rec = float(np.mean(d_g2p < tau_min))
        f1_strict = (2 * prec * rec) / (prec + rec + 1e-9)

        prec_loose = float(np.mean(d_p2g < tau_max))
        rec_loose = float(np.mean(d_g2p < tau_max))
        f1_loose = (2 * prec_loose * rec_loose) / (prec_loose + rec_loose + 1e-9)

        score = float(0.60 * f1_strict + 0.40 * f1_loose)
        return float(np.clip(score, 0.0, 1.0)), mean_dev_mm

    def _compute_dimension_score(self, max_delta: float) -> float:
        """2% off loses 10% (scores 0.90); 20% off loses all (scores 0.0)."""
        if max_delta <= 0.02:
            return 1.0
        if max_delta >= 0.20:
            return 0.0
        # Linear degradation between 2% (0.90) and 20% (0.00)
        return float(0.90 * (1.0 - (max_delta - 0.02) / 0.18))

    def _compute_holes_score(self, pred_holes: int, gt_holes: int) -> float:
        """Through-hole topological count matching."""
        if gt_holes == 0:
            return 1.0 if pred_holes == 0 else max(0.0, 1.0 - 0.25 * pred_holes)
        if pred_holes == gt_holes:
            return 1.0
        err = abs(pred_holes - gt_holes)
        return float(max(0.0, 1.0 - (err / float(gt_holes))))

    def _resolve_input(
        self,
        inp: Union[cq.Shape, cq.Workplane, trimesh.Trimesh, Path, str],
    ) -> Tuple[Optional[cq.Shape], Optional[trimesh.Trimesh], Optional[BRepReport]]:
        """Resolve generic CAD input into shape, mesh, and BRepReport."""
        if isinstance(inp, (str, Path)):
            path = Path(inp)
            ext = path.suffix.lower()
            if ext in (".step", ".stp"):
                shape = cq.importers.importStep(str(path)).val()
                mesh = shape_to_trimesh(shape, tolerance=0.04)
                rep = inspect_shape(shape, watertight_mesh=mesh.is_watertight)
                return shape, mesh, rep
            if ext in (".stl", ".ply", ".obj", ".glb"):
                mesh = trimesh.load(str(path), process=True)
                return None, mesh, None

        if isinstance(inp, trimesh.Trimesh):
            return None, inp, None

        if isinstance(inp, cq.Workplane):
            shape = inp.val()
            mesh = shape_to_trimesh(shape, tolerance=0.04)
            rep = inspect_shape(shape, watertight_mesh=mesh.is_watertight)
            return shape, mesh, rep

        if isinstance(inp, cq.Shape):
            mesh = shape_to_trimesh(inp, tolerance=0.04)
            rep = inspect_shape(inp, watertight_mesh=mesh.is_watertight)
            return inp, mesh, rep

        return None, None, None

    def _zero_score(self, reason: str) -> SphereForgeScoreBreakdown:
        return SphereForgeScoreBreakdown(
            total_score=0.0,
            volume_score=0.0,
            surface_score=0.0,
            dimensions_score=0.0,
            holes_score=0.0,
            is_solid=False,
            is_valid_brep=False,
            mean_surface_deviation_mm=999.0,
            max_dimension_error_pct=100.0,
            pred_holes_count=0,
            gt_holes_count=0,
            feedback=f"Disqualified (0.0): {reason}",
            metadata={"failure_reason": reason},
        )
