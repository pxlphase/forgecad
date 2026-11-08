"""Hidden-Target Geometric Similarity Evaluator (IoU, Chamfer Distance, Hausdorff, F-Score, GMS).

Implements the exact evaluation metrics used across 2025-2026 CAD benchmarks
(`CADEvolve`, `CADENA`, `BenchCAD`, `Text2CAD-Bench`) and Agentic CAD Hackathons:
1. Volumetric IoU (%): Computed via exact 3D CSG boolean intersection/union (`manifold3d` / B-Rep)
   with high-resolution voxel grid fallback.
2. Bidirectional Chamfer Distance (CD x 10^3): Evaluated on N=8,192 uniformly sampled surface points.
3. Hausdorff Distance (HD) & F-Score @ tau (tau = 0.01 and 0.02 on unit-normalized [0,1]^3).
4. Three Simultaneous Alignment Regimes:
   - `raw`: Direct world-coordinate comparison (tests exact origin, orientation, and scale).
   - `normalized`: Centered at origin and scaled to unit cube [0,1]^3 (tests orientation + proportions).
   - `icp_24`: 24-Octahedral + PCA multi-start ICP alignment (tests intrinsic 3D shape similarity).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

import cadquery as cq
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from forgecad.kernel.pose_normalizer import align_meshes_24_icp, canonicalize_mesh
from forgecad.kernel.safe_cq import shape_to_trimesh


@dataclass
class RegimeMetrics:
    """Geometric similarity metrics under a specific coordinate alignment regime."""

    regime: str  # "raw", "normalized", "icp_24"
    volumetric_iou: float  # [0.0, 1.0]
    chamfer_l2_x1000: float  # CD_L2 * 1000 (lower is better; 0.0 is identical)
    chamfer_l1: float  # Mean L1 bidirectional distance
    hausdorff: float  # Max bidirectional surface distance
    fscore_1pct: float  # F1 score at tau = 1% of bounding box diagonal [0.0, 1.0]
    fscore_2pct: float  # F1 score at tau = 2% of bounding box diagonal [0.0, 1.0]
    normal_consistency: float  # Mean absolute dot product of nearest surface normals [0.0, 1.0]
    gms_score: float  # Combined Geometric Mesh Similarity [0.0, 100.0]


@dataclass
class SimilarityReport:
    """Full comparison report between a generated CAD model and a hidden target part."""

    raw: RegimeMetrics
    normalized: RegimeMetrics
    icp_24: RegimeMetrics
    volume_ratio: float
    bbox_scale_ratio: float
    overall_hackathon_score: float  # Weighted [0, 100] leaderboard score
    pose_warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary_str(self) -> str:
        warn = f"\n  [!] POSE/SCALE ALERT: {self.pose_warning}" if self.pose_warning else ""
        return (
            f"Hackathon Similarity Score: {self.overall_hackathon_score:.2f} / 100.0\n"
            f"  [ICP-24 Shape Match] IoU={self.icp_24.volumetric_iou*100:.1f}% | "
            f"CD(x10^3)={self.icp_24.chamfer_l2_x1000:.3f} | F1@2%={self.icp_24.fscore_2pct*100:.1f}% | "
            f"GMS={self.icp_24.gms_score:.1f}\n"
            f"  [Unit-Normalized]    IoU={self.normalized.volumetric_iou*100:.1f}% | "
            f"CD(x10^3)={self.normalized.chamfer_l2_x1000:.3f} | F1@2%={self.normalized.fscore_2pct*100:.1f}%\n"
            f"  [Raw World Coords]   IoU={self.raw.volumetric_iou*100:.1f}% | "
            f"CD(x10^3)={self.raw.chamfer_l2_x1000:.3f} | ScaleRatio={self.bbox_scale_ratio:.3f}"
            f"{warn}"
        )


def compute_volumetric_iou(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    grid_res: int = 48,
) -> float:
    """Compute Volumetric IoU in [0.0, 1.0] using exact `manifold3d` boolean CSG with occupancy grid fallback."""
    # Quick bounding box disjoint check
    b_a = mesh_a.bounds
    b_b = mesh_b.bounds
    overlap_min = np.maximum(b_a[0], b_b[0])
    overlap_max = np.minimum(b_a[1], b_b[1])
    if np.any(overlap_max <= overlap_min):
        return 0.0

    # 1. Try exact CSG boolean intersection via manifold3d (fast and exact for watertight meshes)
    try:
        import manifold3d

        m1 = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(mesh_a.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh_a.faces, dtype=np.uint32),
            )
        )
        m2 = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(mesh_b.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh_b.faces, dtype=np.uint32),
            )
        )
        vol1 = float(m1.volume())
        vol2 = float(m2.volume())
        if vol1 > 1e-9 and vol2 > 1e-9:
            inter = m1 ^ m2  # Boolean intersection in manifold3d
            vol_inter = max(0.0, float(inter.volume()))
            vol_union = vol1 + vol2 - vol_inter
            if vol_union > 1e-9:
                return float(np.clip(vol_inter / vol_union, 0.0, 1.0))
    except Exception:
        pass

    # 2. Fallback: Voxel / Signed-Distance Grid Occupancy IoU
    try:
        joint_min = np.minimum(b_a[0], b_b[0])
        joint_max = np.maximum(b_a[1], b_b[1])
        span = np.maximum(joint_max - joint_min, 1e-6)
        pitch = float(np.max(span)) / float(grid_res)

        vox_a = mesh_a.voxelized(pitch=pitch).fill()
        vox_b = mesh_b.voxelized(pitch=pitch).fill()

        # Sample grid points across the joint bounding box
        xs = np.linspace(joint_min[0] + pitch * 0.5, joint_max[0] - pitch * 0.5, grid_res)
        ys = np.linspace(joint_min[1] + pitch * 0.5, joint_max[1] - pitch * 0.5, grid_res)
        zs = np.linspace(joint_min[2] + pitch * 0.5, joint_max[2] - pitch * 0.5, grid_res)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        in_a = vox_a.is_filled(pts)
        in_b = vox_b.is_filled(pts)
        inter_count = int(np.sum(in_a & in_b))
        union_count = int(np.sum(in_a | in_b))
        if union_count == 0:
            return 0.0
        return float(inter_count / union_count)
    except Exception:
        return 0.0


def compute_chamfer_and_fscore(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    n_points: int = 8192,
    normalize_by_target_extent: bool = True,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute Bidirectional Chamfer Distance (L2 x 10^3 and L1), Hausdorff, F-Scores, and Normal Consistency."""
    pts_a, face_idx_a = trimesh.sample.sample_surface(mesh_a, n_points, seed=seed)
    pts_b, face_idx_b = trimesh.sample.sample_surface(mesh_b, n_points, seed=seed + 1)

    normals_a = mesh_a.face_normals[face_idx_a]
    normals_b = mesh_b.face_normals[face_idx_b]

    scale = float(np.max(mesh_b.extents)) if (normalize_by_target_extent and np.max(mesh_b.extents) > 1e-9) else 1.0
    P = pts_a / scale
    Q = pts_b / scale

    tree_P = cKDTree(P)
    tree_Q = cKDTree(Q)

    d_p2q, idx_p2q = tree_Q.query(P, k=1)
    d_q2p, idx_q2p = tree_P.query(Q, k=1)

    # Bidirectional squared L2 Chamfer distance (standard CADEvolve / DeepCAD definition, scaled by 10^3)
    cd_l2 = float(np.mean(d_p2q**2) + np.mean(d_q2p**2))
    cd_l2_x1000 = cd_l2 * 1000.0

    # Bidirectional L1 Chamfer distance
    cd_l1 = float(0.5 * (np.mean(d_p2q) + np.mean(d_q2p)))

    # Hausdorff distance
    hausdorff = float(max(np.max(d_p2q), np.max(d_q2p)))

    # F-Score @ tau (1% and 2% of unit scale)
    fscores = {}
    for tau, key in ((0.01, "fscore_1pct"), (0.02, "fscore_2pct")):
        prec = float(np.mean(d_p2q < tau))
        rec = float(np.mean(d_q2p < tau))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
        fscores[key] = f1

    # Normal consistency: average |n_p . n_q| for nearest neighbors in both directions
    nc_p2q = float(np.mean(np.abs(np.sum(normals_a * normals_b[idx_p2q], axis=1))))
    nc_q2p = float(np.mean(np.abs(np.sum(normals_b * normals_a[idx_q2p], axis=1))))
    normal_consistency = 0.5 * (nc_p2q + nc_q2p)

    return {
        "chamfer_l2_x1000": cd_l2_x1000,
        "chamfer_l1": cd_l1,
        "hausdorff": hausdorff,
        "fscore_1pct": fscores["fscore_1pct"],
        "fscore_2pct": fscores["fscore_2pct"],
        "normal_consistency": normal_consistency,
    }


def _evaluate_regime(
    regime_name: str,
    mesh_pred: trimesh.Trimesh,
    mesh_gt: trimesh.Trimesh,
    n_points: int = 8192,
) -> RegimeMetrics:
    iou = compute_volumetric_iou(mesh_pred, mesh_gt)
    surf = compute_chamfer_and_fscore(
        mesh_pred, mesh_gt, n_points=n_points, normalize_by_target_extent=True
    )
    # GMS (Geometric Mesh Similarity) in [0, 100]: blends Volumetric IoU, F1@2%, and Normal Consistency
    cd_score = float(np.exp(-surf["chamfer_l2_x1000"] / 15.0))
    gms = 100.0 * (
        0.45 * iou
        + 0.30 * surf["fscore_2pct"]
        + 0.15 * cd_score
        + 0.10 * surf["normal_consistency"]
    )
    return RegimeMetrics(
        regime=regime_name,
        volumetric_iou=iou,
        chamfer_l2_x1000=surf["chamfer_l2_x1000"],
        chamfer_l1=surf["chamfer_l1"],
        hausdorff=surf["hausdorff"],
        fscore_1pct=surf["fscore_1pct"],
        fscore_2pct=surf["fscore_2pct"],
        normal_consistency=surf["normal_consistency"],
        gms_score=float(np.clip(gms, 0.0, 100.0)),
    )


def _to_trimesh(obj: Union[trimesh.Trimesh, cq.Workplane, cq.Shape]) -> trimesh.Trimesh:
    if isinstance(obj, trimesh.Trimesh):
        return obj
    return shape_to_trimesh(obj)


def compute_geometric_similarity(
    pred: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
    target: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
    n_points: int = 8192,
) -> SimilarityReport:
    """Compute a complete multi-regime `SimilarityReport` between `pred` and `target`."""
    mesh_pred = _to_trimesh(pred)
    mesh_gt = _to_trimesh(target)

    # 1. Raw unaligned regime
    raw_metrics = _evaluate_regime("raw", mesh_pred, mesh_gt, n_points=n_points)

    # 2. Unit-cube centered regime ([0, 1]^3 centered at origin)
    norm_pred = canonicalize_mesh(mesh_pred, origin_mode="center", normalize_to_unit_cube=True)
    norm_gt = canonicalize_mesh(mesh_gt, origin_mode="center", normalize_to_unit_cube=True)
    norm_metrics = _evaluate_regime("normalized", norm_pred, norm_gt, n_points=n_points)

    # 3. 24-Rotation + ICP aligned regime
    aligned_pred, _, _ = align_meshes_24_icp(
        norm_pred, norm_gt, allow_scale=True, allow_rotation=True, n_points=min(2048, n_points)
    )
    icp_metrics = _evaluate_regime("icp_24", aligned_pred, norm_gt, n_points=n_points)

    vol_gt = max(float(abs(mesh_gt.volume)), 1e-9)
    vol_pred = max(float(abs(mesh_pred.volume)), 1e-9)
    vol_ratio = vol_pred / vol_gt

    ext_gt = max(float(np.max(mesh_gt.extents)), 1e-9)
    ext_pred = max(float(np.max(mesh_pred.extents)), 1e-9)
    scale_ratio = ext_pred / ext_gt

    pose_warning: Optional[str] = None
    if icp_metrics.volumetric_iou - norm_metrics.volumetric_iou > 0.15:
        pose_warning = (
            f"Orientation mismatch detected! Intrinsic shape IoU is {icp_metrics.volumetric_iou*100:.1f}%, "
            f"but unrotated IoU is {norm_metrics.volumetric_iou*100:.1f}%. Check principal axis orientation (Z-up vs Y-up)."
        )
    elif norm_metrics.volumetric_iou - raw_metrics.volumetric_iou > 0.15:
        pose_warning = (
            f"Origin or scale offset detected! Normalized IoU is {norm_metrics.volumetric_iou*100:.1f}%, "
            f"but raw world-coord IoU is {raw_metrics.volumetric_iou*100:.1f}% (scale_ratio={scale_ratio:.2f})."
        )

    # Overall leaderboard score blends intrinsic 3D reconstruction (ICP-24) and canonical normalized pose
    overall = 0.60 * icp_metrics.gms_score + 0.40 * norm_metrics.gms_score

    return SimilarityReport(
        raw=raw_metrics,
        normalized=norm_metrics,
        icp_24=icp_metrics,
        volume_ratio=vol_ratio,
        bbox_scale_ratio=scale_ratio,
        overall_hackathon_score=float(np.clip(overall, 0.0, 100.0)),
        pose_warning=pose_warning,
    )
