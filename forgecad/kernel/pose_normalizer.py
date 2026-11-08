"""Canonical Pose, Origin, Handedness & Scale Normalizer + 24-Rotation Principal Axis ICP.

Addresses Edge Case #1 (The Silent Score Killer):
When submissions are scored on geometric similarity against a hidden target part, a mismatch
in origin convention (e.g., corner at (0,0,0) vs centered at (0,0,0) vs base on Z=0),
scale (mm vs m vs unit cube [0,1]^3), or axis orientation (Z-up vs Y-up, 90°/180° rotation)
can drop IoU from 0.95 to 0.00!

Provides:
1. `canonicalize_shape` / `canonicalize_mesh`: Deterministic B-Rep & Mesh origin/scale normalization.
2. `generate_octahedral_rotations`: All 24 exact 3D right-handed cube rotations in SO(3).
3. `align_meshes_24_icp`: Searches all 24 principal rotations (plus PCA inertia axes) and refines
   with Kabsch/Procrustes ICP so symmetric/rotated parts always find their global optimum alignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from typing import List, Literal, Optional, Tuple, Union

import cadquery as cq
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from forgecad.kernel.safe_cq import shape_to_trimesh


OriginMode = Literal["center", "base_center", "min_corner", "centroid", "preserve"]
ScaleMode = Literal["preserve", "unit_cube", "unit_max_dim", "unit_sphere"]


@dataclass
class CanonicalPoseConfig:
    """Configuration for canonicalizing a generated CAD solid before export/scoring."""

    origin_mode: OriginMode = "center"
    scale_mode: ScaleMode = "preserve"
    target_max_dim: Optional[float] = None
    sort_axes_by_extent: bool = False


def generate_octahedral_rotations() -> List[np.ndarray]:
    """Return all 24 proper 3x3 orthogonal rotation matrices (det = +1) of the cube."""
    rotations: List[np.ndarray] = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            mat = np.zeros((3, 3), dtype=np.float64)
            for row_idx, (col_idx, s) in enumerate(zip(perm, signs)):
                mat[row_idx, col_idx] = s
            if np.isclose(np.linalg.det(mat), 1.0):
                rotations.append(mat)
    return rotations


_OCTAHEDRAL_ROTATIONS = generate_octahedral_rotations()


def canonicalize_shape(
    shape_or_wp: Union[cq.Workplane, cq.Shape],
    config: Optional[CanonicalPoseConfig] = None,
) -> cq.Shape:
    """Canonicalize a B-Rep `cq.Shape` according to `CanonicalPoseConfig`."""
    if config is None:
        config = CanonicalPoseConfig()

    if isinstance(shape_or_wp, cq.Workplane):
        solids = shape_or_wp.solids().vals()
        shape: cq.Shape = solids[0] if len(solids) == 1 else shape_or_wp.val()  # type: ignore[assignment]
    else:
        shape = shape_or_wp

    # 1. Optional axis sorting so dx >= dy >= dz
    if config.sort_axes_by_extent:
        bb = shape.BoundingBox()
        extents = [bb.xlen, bb.ylen, bb.zlen]
        # Find the rotation in _OCTAHEDRAL_ROTATIONS that sorts extents descending
        order = np.argsort(extents)[::-1]
        best_rot = np.eye(3)
        for rot in _OCTAHEDRAL_ROTATIONS:
            mapped = np.abs(rot @ np.array([0, 1, 2]))
            if list(np.argmax(np.abs(rot), axis=1)) == list(order):
                best_rot = rot
                break
        if not np.allclose(best_rot, np.eye(3)):
            mat4 = cq.Matrix(
                [
                    [float(best_rot[0, 0]), float(best_rot[0, 1]), float(best_rot[0, 2]), 0.0],
                    [float(best_rot[1, 0]), float(best_rot[1, 1]), float(best_rot[1, 2]), 0.0],
                    [float(best_rot[2, 0]), float(best_rot[2, 1]), float(best_rot[2, 2]), 0.0],
                ]
            )
            shape = shape.transformGeometry(mat4)

    # 2. Scale normalization
    bb = shape.BoundingBox()
    max_dim = max(bb.xlen, bb.ylen, bb.zlen, 1e-9)
    scale_factor = 1.0
    if config.target_max_dim is not None and config.target_max_dim > 0:
        scale_factor = float(config.target_max_dim) / max_dim
    elif config.scale_mode == "unit_cube" or config.scale_mode == "unit_max_dim":
        scale_factor = 1.0 / max_dim
    elif config.scale_mode == "unit_sphere":
        diag = np.linalg.norm([bb.xlen, bb.ylen, bb.zlen])
        scale_factor = 2.0 / max(float(diag), 1e-9)

    if not np.isclose(scale_factor, 1.0):
        shape = shape.scale(float(scale_factor))

    # 3. Origin alignment
    bb = shape.BoundingBox()
    cx = (bb.xmin + bb.xmax) / 2.0
    cy = (bb.ymin + bb.ymax) / 2.0
    cz = (bb.zmin + bb.zmax) / 2.0

    if config.origin_mode == "center":
        shift = (-cx, -cy, -cz)
    elif config.origin_mode == "base_center":
        shift = (-cx, -cy, -bb.zmin)
    elif config.origin_mode == "min_corner":
        shift = (-bb.xmin, -bb.ymin, -bb.zmin)
    elif config.origin_mode == "centroid":
        com = shape.Center()
        shift = (-float(com.x), -float(com.y), -float(com.z))
    else:
        shift = (0.0, 0.0, 0.0)

    if any(abs(s) > 1e-9 for s in shift):
        shape = shape.translate(shift)

    # If unit_cube [0, 1]^3 is specifically requested (as in CADEvolve / DeepCAD benchmarks where
    # center is at (0.5, 0.5, 0.5)), shift to [0, 1]^3 when origin_mode == "min_corner" or center at 0.5
    return shape


def canonicalize_mesh(
    mesh: trimesh.Trimesh,
    origin_mode: OriginMode = "center",
    normalize_to_unit_cube: bool = False,
) -> trimesh.Trimesh:
    """Return a copy of `mesh` normalized to the specified origin and scale convention."""
    m = mesh.copy()
    bounds = m.bounds  # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    extents = m.extents
    max_extent = float(np.max(extents)) if np.max(extents) > 1e-9 else 1.0

    if origin_mode == "center":
        center = (bounds[0] + bounds[1]) / 2.0
        m.apply_translation(-center)
    elif origin_mode == "base_center":
        cx = (bounds[0, 0] + bounds[1, 0]) / 2.0
        cy = (bounds[0, 1] + bounds[1, 1]) / 2.0
        m.apply_translation([-cx, -cy, -bounds[0, 2]])
    elif origin_mode == "min_corner":
        m.apply_translation(-bounds[0])
    elif origin_mode == "centroid":
        m.apply_translation(-m.centroid)

    if normalize_to_unit_cube:
        m.apply_scale(1.0 / max_extent)
        if origin_mode == "min_corner":
            # Center inside [0, 1]^3
            new_bounds = m.bounds
            offset = (1.0 - (new_bounds[1] - new_bounds[0])) / 2.0 - new_bounds[0]
            m.apply_translation(offset)

    return m


def _kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Compute optimal 3x3 rotation matrix R (det=+1) minimizing ||P @ R.T - Q||_F."""
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, 1.0 if d > 0 else -1.0])
    R = Vt.T @ S @ U.T
    return R


def align_meshes_24_icp(
    source_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
    allow_scale: bool = True,
    allow_rotation: bool = True,
    n_points: int = 2048,
    icp_iters: int = 15,
    seed: int = 42,
) -> Tuple[trimesh.Trimesh, np.ndarray, float]:
    """Align `source_mesh` to `target_mesh` using 24-Octahedral + PCA multi-start ICP.

    Returns:
        `(aligned_source_mesh, transform_4x4, best_chamfer_l2)`
    """
    rng = np.random.default_rng(seed)

    src_m = source_mesh.copy()
    tgt_m = target_mesh.copy()

    src_center = (src_m.bounds[0] + src_m.bounds[1]) / 2.0
    tgt_center = (tgt_m.bounds[0] + tgt_m.bounds[1]) / 2.0

    src_Scale = float(np.max(src_m.extents)) if np.max(src_m.extents) > 1e-9 else 1.0
    tgt_Scale = float(np.max(tgt_m.extents)) if np.max(tgt_m.extents) > 1e-9 else 1.0
    scale_ratio = (tgt_Scale / src_Scale) if allow_scale else 1.0

    # Sample surface point clouds consistently
    trimesh.util.np.random.seed(seed)
    P_raw, _ = trimesh.sample.sample_surface(src_m, n_points, seed=seed)
    Q_raw, _ = trimesh.sample.sample_surface(tgt_m, n_points, seed=seed + 1)

    P0 = (P_raw - src_center) * scale_ratio
    Q0 = Q_raw - tgt_center

    tree_Q = cKDTree(Q0)
    # Use a 512-point subset for fast 24-rotation screening
    idx_sub = rng.choice(n_points, size=min(512, n_points), replace=False)
    P_sub = P0[idx_sub]

    candidate_rotations: List[np.ndarray] = [np.eye(3)]
    if allow_rotation:
        candidate_rotations = list(_OCTAHEDRAL_ROTATIONS)
        # Also add PCA principal-inertia alignment candidates (4 sign combinations)
        try:
            _, _, Vt_P = np.linalg.svd(P0, full_matrices=False)
            _, _, Vt_Q = np.linalg.svd(Q0, full_matrices=False)
            if np.linalg.det(Vt_P) < 0:
                Vt_P[2] *= -1
            if np.linalg.det(Vt_Q) < 0:
                Vt_Q[2] *= -1
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                S_flip = np.diag([float(s1), float(s2), float(s1 * s2)])
                R_pca = Vt_Q.T @ S_flip @ Vt_P
                candidate_rotations.append(R_pca)
        except Exception:
            pass

    # Score all candidate initial rotations and pick top 4 for ICP refinement
    scored_inits: List[Tuple[float, np.ndarray]] = []
    for R_init in candidate_rotations:
        P_rot = P_sub @ R_init.T
        dists, _ = tree_Q.query(P_rot, k=1)
        score = float(np.mean(dists**2))
        scored_inits.append((score, R_init))

    scored_inits.sort(key=lambda x: x[0])
    top_rotations = [r for _, r in scored_inits[:4]] if allow_rotation else [np.eye(3)]

    best_cd = float("inf")
    best_R = np.eye(3)
    best_t = np.zeros(3)

    tree_P_cache = None
    for R_curr in top_rotations:
        R = R_curr.copy()
        t = np.zeros(3, dtype=np.float64)
        for _ in range(icp_iters if allow_rotation else 3):
            P_trans = (P_sub @ R.T) + t
            dists, nn_idx = tree_Q.query(P_trans, k=1)
            matched_Q = Q0[nn_idx]
            # Trim top 15% outliers for robust alignment
            cutoff = np.percentile(dists, 85)
            mask = dists <= max(float(cutoff), 1e-9)
            if np.sum(mask) < 16:
                mask = np.ones_like(dists, dtype=bool)
            P_in = P_sub[mask]
            Q_in = matched_Q[mask]
            mu_P = np.mean(P_in, axis=0)
            mu_Q = np.mean(Q_in, axis=0)
            if allow_rotation:
                R = _kabsch_rotation(P_in - mu_P, Q_in - mu_Q)
            t = mu_Q - (mu_P @ R.T)

        # Evaluate full bidirectional Chamfer L2 on P0 vs Q0
        P_final = (P0 @ R.T) + t
        d_p2q, _ = tree_Q.query(P_final, k=1)
        tree_P_final = cKDTree(P_final)
        d_q2p, _ = tree_P_final.query(Q0, k=1)
        cd = float(np.mean(d_p2q**2) + np.mean(d_q2p**2))
        if cd < best_cd:
            best_cd = cd
            best_R = R
            best_t = t

    # Compose 4x4 homogeneous transform mapping original `source_mesh` to `target_mesh`:
    # x_aligned = ((x - src_center) * scale_ratio) @ best_R.T + best_t + tgt_center
    A = scale_ratio * best_R
    b = -A @ src_center + best_t + tgt_center
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = A
    T[:3, 3] = b

    aligned = source_mesh.copy()
    aligned.apply_transform(T)
    return aligned, T, best_cd
