"""Continuous Parameter Optimization Loop (`CADFit`-style Hybrid Discrete-Continuous Fitting).

Solves Edge Case #5 (VLM Dimensional Proportion Hallucination on Images & Meshes):
Once the VLM synthesizes a valid parametric CadQuery program with a `PARAMS = {...}` dictionary
(and optional `build(PARAMS)` function), this module tunes the continuous numeric parameters
using Derivative-Free Coordinate / Powell / Nelder-Mead search to maximize:
- Mode A (Image Target): 2D Silhouette IoU + Edge Chamfer alignment across the matched camera pose.
- Mode B (3D Mesh / Point-Cloud Target): 3D Volumetric IoU + Surface Chamfer Distance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cadquery as cq
import numpy as np
from scipy.optimize import minimize
import trimesh

from forgecad.eval.metrics import compute_geometric_similarity
from forgecad.kernel.safe_cq import ExecutionResult, execute_cad_script
from forgecad.vision.metrology import ImageMetrologyReport, analyze_input_image
from forgecad.vision.renderer import render_silhouette_and_edges, render_visual_diff


@dataclass
class OptimizationResult:
    """Result of continuous parameter tuning on a parametric CadQuery program."""

    success: bool
    initial_params: Dict[str, float]
    optimized_params: Dict[str, float]
    initial_score: float
    optimized_score: float
    num_evaluations: int
    elapsed_ms: float
    best_execution: Optional[ExecutionResult] = None
    best_camera_pose: Tuple[float, float] = (45.0, 35.264)
    history: List[Tuple[int, float, Dict[str, float]]] = field(default_factory=list)


# Keywords for integer count parameters that should NOT be continuously perturbed
_INTEGER_COUNT_KEYWORDS = ("count", "num", "teeth", "holes", "n_", "nx", "ny", "nz", "segments", "sides")


def _get_tunable_keys(
    params: Dict[str, float],
    tunable_keys: Optional[Sequence[str]] = None,
) -> List[str]:
    if tunable_keys is not None:
        return [k for k in tunable_keys if k in params]
    keys: List[str] = []
    for k, v in params.items():
        k_low = k.lower()
        if any(kw in k_low for kw in _INTEGER_COUNT_KEYWORDS):
            continue
        if isinstance(v, (int, float)) and abs(float(v)) > 1e-5:
            keys.append(k)
    return keys


def optimize_parameters_to_image(
    code: str,
    target_image_or_report: Union[str, np.ndarray, ImageMetrologyReport],
    tunable_keys: Optional[Sequence[str]] = None,
    max_evals: int = 32,
    bounds_scale: Tuple[float, float] = (0.45, 2.2),
    resolution: int = 192,
) -> OptimizationResult:
    """Tune `PARAMS` in `code` to maximize 2D Silhouette IoU & Edge alignment with `target_image`."""
    t0 = time.perf_counter()

    if isinstance(target_image_or_report, ImageMetrologyReport):
        metro = target_image_or_report
    else:
        metro = analyze_input_image(target_image_or_report, target_res=resolution)

    init_exec = execute_cad_script(code)
    if not init_exec.success or init_exec.mesh is None or not init_exec.params:
        return OptimizationResult(
            success=False,
            initial_params=init_exec.params if init_exec else {},
            optimized_params=init_exec.params if init_exec else {},
            initial_score=0.0,
            optimized_score=0.0,
            num_evaluations=1,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            best_execution=init_exec,
        )

    init_params = dict(init_exec.params)
    keys = _get_tunable_keys(init_params, tunable_keys)

    import cv2

    tgt_sil = cv2.resize(metro.silhouette_256, (resolution, resolution), interpolation=cv2.INTER_NEAREST)
    tgt_edges = cv2.resize(metro.edges_256, (resolution, resolution), interpolation=cv2.INTER_NEAREST)

    # Screen standard isometric / orthographic camera viewpoints to lock onto the target image's camera pose
    candidate_views = [
        (metro.estimated_camera_azim_deg, metro.estimated_camera_elev_deg),
        (45.0, 35.264),
        (-45.0, 35.264),
        (135.0, 35.264),
        (-135.0, 35.264),
        (-90.0, 0.0),
        (-90.0, 89.9),
        (0.0, 0.0),
    ]
    best_cam = candidate_views[0]
    best_cam_score = -1.0
    for az, el in candidate_views:
        r = render_silhouette_and_edges(init_exec.mesh, azim_deg=az, elev_deg=el, resolution=resolution)
        _, stats = render_visual_diff(tgt_sil, r["silhouette"], tgt_edges, r["edges"])
        sc = stats["silhouette_iou"] - 1.5 * stats["edge_chamfer_norm"]
        if sc > best_cam_score:
            best_cam_score = sc
            best_cam = (az, el)

    if not keys:
        return OptimizationResult(
            success=True,
            initial_params=init_params,
            optimized_params=init_params,
            initial_score=max(0.0, best_cam_score),
            optimized_score=max(0.0, best_cam_score),
            num_evaluations=1,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            best_execution=init_exec,
            best_camera_pose=best_cam,
        )

    # Note: Since `render_silhouette_and_edges(..., normalize_scale=True)` normalizes overall scale,
    # fixing the first scale parameter (if >1 keys) avoids scale-invariance redundancy and speeds up convergence!
    opt_keys = keys[1:] if len(keys) > 1 else keys
    x0 = np.array([init_params[k] for k in opt_keys], dtype=np.float64)
    low_b = x0 * bounds_scale[0]
    high_b = x0 * bounds_scale[1]

    eval_count = 0
    best_score = -1e9
    best_params = dict(init_params)
    best_exec = init_exec
    history: List[Tuple[int, float, Dict[str, float]]] = []

    def objective(x_vec: np.ndarray) -> float:
        nonlocal eval_count, best_score, best_params, best_exec
        eval_count += 1
        x_clipped = np.clip(x_vec, low_b, high_b)
        cand_params = dict(init_params)
        for k, val in zip(opt_keys, x_clipped):
            cand_params[k] = round(float(val), 4)

        res = execute_cad_script(code, override_params=cand_params, tolerance=0.08)
        if not res.success or res.mesh is None:
            return 10.0  # Penalty for invalid geometry

        rendered = render_silhouette_and_edges(
            res.mesh,
            azim_deg=best_cam[0],
            elev_deg=best_cam[1],
            resolution=resolution,
        )
        _, stats = render_visual_diff(tgt_sil, rendered["silhouette"], tgt_edges, rendered["edges"])
        # Combined 2D objective in [0, 1]
        score = 0.75 * stats["silhouette_iou"] + 0.25 * max(0.0, 1.0 - 4.0 * stats["edge_chamfer_norm"])
        history.append((eval_count, score, cand_params))
        if score > best_score:
            best_score = score
            best_params = cand_params
            best_exec = res
        return -score

    init_score_val = -objective(x0)

    if max_evals > 2:
        # Adaptive Compass / Coordinate Pattern Search across all parameters evenly
        curr_x = x0.copy()
        for step_frac in (0.22, 0.10, 0.04):
            if eval_count >= max_evals:
                break
            improved_in_pass = False
            for idx_k in range(len(opt_keys)):
                if eval_count >= max_evals:
                    break
                delta = max(abs(curr_x[idx_k]) * step_frac, 0.5)
                for sign in (1.0, -1.0):
                    if eval_count >= max_evals:
                        break
                    trial_x = curr_x.copy()
                    trial_x[idx_k] = np.clip(curr_x[idx_k] + sign * delta, low_b[idx_k], high_b[idx_k])
                    prev_best = best_score
                    objective(trial_x)
                    if best_score > prev_best + 1e-4:
                        curr_x = np.array([best_params[k] for k in opt_keys], dtype=np.float64)
                        improved_in_pass = True
                        break
            if not improved_in_pass and step_frac < 0.15:
                break

    # Re-tessellate best execution at high quality
    final_exec = execute_cad_script(code, override_params=best_params, tolerance=0.04)
    if not final_exec.success:
        final_exec = best_exec

    return OptimizationResult(
        success=True,
        initial_params=init_params,
        optimized_params=best_params,
        initial_score=float(init_score_val),
        optimized_score=float(best_score),
        num_evaluations=eval_count,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        best_execution=final_exec,
        best_camera_pose=best_cam,
        history=history,
    )


def optimize_parameters_to_mesh(
    code: str,
    target_mesh_or_shape: Union[trimesh.Trimesh, cq.Workplane, cq.Shape],
    tunable_keys: Optional[Sequence[str]] = None,
    max_evals: int = 30,
    bounds_scale: Tuple[float, float] = (0.35, 2.8),
) -> OptimizationResult:
    """Tune `PARAMS` in `code` directly against a 3D target mesh/point-cloud (`CADFit` 3D loop)."""
    t0 = time.perf_counter()
    init_exec = execute_cad_script(code)
    if not init_exec.success or init_exec.mesh is None or not init_exec.params:
        return OptimizationResult(
            success=False,
            initial_params=init_exec.params if init_exec else {},
            optimized_params=init_exec.params if init_exec else {},
            initial_score=0.0,
            optimized_score=0.0,
            num_evaluations=1,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            best_execution=init_exec,
        )

    init_params = dict(init_exec.params)
    keys = _get_tunable_keys(init_params, tunable_keys)
    if not keys:
        sim = compute_geometric_similarity(init_exec.mesh, target_mesh_or_shape, n_points=2048)
        return OptimizationResult(
            success=True,
            initial_params=init_params,
            optimized_params=init_params,
            initial_score=sim.overall_hackathon_score,
            optimized_score=sim.overall_hackathon_score,
            num_evaluations=1,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            best_execution=init_exec,
        )

    x0 = np.array([init_params[k] for k in keys], dtype=np.float64)
    low_b = x0 * bounds_scale[0]
    high_b = x0 * bounds_scale[1]

    eval_count = 0
    best_score = -1e9
    best_params = dict(init_params)
    best_exec = init_exec
    history: List[Tuple[int, float, Dict[str, float]]] = []

    from forgecad.eval.metrics import compute_chamfer_and_fscore, compute_volumetric_iou
    from forgecad.kernel.safe_cq import shape_to_trimesh

    tgt_mesh = (
        target_mesh_or_shape
        if isinstance(target_mesh_or_shape, trimesh.Trimesh)
        else shape_to_trimesh(target_mesh_or_shape)
    )
    tgt_extents = np.asarray(tgt_mesh.extents, dtype=np.float64)

    def objective_3d(x_vec: np.ndarray) -> float:
        nonlocal eval_count, best_score, best_params, best_exec
        eval_count += 1
        x_clipped = np.clip(x_vec, low_b, high_b)
        cand_params = dict(init_params)
        for k, val in zip(keys, x_clipped):
            cand_params[k] = round(float(val), 4)

        res = execute_cad_script(code, override_params=cand_params, tolerance=0.08)
        if not res.success or res.mesh is None:
            return 100.0

        iou_raw = compute_volumetric_iou(res.mesh, tgt_mesh)
        ext_err = float(
            np.mean(np.abs(np.asarray(res.mesh.extents) - tgt_extents) / np.maximum(tgt_extents, 1e-6))
        )
        bbox_score = float(np.exp(-2.5 * ext_err))
        surf = compute_chamfer_and_fscore(res.mesh, tgt_mesh, n_points=1024, normalize_by_target_extent=True)
        cd_score = float(np.exp(-surf["chamfer_l2_x1000"] / 15.0))

        score = 100.0 * (0.50 * iou_raw + 0.30 * bbox_score + 0.20 * cd_score)
        history.append((eval_count, score, cand_params))
        if score > best_score:
            best_score = score
            best_params = cand_params
            best_exec = res
        return -score

    init_score_val = -objective_3d(x0)
    curr_x = x0.copy()

    # Step 1: Finite-Difference Bounding-Box Jacobian Jump!
    # Probe each parameter by +10%; if a parameter linearly controls a single bounding-box axis (dx, dy, or dz),
    # solve directly for the exact target bounding-box extent in 1 step!
    init_extents = np.asarray(init_exec.mesh.extents, dtype=np.float64)
    jumped_x = curr_x.copy()
    has_jump = False
    for idx_k, k in enumerate(keys):
        if eval_count >= max_evals - 2:
            break
        probe_x = curr_x.copy()
        dp = max(abs(curr_x[idx_k]) * 0.10, 0.5)
        probe_x[idx_k] = np.clip(curr_x[idx_k] + dp, low_b[idx_k], high_b[idx_k])
        probe_dict = { kk: round(float(vv), 4) for kk, vv in zip(keys, probe_x) }
        res_p = execute_cad_script(code, override_params=probe_dict, tolerance=0.08)
        eval_count += 1
        if res_p.success and res_p.mesh is not None:
            d_ext = np.asarray(res_p.mesh.extents, dtype=np.float64) - init_extents
            deriv = d_ext / dp  # d(dx, dy, dz) / d(param_k)
            max_axis = int(np.argmax(np.abs(deriv)))
            if abs(deriv[max_axis]) > 0.4:
                # Parameter directly controls `max_axis` extent!
                needed_delta = (tgt_extents[max_axis] - init_extents[max_axis]) / deriv[max_axis]
                jumped_x[idx_k] = np.clip(curr_x[idx_k] + needed_delta, low_b[idx_k], high_b[idx_k])
                has_jump = True

    if has_jump and eval_count < max_evals:
        objective_3d(jumped_x)
        curr_x = np.array([best_params[k] for k in keys], dtype=np.float64)

    # Step 2: Adaptive Compass / Coordinate Pattern Search for remaining evaluations
    for step_frac in (0.18, 0.07, 0.02):
        if eval_count >= max_evals or best_score >= 99.5:
            break
        for idx_k in range(len(keys)):
            if eval_count >= max_evals or best_score >= 99.5:
                break
            delta = max(abs(curr_x[idx_k]) * step_frac, 0.25)
            for sign in (1.0, -1.0):
                if eval_count >= max_evals:
                    break
                trial_x = curr_x.copy()
                trial_x[idx_k] = np.clip(curr_x[idx_k] + sign * delta, low_b[idx_k], high_b[idx_k])
                prev_best = best_score
                objective_3d(trial_x)
                if best_score > prev_best + 1e-3:
                    curr_x = np.array([best_params[k] for k in keys], dtype=np.float64)
                    break

    final_exec = execute_cad_script(code, override_params=best_params, tolerance=0.04)
    if not final_exec.success:
        final_exec = best_exec

    return OptimizationResult(
        success=True,
        initial_params=init_params,
        optimized_params=best_params,
        initial_score=float(init_score_val),
        optimized_score=float(best_score),
        num_evaluations=eval_count,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        best_execution=final_exec,
        history=history,
    )
