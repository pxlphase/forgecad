"""Engineering Audit Report Engine (Markdown + JSON) & Self-Contained HTML Benchmark Dashboard.

Generates:
1. Per-Part Engineering Audit Reports (`<part_name>_report.md` and `<part_name>_report.json`):
   - Executive Summary Banner
   - 6-Sub-Agent Execution Telemetry Table
   - Structured CSG Feature Decomposition Plan
   - OpenCascade B-Rep Topology Audit (including Cylindrical Hole diameter, axial depth, axis, and Through/Blind classification)
   - Executable `CADTests` B-Rep Unit Test Table
   - Multi-Regime Hidden-Target Geometric Similarity Table (`Raw World`, `Normalized Pose`, `24-Rot + PCA ICP`)
   - Final Parameterized `CadQuery` Python Script
2. Benchmark HTML Dashboard (`benchmark_dashboard.html`):
   - Self-contained dark-mode industrial engineering UI with KPI cards and interactive task filtering/sorting.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from forgecad.agent.subagents import CSGFeaturePlan, MultiAgentTelemetry
from forgecad.eval.cad_tests import CADTestSuiteResult
from forgecad.eval.metrics import RegimeMetrics, SimilarityReport
from forgecad.kernel.inspector import BRepReport, HoleInfo
from forgecad.vision.param_optimizer import OptimizationResult


def _estimate_hole_depth_and_status(
    hole: HoleInfo,
    brep: BRepReport,
) -> Tuple[float, str]:
    """Compute axial depth (mm) and Through vs Blind/Counterbore status for a detected `HoleInfo`."""
    # Check if explicit attributes exist first
    explicit_depth = getattr(hole, "depth", None)
    explicit_through = getattr(hole, "is_through", None)

    ax = hole.axis
    ax_norm = math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2) or 1.0
    ux, uy, uz = abs(ax[0]) / ax_norm, abs(ax[1]) / ax_norm, abs(ax[2]) / ax_norm

    # Part bounding box span along the hole's axis
    bx, by, bz = brep.bbox_size
    part_axial_span = ux * bx + uy * by + uz * bz

    # 1. Estimate depth from matching cylindrical faces' bounding boxes or cylindrical lateral area A = pi * D * h
    area_depth = (
        float(hole.area) / (math.pi * max(float(hole.diameter), 1e-6))
        if hole.diameter > 1e-6
        else 0.0
    )

    face_map = {f.face_id: f for f in brep.faces}
    matched_faces = [face_map[fid] for fid in hole.face_ids if fid in face_map]
    bbox_depth = 0.0
    if matched_faces:
        mins = [
            ux * f.bbox_min[0] + uy * f.bbox_min[1] + uz * f.bbox_min[2]
            for f in matched_faces
        ]
        maxs = [
            ux * f.bbox_max[0] + uy * f.bbox_max[1] + uz * f.bbox_max[2]
            for f in matched_faces
        ]
        bbox_depth = max(0.0, max(maxs) - min(mins))

    if explicit_depth is not None and float(explicit_depth) > 0:
        depth_mm = float(explicit_depth)
    elif bbox_depth > 1e-3:
        depth_mm = bbox_depth
    else:
        depth_mm = area_depth

    if explicit_through is not None:
        status = "Through" if bool(explicit_through) else "Blind / Counterbore"
    else:
        # Check if another coaxial hole with different diameter exists (stepped counterbore)
        is_coaxial_stepped = False
        for other in brep.cylindrical_holes:
            if other.hole_id == hole.hole_id:
                continue
            dot = abs(
                hole.axis[0] * other.axis[0]
                + hole.axis[1] * other.axis[1]
                + hole.axis[2] * other.axis[2]
            )
            if dot > 0.98:
                dx = other.center[0] - hole.center[0]
                dy = other.center[1] - hole.center[1]
                dz = other.center[2] - hole.center[2]
                proj = dx * hole.axis[0] + dy * hole.axis[1] + dz * hole.axis[2]
                perp = math.sqrt(
                    max(0.0, (dx - proj * hole.axis[0]) ** 2 + (dy - proj * hole.axis[1]) ** 2 + (dz - proj * hole.axis[2]) ** 2)
                )
                if perp < 0.5 and abs(other.diameter - hole.diameter) > 0.5:
                    is_coaxial_stepped = True
                    break

        if part_axial_span > 1e-6 and depth_mm >= 0.82 * part_axial_span:
            status = "Through"
        elif is_coaxial_stepped:
            status = "Through (Stepped)" if depth_mm >= 0.55 * part_axial_span else "Blind (Counterbore)"
        elif part_axial_span > 1e-6 and depth_mm >= min(bx, by, bz) * 0.90:
            # Through a local wall/flange thickness (e.g. L-bracket leg or flange)
            status = "Through (Local Wall)"
        else:
            status = "Blind"

    return round(float(depth_mm), 2), status


def generate_part_audit_report(
    part_name: str,
    prompt: str,
    output_dir: Union[str, Path],
    brep_report: Optional[BRepReport],
    cad_tests: Optional[CADTestSuiteResult],
    telemetry: Optional[MultiAgentTelemetry] = None,
    opt_result: Optional[OptimizationResult] = None,
    similarity: Optional[SimilarityReport] = None,
    selected_source: str = "unknown",
    code: str = "",
    total_time_ms: float = 0.0,
    internal_confidence_score: Optional[float] = None,
) -> Tuple[Path, Path]:
    """Generate a comprehensive Markdown and JSON engineering audit report for a synthesized CAD part.

    Writes:
        - `<output_dir>/<part_name>_report.md`
        - `<output_dir>/<part_name>_report.json`
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_path = out_dir / f"{part_name}_report.md"
    json_path = out_dir / f"{part_name}_report.json"

    # Compute confidence score if not explicitly passed
    if internal_confidence_score is None:
        if telemetry is not None:
            for tr in telemetry.traces:
                if "winner_internal_score" in tr.metrics and tr.metrics["winner_internal_score"] is not None:
                    internal_confidence_score = float(tr.metrics["winner_internal_score"])
                    break
        if internal_confidence_score is None:
            internal_confidence_score = (cad_tests.pass_rate * 100.0) if cad_tests is not None else 0.0

    is_valid = bool(brep_report.is_valid_brep and brep_report.is_watertight) if brep_report else False
    tests_pass_str = (
        f"{cad_tests.num_passed}/{cad_tests.num_total} ({cad_tests.pass_rate * 100.0:.1f}%)"
        if cad_tests is not None
        else "N/A"
    )
    overall_status = (
        "VERIFIED PASS"
        if (is_valid and (cad_tests is None or cad_tests.passed_all))
        else ("COMPILE WARNING" if is_valid else "FAILED")
    )
    hack_score_str = (
        f"{similarity.overall_hackathon_score:.2f} / 100.0"
        if similarity is not None
        else "N/A (No Hidden Target Provided)"
    )

    lines: List[str] = [
        f"# ForgeCAD Engineering Audit Report: `{part_name}`",
        "",
        "## 1. Executive Summary Banner",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Part Identifier** | `{part_name}` |",
        f"| **Input Specification Prompt** | {prompt if prompt.strip() else '*(Image-Only Reconstruction)*'} |",
        f"| **Verification Status** | **{overall_status}** |",
        f"| **Selected Backend / Template** | `{selected_source}` |",
        f"| **Internal Self-Verification Confidence** | **{internal_confidence_score:.1f}%** (`CADTests`: {tests_pass_str}) |",
        f"| **Hackathon Similarity Score** | **{hack_score_str}** |",
        f"| **Total Pipeline Execution Time** | `{total_time_ms:.1f} ms` |",
        "",
    ]

    # Section 2: Sub-Agent Execution Telemetry Table
    lines.extend(
        [
            "## 2. Sub-Agent Execution Telemetry Table",
            "",
            "| Agent | Role | Status | Time (ms) | Summary |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
    )
    if telemetry is not None and telemetry.traces:
        for tr in telemetry.traces:
            lines.append(
                f"| `{tr.agent_name}` | {tr.role} | `{tr.status.upper()}` | {tr.duration_ms:.1f} | {tr.summary} |"
            )
    else:
        lines.append(
            f"| `ForgeCADOrchestrator` | End-to-End Multimodal CAD Pipeline | `SUCCESS` | {total_time_ms:.1f} | Selected `{selected_source}` |"
        )
    lines.append("")

    # Section 3: CSG Feature Decomposition Plan
    csg_plan: CSGFeaturePlan = telemetry.csg_plan if telemetry is not None else CSGFeaturePlan()
    add_str = ", ".join(csg_plan.additive_features) if csg_plan.additive_features else "None (Single Base Solid)"
    sub_str = ", ".join(csg_plan.subtractive_features) if csg_plan.subtractive_features else "None"
    pat_str = ", ".join(csg_plan.patterns) if csg_plan.patterns else "None"
    fin_str = ", ".join(csg_plan.finishing_ops) if csg_plan.finishing_ops else "Sharp analytical edges"
    std_str = (
        "; ".join(csg_plan.engineering_standards_applied)
        if csg_plan.engineering_standards_applied
        else "Direct metric specification (mm)"
    )

    lines.extend(
        [
            "## 3. CSG Feature Decomposition Plan",
            "",
            "| CSG Stage / Attribute | Specification |",
            "| :--- | :--- |",
            f"| **Part Family** | `{csg_plan.part_family}` |",
            f"| **Coordinate Datum** | {csg_plan.coordinate_datum} |",
            f"| **Primary Stock** | {csg_plan.primary_stock} |",
            f"| **Additive** | {add_str} |",
            f"| **Subtractive** | {sub_str} |",
            f"| **Patterns** | {pat_str} |",
            f"| **Finishing** | {fin_str} |",
            f"| **Standards** | {std_str} |",
            "",
        ]
    )

    # Section 4: Exact OpenCascade B-Rep Topology Audit
    lines.extend(
        [
            "## 4. Exact OpenCascade B-Rep Topology Audit",
            "",
        ]
    )
    hole_rows_json: List[Dict[str, Any]] = []
    if brep_report is not None:
        bx, by, bz = brep_report.bbox_size
        bmin = brep_report.bbox_min
        bmax = brep_report.bbox_max
        com = brep_report.center_of_mass
        face_counts_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(brep_report.face_type_counts.items()))
        edge_counts_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(brep_report.edge_type_counts.items()))

        lines.extend(
            [
                "| B-Rep Property | Measured Value |",
                "| :--- | :--- |",
                f"| **Valid B-Rep (`BRepCheck_Analyzer`)** | `{brep_report.is_valid_brep}` |",
                f"| **Watertight Manifold** | `{brep_report.is_watertight}` |",
                f"| **Solids** | `{brep_report.num_solids}` (Shells: `{brep_report.num_shells}`, Faces: `{brep_report.num_faces}`, Edges: `{brep_report.num_edges}`, Vertices: `{brep_report.num_vertices}`, Euler $\\chi$: `{brep_report.euler_characteristic}`) |",
                f"| **Volume mm^3** | `{brep_report.volume:.3f} mm^3` |",
                f"| **Surface Area mm^2** | `{brep_report.surface_area:.3f} mm^2` |",
                f"| **Bounding Box** | Size `({bx:.2f}, {by:.2f}, {bz:.2f}) mm` — Min `({bmin[0]:.2f}, {bmin[1]:.2f}, {bmin[2]:.2f})` to Max `({bmax[0]:.2f}, {bmax[1]:.2f}, {bmax[2]:.2f})` |",
                f"| **Center of Mass** | `({com[0]:.3f}, {com[1]:.3f}, {com[2]:.3f}) mm` (Symmetry X/Y/Z: `{brep_report.symmetry_xyz}`) |",
                f"| **Face Counts by Surface Type** | {face_counts_str} |",
                f"| **Edge Counts by Curve Type** | {edge_counts_str} |",
                "",
                "### Detected Cylindrical Holes",
                "",
            ]
        )

        if brep_report.cylindrical_holes:
            lines.extend(
                [
                    "| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
                ]
            )
            for h in brep_report.cylindrical_holes:
                depth_mm, hole_status = _estimate_hole_depth_and_status(h, brep_report)
                ax_s = f"({h.axis[0]:.2f}, {h.axis[1]:.2f}, {h.axis[2]:.2f})"
                ct_s = f"({h.center[0]:.2f}, {h.center[1]:.2f}, {h.center[2]:.2f})"
                fids_s = ", ".join(h.face_ids)
                lines.append(
                    f"| `{h.hole_id}` | `{h.diameter:.2f}` | `{depth_mm:.2f}` | `{ax_s}` | `{ct_s}` | **{hole_status}** | `{fids_s}` |"
                )
                hole_rows_json.append(
                    {
                        "hole_id": h.hole_id,
                        "diameter_mm": round(h.diameter, 3),
                        "radius_mm": round(h.radius, 3),
                        "depth_mm": depth_mm,
                        "axis": list(h.axis),
                        "center": list(h.center),
                        "status": hole_status,
                        "area_mm2": round(h.area, 3),
                        "face_ids": h.face_ids,
                    }
                )
        else:
            lines.append("*No internal cylindrical holes detected in B-Rep solid.*")
        lines.append("")
    else:
        lines.extend(["*B-Rep report unavailable (candidate failed to compile).* ", ""])

    if opt_result is not None:
        lines.extend(
            [
                "### Continuous Parameter Optimization (`CADFit`)",
                "",
                f"- **Evaluations:** `{opt_result.num_evaluations}` (`{opt_result.elapsed_ms:.1f} ms`)",
                f"- **Objective Score:** `{opt_result.initial_score:.4f}` $\\rightarrow$ `{opt_result.optimized_score:.4f}`",
                f"- **Optimized Parameters:** `{json.dumps(opt_result.optimized_params)}`",
                "",
            ]
        )

    # Section 5: Executable CADTests Unit Test Table
    lines.extend(
        [
            "## 5. Executable `CADTests` Unit Test Table",
            "",
            "| Test Name | Severity | Expected | Actual | Pass/Fail |",
            "| :--- | :---: | :--- | :--- | :---: |",
        ]
    )
    if cad_tests is not None and cad_tests.tests:
        for t in cad_tests.tests:
            pf = "PASS" if t.passed else "FAIL"
            lines.append(
                f"| `{t.name}` | `{t.severity.upper()}` | {t.expected} | {t.actual} | **{pf}** |"
            )
    else:
        lines.append("| `cad_tests_suite` | `INFO` | Valid B-Rep assertions | No tests executed | `N/A` |")
    lines.append("")

    # Section 6: Multi-Regime Hidden-Target Geometric Similarity Table
    lines.extend(
        [
            "## 6. Multi-Regime Hidden-Target Geometric Similarity Table",
            "",
        ]
    )
    if similarity is not None:
        lines.extend(
            [
                "| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        regime_rows: List[Tuple[str, RegimeMetrics]] = [
            ("Raw World", similarity.raw),
            ("Normalized Pose", similarity.normalized),
            ("24-Rot + PCA ICP", similarity.icp_24),
        ]
        for label, rm in regime_rows:
            lines.append(
                f"| **{label}** (`{rm.regime}`) | `{rm.volumetric_iou * 100.0:.2f}%` | `{rm.chamfer_l2_x1000:.3f}` | "
                f"`{rm.hausdorff:.4f}` | `{rm.fscore_1pct * 100.0:.2f}%` | `{rm.fscore_2pct * 100.0:.2f}%` | "
                f"`{rm.normal_consistency * 100.0:.2f}%` | **{rm.gms_score:.2f}** |"
            )
        lines.extend(
            [
                "",
                f"- **Volume Ratio (`V_pred / V_gt`):** `{similarity.volume_ratio:.4f}`",
                f"- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `{similarity.bbox_scale_ratio:.4f}`",
                f"- **Overall Hackathon Leaderboard Score:** **{similarity.overall_hackathon_score:.2f} / 100.0**",
            ]
        )
        if similarity.pose_warning:
            lines.append(f"- **Pose / Alignment Diagnostic:** `{similarity.pose_warning}`")
        lines.append("")
    else:
        lines.extend(
            [
                "| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                "| **Raw World** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |",
                "| **Normalized Pose** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |",
                "| **24-Rot + PCA ICP** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |",
                "",
                "*Note: Hidden ground-truth target was not supplied for this generation request; self-verification relies on OpenCascade B-Rep inspection and `CADTests`.*",
                "",
            ]
        )

    # Section 7: Final Parameterized CadQuery Code Block
    lines.extend(
        [
            "## 7. Final Parameterized `CadQuery` Code",
            "",
            "```python",
            code.strip(),
            "```",
            "",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # Write structured JSON companion report
    json_payload: Dict[str, Any] = {
        "part_name": part_name,
        "prompt": prompt,
        "status": overall_status,
        "selected_source": selected_source,
        "internal_confidence_score": round(float(internal_confidence_score), 2),
        "overall_hackathon_score": round(float(similarity.overall_hackathon_score), 2)
        if similarity is not None
        else None,
        "total_time_ms": round(float(total_time_ms), 2),
        "telemetry": telemetry.to_dict() if telemetry is not None else None,
        "csg_feature_plan": csg_plan.to_dict(),
        "brep_audit": brep_report.to_summary_dict(max_entities=32) if brep_report is not None else None,
        "cylindrical_holes_detailed": hole_rows_json,
        "cad_tests": cad_tests.to_dict() if cad_tests is not None else None,
        "parameter_optimization": {
            "success": opt_result.success,
            "initial_score": opt_result.initial_score,
            "optimized_score": opt_result.optimized_score,
            "num_evaluations": opt_result.num_evaluations,
            "elapsed_ms": opt_result.elapsed_ms,
            "initial_params": opt_result.initial_params,
            "optimized_params": opt_result.optimized_params,
        }
        if opt_result is not None
        else None,
        "hidden_target_similarity": similarity.to_dict() if similarity is not None else None,
        "code": code,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    return md_path, json_path


def generate_benchmark_html_dashboard(
    summary_dict: Union[Dict[str, Any], Any],
    output_dir: Union[str, Path],
) -> Path:
    """Write a self-contained dark-mode HTML engineering dashboard (`benchmark_dashboard.html`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "benchmark_dashboard.html"

    if hasattr(summary_dict, "to_dict") and callable(summary_dict.to_dict):
        data: Dict[str, Any] = summary_dict.to_dict()
    elif isinstance(summary_dict, dict):
        data = summary_dict
    else:
        data = dict(summary_dict)

    num_tasks = int(data.get("num_tasks", len(data.get("results", []))))
    comp_rate = float(data.get("compilation_rate", 0.0)) * 100.0
    cad_tests_rate = float(data.get("mean_cad_tests_pass_rate", 0.0)) * 100.0
    mean_iou = float(data.get("mean_icp24_iou", 0.0)) * 100.0
    mean_norm_iou = float(data.get("mean_normalized_iou", 0.0)) * 100.0
    mean_raw_iou = float(data.get("mean_raw_iou", 0.0)) * 100.0
    med_cd = float(data.get("median_icp24_chamfer_x1000", 0.0))
    mean_f1 = float(data.get("mean_icp24_fscore_2pct", 0.0)) * 100.0
    mean_hack = float(data.get("mean_hackathon_score", 0.0))
    total_time_s = float(data.get("total_time_s", 0.0))
    results: List[Dict[str, Any]] = list(data.get("results", []))

    rows_html: List[str] = []
    for r in results:
        tid = html.escape(str(r.get("task_id", "")))
        lvl = html.escape(str(r.get("level", "")))
        mod = html.escape(str(r.get("modality", "")))
        src = html.escape(str(r.get("selected_source", "")))
        ok = bool(r.get("compile_success", False))
        ct_rate = float(r.get("cad_tests_pass_rate", 0.0)) * 100.0
        icp_iou = float(r.get("icp24_iou", 0.0)) * 100.0
        norm_iou = float(r.get("normalized_iou", 0.0)) * 100.0
        raw_iou = float(r.get("raw_iou", 0.0)) * 100.0
        cd_val = float(r.get("icp24_chamfer_x1000", 0.0))
        f1_val = float(r.get("icp24_fscore_2pct", 0.0)) * 100.0
        hack_val = float(r.get("hackathon_score", 0.0))
        ms_val = float(r.get("elapsed_ms", 0.0))

        badge_cls = "badge-pass" if ok else "badge-fail"
        badge_txt = "VALID B-REP" if ok else "FAILED"
        report_link = f"{tid}/{tid}_report.md"
        diag_link = f"{tid}/{tid}_diagnostic.png"

        rows_html.append(
            f"""
            <tr data-level="{lvl}" data-modality="{mod}" data-task="{tid.lower()}">
              <td class="mono font-semibold">
                <a href="{report_link}" class="task-link" title="View Part Audit Report">{tid}</a>
              </td>
              <td><span class="pill pill-level">{lvl}</span></td>
              <td><span class="pill pill-mod">{mod}</span></td>
              <td><span class="badge {badge_cls}">{badge_txt}</span></td>
              <td class="mono">{src}</td>
              <td class="num">{ct_rate:.0f}%</td>
              <td class="num">
                <div class="metric-cell">
                  <span class="mono font-bold text-cyan">{icp_iou:.1f}%</span>
                  <div class="bar-bg"><div class="bar-fill bar-cyan" style="width:{min(100.0, max(0.0, icp_iou)):.1f}%"></div></div>
                </div>
              </td>
              <td class="num mono">{norm_iou:.1f}%</td>
              <td class="num mono">{raw_iou:.1f}%</td>
              <td class="num mono">{cd_val:.3f}</td>
              <td class="num mono">{f1_val:.1f}%</td>
              <td class="num">
                <div class="metric-cell">
                  <span class="mono font-bold text-emerald">{hack_val:.1f}</span>
                  <div class="bar-bg"><div class="bar-fill bar-emerald" style="width:{min(100.0, max(0.0, hack_val)):.1f}%"></div></div>
                </div>
              </td>
              <td class="num mono">{ms_val:.0f} ms</td>
              <td class="center"><a href="{diag_link}" class="diag-link" target="_blank">7-View PNG</a></td>
            </tr>
            """
        )

    dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ForgeCAD — Hidden-Target Benchmark Engineering Dashboard</title>
  <style>
    :root {{
      --bg-base: #0b1120;
      --bg-card: #111827;
      --bg-card-hover: #1e293b;
      --border: #1f2937;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --accent-cyan: #38bdf8;
      --accent-emerald: #10b981;
      --accent-amber: #f59e0b;
      --accent-indigo: #818cf8;
      --accent-rose: #f43f5e;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      background: var(--bg-base);
      color: var(--text-main);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      line-height: 1.5;
      padding: 2rem 2.5rem;
    }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.25rem;
      margin-bottom: 1.75rem;
      flex-wrap: wrap;
      gap: 1rem;
    }}
    .brand-title {{
      font-size: 1.65rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: #ffffff;
    }}
    .brand-title span {{ color: var(--accent-cyan); }}
    .subtitle {{ color: var(--text-muted); font-size: 0.92rem; margin-top: 0.25rem; }}
    .meta-pill {{
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 0.5rem 0.9rem;
      font-size: 0.84rem;
      color: #cbd5e1;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-bottom: 2rem;
    }}
    .kpi-card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.3rem;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }}
    .kpi-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      font-weight: 600;
    }}
    .kpi-value {{
      font-size: 1.9rem;
      font-weight: 800;
      margin: 0.35rem 0 0.2rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    .kpi-sub {{
      font-size: 0.78rem;
      color: var(--text-muted);
    }}
    .text-cyan {{ color: var(--accent-cyan); }}
    .text-emerald {{ color: var(--accent-emerald); }}
    .text-amber {{ color: var(--accent-amber); }}
    .text-indigo {{ color: var(--accent-indigo); }}
    .controls {{
      display: flex;
      gap: 0.85rem;
      margin-bottom: 1rem;
      align-items: center;
      flex-wrap: wrap;
    }}
    .search-input, .select-filter {{
      background: var(--bg-card);
      border: 1px solid #334155;
      color: var(--text-main);
      padding: 0.5rem 0.85rem;
      border-radius: 8px;
      font-size: 0.88rem;
    }}
    .search-input {{ min-width: 260px; }}
    .table-container {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    th, td {{
      padding: 0.8rem 0.9rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      background: #0f172a;
      color: #94a3b8;
      font-weight: 600;
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      cursor: pointer;
      user-select: none;
    }}
    tr:hover td {{ background: rgba(30, 41, 59, 0.55); }}
    .num {{ text-align: right; }}
    .center {{ text-align: center; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    .font-semibold {{ font-weight: 600; }}
    .font-bold {{ font-weight: 700; }}
    .badge {{
      display: inline-block;
      padding: 0.18rem 0.55rem;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .badge-pass {{ background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }}
    .badge-fail {{ background: rgba(244, 63, 94, 0.15); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.35); }}
    .pill {{
      display: inline-block;
      padding: 0.15rem 0.5rem;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .pill-level {{ background: #1e293b; color: #38bdf8; border: 1px solid #334155; }}
    .pill-mod {{ background: #1e1b4b; color: #a5b4fc; border: 1px solid #312e81; }}
    .metric-cell {{ display: flex; flex-direction: column; align-items: flex-end; gap: 3px; }}
    .bar-bg {{ width: 72px; height: 5px; background: #1e293b; border-radius: 3px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 3px; }}
    .bar-cyan {{ background: linear-gradient(90deg, #0284c7, #38bdf8); }}
    .bar-emerald {{ background: linear-gradient(90deg, #059669, #34d399); }}
    .task-link {{ color: #f8fafc; text-decoration: none; border-bottom: 1px dashed #475569; }}
    .task-link:hover {{ color: var(--accent-cyan); border-bottom-color: var(--accent-cyan); }}
    .diag-link {{
      color: var(--accent-cyan);
      text-decoration: none;
      font-size: 0.78rem;
      padding: 0.2rem 0.5rem;
      border: 1px solid rgba(56, 189, 248, 0.35);
      border-radius: 6px;
    }}
    .diag-link:hover {{ background: rgba(56, 189, 248, 0.12); }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="brand-title">Forge<span>CAD</span> Multi-Agent Benchmark Dashboard</div>
      <div class="subtitle">Hidden-Target 3D B-Rep &amp; Mesh Evaluation Suite (L1–L4, ISO/NEMA/AGMA Standards &amp; Image-to-CAD)</div>
    </div>
    <div class="meta-pill">
      Tasks: {num_tasks} &nbsp;|&nbsp; Total Runtime: {total_time_s:.2f}s &nbsp;|&nbsp; Regimes: Raw / Normalized / 24-Rot ICP
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Compilation Rate</div>
      <div class="kpi-value text-emerald">{comp_rate:.1f}%</div>
      <div class="kpi-sub">Valid OpenCascade B-Rep Solids</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">CADTests Pass Rate</div>
      <div class="kpi-value text-cyan">{cad_tests_rate:.1f}%</div>
      <div class="kpi-sub">Executable B-Rep Unit Assertions</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean Volumetric IoU</div>
      <div class="kpi-value text-cyan">{mean_iou:.1f}%</div>
      <div class="kpi-sub">Norm: {mean_norm_iou:.1f}% | Raw: {mean_raw_iou:.1f}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Median Chamfer Distance</div>
      <div class="kpi-value text-indigo">{med_cd:.3f}</div>
      <div class="kpi-sub">CD L2 (&times;10<sup>3</sup>) &bull; Mean F1@2%: {mean_f1:.1f}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Overall Hackathon Score</div>
      <div class="kpi-value text-amber">{mean_hack:.2f}</div>
      <div class="kpi-sub">Out of 100.0 Leaderboard Scale</div>
    </div>
  </section>

  <section class="controls">
    <input type="text" id="searchBox" class="search-input" placeholder="Filter by task ID, level, or source..." oninput="filterRows()" />
    <select id="levelFilter" class="select-filter" onchange="filterRows()">
      <option value="ALL">All Difficulty Levels</option>
      <option value="L1_Primitive">L1 Primitive</option>
      <option value="L2_Mechanical">L2 Mechanical</option>
      <option value="L3_Advanced">L3 Advanced</option>
      <option value="L4_Standards">L4 Standards</option>
      <option value="Image2CAD">Image2CAD</option>
    </select>
  </section>

  <div class="table-container">
    <table id="benchTable">
      <thead>
        <tr>
          <th>Task ID</th>
          <th>Level</th>
          <th>Modality</th>
          <th>Status</th>
          <th>Selected Source</th>
          <th class="num">CADTests</th>
          <th class="num">IoU (ICP-24)</th>
          <th class="num">IoU (Norm)</th>
          <th class="num">IoU (Raw)</th>
          <th class="num">CD (&times;10<sup>3</sup>)</th>
          <th class="num">F-Score @ 2%</th>
          <th class="num">Hackathon Score</th>
          <th class="num">Time</th>
          <th class="center">Diagnostic</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>

  <script>
    function filterRows() {{
      const q = document.getElementById('searchBox').value.toLowerCase();
      const lvl = document.getElementById('levelFilter').value;
      const rows = document.querySelectorAll('#benchTable tbody tr');
      rows.forEach(r => {{
        const textMatch = r.innerText.toLowerCase().includes(q);
        const lvlMatch = (lvl === 'ALL') || (r.getAttribute('data-level') === lvl);
        r.style.display = (textMatch && lvlMatch) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""
    html_path.write_text(dashboard_html, encoding="utf-8")
    return html_path
