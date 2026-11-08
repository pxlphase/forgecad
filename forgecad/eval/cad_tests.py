"""Executable B-Rep Unit Test Engine (`CADTestBench`, Mallis et al., NeurIPS 2026).

Verifies whether a generated CAD solid satisfies the geometric and topological invariants
implied by the input prompt or image BEFORE accepting a candidate model:
- Valid OpenCascade B-Rep (`BRepCheck_Analyzer`)
- Watertight manifold mesh with positive volume
- Connected component count (`num_solids == expected_solids`)
- Bounding box dimensions `(dx, dy, dz)` or sorted aspect ratios `(L:W:H)`
- Cylindrical hole count and hole diameters
- Symmetry across X, Y, Z planes
- Minimum face count / presence of fillets or chamfers / conical or revolved surfaces
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np

from forgecad.kernel.inspector import BRepReport, inspect_shape


@dataclass
class CADSpecAssertions:
    """Declarative specification of B-Rep unit tests compiled from a prompt or image."""

    require_valid_brep: bool = True
    require_watertight: bool = True
    expected_num_solids: Optional[int] = 1
    expected_bbox_size: Optional[Tuple[float, float, float]] = None
    bbox_tolerance_rel: float = 0.08  # 8% relative tolerance on dimensions
    allow_rotated_bbox_match: bool = False  # If True, compare sorted (dx, dy, dz)
    expected_aspect_ratios_sorted: Optional[Tuple[float, float, float]] = None
    aspect_ratio_tolerance: float = 0.12
    min_cylindrical_holes: Optional[int] = None
    exact_cylindrical_holes: Optional[int] = None
    expected_hole_diameters: Optional[List[float]] = None
    hole_diameter_tolerance: float = 0.5
    require_cylindrical_faces: bool = False
    require_conical_or_toroidal_faces: bool = False
    min_faces: Optional[int] = None
    require_symmetry_xy: Optional[Tuple[bool, bool]] = None
    min_volume: float = 1e-3
    max_volume: Optional[float] = None


@dataclass
class CADTestResult:
    """Outcome of a single executable B-Rep unit test."""

    name: str
    passed: bool
    expected: str
    actual: str
    severity: str = "error"  # "critical", "error", "warning"


@dataclass
class CADTestSuiteResult:
    """Complete result of running a `CADSpecAssertions` suite against a generated B-Rep model."""

    passed_all: bool
    pass_rate: float
    num_passed: int
    num_total: int
    tests: List[CADTestResult] = field(default_factory=list)
    brep_report: Optional[BRepReport] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed_all": self.passed_all,
            "pass_rate": self.pass_rate,
            "num_passed": self.num_passed,
            "num_total": self.num_total,
            "tests": [asdict(t) for t in self.tests],
        }

    def format_feedback_for_agent(self) -> str:
        """Return actionable diagnostic feedback for the VLM refinement agent."""
        lines = [
            f"=== CADTests B-REP VERIFICATION: {self.num_passed}/{self.num_total} PASSED ({self.pass_rate*100:.0f}%) ==="
        ]
        for t in self.tests:
            status = "PASS" if t.passed else f"FAIL ({t.severity.upper()})"
            lines.append(f"  [{status}] {t.name}: expected={t.expected} | actual={t.actual}")
        return "\n".join(lines)


def run_cad_tests(
    shape_or_wp_or_report: Union[cq.Workplane, cq.Shape, BRepReport],
    spec: Optional[CADSpecAssertions] = None,
) -> CADTestSuiteResult:
    """Run all specified B-Rep unit tests against a generated CAD solid."""
    if spec is None:
        spec = CADSpecAssertions()

    if isinstance(shape_or_wp_or_report, BRepReport):
        report = shape_or_wp_or_report
    else:
        report = inspect_shape(shape_or_wp_or_report)

    tests: List[CADTestResult] = []

    # 1. Valid B-Rep topology check
    if spec.require_valid_brep:
        tests.append(
            CADTestResult(
                name="valid_brep_topology",
                passed=report.is_valid_brep,
                expected="True (BRepCheck_Analyzer valid)",
                actual=str(report.is_valid_brep),
                severity="critical",
            )
        )

    # 2. Positive volume & watertight check
    vol_ok = report.volume >= spec.min_volume
    if spec.max_volume is not None:
        vol_ok = vol_ok and (report.volume <= spec.max_volume)
    tests.append(
        CADTestResult(
            name="positive_solid_volume",
            passed=vol_ok and report.is_watertight,
            expected=f"volume >= {spec.min_volume}"
            + (f" and <= {spec.max_volume}" if spec.max_volume else ""),
            actual=f"volume={report.volume:.3f}, watertight={report.is_watertight}",
            severity="critical",
        )
    )

    # 3. Single connected solid check (prevents floating disconnected bosses!)
    if spec.expected_num_solids is not None:
        tests.append(
            CADTestResult(
                name="connected_solid_count",
                passed=(report.num_solids == spec.expected_num_solids),
                expected=f"{spec.expected_num_solids} connected solid(s)",
                actual=f"{report.num_solids} solid(s)",
                severity="critical",
            )
        )

    # 4. Bounding box dimensions check
    if spec.expected_bbox_size is not None:
        exp = np.array(spec.expected_bbox_size, dtype=float)
        act = np.array(report.bbox_size, dtype=float)
        if spec.allow_rotated_bbox_match:
            exp_cmp = np.sort(exp)
            act_cmp = np.sort(act)
        else:
            exp_cmp = exp
            act_cmp = act
        rel_err = np.abs(act_cmp - exp_cmp) / np.maximum(exp_cmp, 1e-6)
        max_rel_err = float(np.max(rel_err))
        passed_bbox = max_rel_err <= spec.bbox_tolerance_rel
        # Also detect if sorted matches even when unrotated didn't (orientation clue!)
        sorted_err = float(
            np.max(np.abs(np.sort(act) - np.sort(exp)) / np.maximum(np.sort(exp), 1e-6))
        )
        hint = ""
        if not passed_bbox and sorted_err <= spec.bbox_tolerance_rel:
            hint = " (NOTE: dimensions match if rotated! Check X/Y/Z axis assignment)"
        tests.append(
            CADTestResult(
                name="bounding_box_dimensions",
                passed=passed_bbox,
                expected=f"({exp[0]:.2f}, {exp[1]:.2f}, {exp[2]:.2f}) ±{spec.bbox_tolerance_rel*100:.0f}%",
                actual=f"({act[0]:.2f}, {act[1]:.2f}, {act[2]:.2f}) [max_err={max_rel_err*100:.1f}%]{hint}",
                severity="error",
            )
        )

    # 5. Bounding box aspect ratio check (useful for single-image inputs without absolute scale)
    if spec.expected_aspect_ratios_sorted is not None:
        exp_ar = np.array(spec.expected_aspect_ratios_sorted, dtype=float)
        act_ar = np.array(report.aspect_ratios_sorted, dtype=float)
        ar_err = float(np.max(np.abs(act_ar - exp_ar)))
        tests.append(
            CADTestResult(
                name="sorted_aspect_ratios",
                passed=(ar_err <= spec.aspect_ratio_tolerance),
                expected=f"({exp_ar[0]:.2f}, {exp_ar[1]:.2f}, {exp_ar[2]:.2f}) ±{spec.aspect_ratio_tolerance:.2f}",
                actual=f"({act_ar[0]:.2f}, {act_ar[1]:.2f}, {act_ar[2]:.2f})",
                severity="error",
            )
        )

    # 6. Cylindrical hole count checks
    num_holes = len(report.cylindrical_holes)
    if spec.exact_cylindrical_holes is not None:
        tests.append(
            CADTestResult(
                name="exact_cylindrical_hole_count",
                passed=(num_holes == spec.exact_cylindrical_holes),
                expected=f"{spec.exact_cylindrical_holes} cylindrical hole(s)",
                actual=f"{num_holes} cylindrical hole(s)",
                severity="error",
            )
        )
    elif spec.min_cylindrical_holes is not None:
        tests.append(
            CADTestResult(
                name="min_cylindrical_hole_count",
                passed=(num_holes >= spec.min_cylindrical_holes),
                expected=f">= {spec.min_cylindrical_holes} cylindrical hole(s)",
                actual=f"{num_holes} cylindrical hole(s)",
                severity="error",
            )
        )

    # 7. Specific hole diameters check
    if spec.expected_hole_diameters:
        actual_diams = sorted([h.diameter for h in report.cylindrical_holes])
        missing: List[float] = []
        for req_d in spec.expected_hole_diameters:
            if not any(abs(ad - req_d) <= spec.hole_diameter_tolerance for ad in actual_diams):
                missing.append(req_d)
        tests.append(
            CADTestResult(
                name="hole_diameters_present",
                passed=(len(missing) == 0),
                expected=f"holes with Ø in {[round(d, 2) for d in spec.expected_hole_diameters]}",
                actual=f"detected Ø={[round(d, 2) for d in actual_diams]}"
                + (f" (missing Ø={missing})" if missing else ""),
                severity="error",
            )
        )

    # 8. Cylindrical / Conical / Toroidal surface checks
    if spec.require_cylindrical_faces:
        n_cyl = report.face_type_counts.get("CYLINDER", 0)
        tests.append(
            CADTestResult(
                name="has_cylindrical_surfaces",
                passed=(n_cyl > 0),
                expected=">= 1 CYLINDER face",
                actual=f"{n_cyl} CYLINDER face(s)",
                severity="error",
            )
        )

    if spec.require_conical_or_toroidal_faces:
        n_ct = (
            report.face_type_counts.get("CONE", 0)
            + report.face_type_counts.get("TORUS", 0)
            + report.face_type_counts.get("BSPLINE", 0)
            + report.face_type_counts.get("CYLINDER", 0)
        )
        tests.append(
            CADTestResult(
                name="has_curved_fillet_or_taper_surfaces",
                passed=(n_ct > 0),
                expected=">= 1 curved/fillet/taper face (CYLINDER/CONE/TORUS/BSPLINE)",
                actual=f"{n_ct} face(s)",
                severity="warning",
            )
        )

    # 9. Minimum face count check
    if spec.min_faces is not None:
        tests.append(
            CADTestResult(
                name="minimum_face_complexity",
                passed=(report.num_faces >= spec.min_faces),
                expected=f">= {spec.min_faces} faces",
                actual=f"{report.num_faces} faces",
                severity="warning",
            )
        )

    # 10. Symmetry check
    if spec.require_symmetry_xy is not None:
        req_sx, req_sy = spec.require_symmetry_xy
        act_sx, act_sy, _ = report.symmetry_xyz
        ok_sym = ((not req_sx) or act_sx) and ((not req_sy) or act_sy)
        tests.append(
            CADTestResult(
                name="xy_center_of_mass_symmetry",
                passed=ok_sym,
                expected=f"sym_x={req_sx}, sym_y={req_sy}",
                actual=f"sym_x={act_sx}, sym_y={act_sy} (CoM={tuple(round(c, 2) for c in report.center_of_mass)})",
                severity="warning",
            )
        )

    num_passed = sum(1 for t in tests if t.passed)
    num_total = len(tests)
    pass_rate = (num_passed / num_total) if num_total > 0 else 1.0
    passed_all = all(t.passed for t in tests if t.severity in ("critical", "error"))

    return CADTestSuiteResult(
        passed_all=passed_all,
        pass_rate=pass_rate,
        num_passed=num_passed,
        num_total=num_total,
        tests=tests,
        brep_report=report,
    )
