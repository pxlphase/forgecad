# ForgeCAD Engineering Audit Report: `Image2CAD_cross_pipe_manifold`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `Image2CAD_cross_pipe_manifold` |
| **Input Specification Prompt** | Reconstruct the 4-way orthogonal intersecting cylindrical pipe cross manifold with hollow through-bores shown in the image. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:cross_manifold_fitting` |
| **Internal Self-Verification Confidence** | **98.9%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **97.06 / 100.0** |
| **Total Pipeline Execution Time** | `20540.7 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.1 | Extracted 0 standard note(s); modality=shaded_cad_render |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=pipe_manifolds | Top RAG=cross_manifold_fitting | +1 additive, -1 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.5 | Synthesized 3 candidate program(s) (['parametric_compiler:cross_manifold_fitting', 'parametric_compiler:flanged_90deg_pipe_elbow', 'parametric_compiler:flanged_pipe_coupling']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 316.8 | Winner parametric_compiler:cross_manifold_fitting: CADTests=100% (5/5), faces=12, holes=2 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SUCCESS` | 0.0 | Optimized score 0.969 -> 0.969 |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 193.6 | Canonicalized to center; ICP-24 IoU=96.8%, Hackathon Score=97.1 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `pipe_manifolds` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | 3D base stock matching 2D silhouette aspect W/H=1.28 and fill ratio=0.80 |
| **Additive** | Orthogonal intersecting cylindrical pipe arms along X and Y axes |
| **Subtractive** | Central axial through-bore (`fc.cut_through_hole` with EPS=0.02mm overcut) |
| **Patterns** | None |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `12`, Edges: `28`, Vertices: `16`, Euler $\chi$: `0`) |
| **Volume mm^3** | `61902.153 mm^3` |
| **Surface Area mm^2** | `22402.405 mm^2` |
| **Bounding Box** | Size `(80.01, 80.01, 32.01) mm` — Min `(-40.01, -40.01, -16.01)` to Max `(40.01, 40.01, 16.01)` |
| **Center of Mass** | `(0.000, -0.000, 0.000) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 8, `PLANE`: 4 |
| **Edge Counts by Curve Type** | `CIRCLE`: 8, `ELLIPSE`: 12, `LINE`: 8 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `20.00` | `80.01` | `(1.00, 0.00, 0.00)` | `(23.04, 0.00, 0.00)` | **Through** | `Face_7, Face_11` |
| `Hole_1` | `20.00` | `80.01` | `(0.00, 1.00, 0.00)` | `(0.00, 23.04, 0.00)` | **Through** | `Face_9, Face_10` |

### Continuous Parameter Optimization (`CADFit`)

- **Evaluations:** `9` (`4069.5 ms`)
- **Objective Score:** `0.9688` $\rightarrow$ `0.9688`
- **Optimized Parameters:** `{"arm_span": 80.0, "outer_diameter": 32.0, "inner_bore_d": 20.0}`

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=61902.153, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 1 cylindrical hole(s) | 2 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 8 CYLINDER face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `100.00%` | `0.265` | `0.0358` | `53.11%` | `95.04%` | `97.07%` | **97.96** |
| **Normalized Pose** (`normalized`) | `100.00%` | `0.265` | `0.0358` | `53.09%` | `95.04%` | `97.07%` | **97.96** |
| **24-Rot + PCA ICP** (`icp_24`) | `96.77%` | `0.272` | `0.0336` | `51.56%` | `94.90%` | `97.11%` | **96.46** |

- **Volume Ratio (`V_pred / V_gt`):** `1.0000`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `1.0000`
- **Overall Hackathon Leaderboard Score:** **97.06 / 100.0**

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "arm_span": 80.0,
    "outer_diameter": 32.0,
    "inner_bore_d": 20.0
}

def build(p=PARAMS):
    ro = p["outer_diameter"] / 2.0
    span = p["arm_span"]
    cx = fc.cylinder(ro, span, center=(0, 0, 0), axis=(1, 0, 0), centered=True)
    cy = fc.cylinder(ro, span, center=(0, 0, 0), axis=(0, 1, 0), centered=True)
    part = cx.union(cy)
    if p.get("inner_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(1, 0, 0))
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(0, 1, 0))
    return part

result = build(PARAMS)
```
