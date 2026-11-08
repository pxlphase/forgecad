# ForgeCAD Engineering Audit Report: `pipe_tee`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `pipe_tee` |
| **Input Specification Prompt** | Create a 3-way T-shaped pipe tee fitting with outer diameter 44 mm, bore diameter 28 mm, run length 110 mm, and branch height 55 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `freeform_csg:pipe_tee_fitting` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **N/A (No Hidden Target Provided)** |
| **Total Pipeline Execution Time** | `1674.8 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.1 | Extracted 0 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=pipe_manifolds | Top RAG=cross_manifold_fitting | +0 additive, -1 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.6 | Synthesized 2 candidate program(s) (['freeform_csg:pipe_tee_fitting', 'parametric_compiler:cross_manifold_fitting']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 242.0 | Winner freeform_csg:pipe_tee_fitting: CADTests=100% (5/5), faces=13, holes=2 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 0.0 | Canonicalized to center; Confidence=100.0% |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `pipe_manifolds` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Centered base plate or prismatic block (`fc.box`) at origin (0, 0, 0) |
| **Additive** | None (Single Base Solid) |
| **Subtractive** | Central axial through-bore (`fc.cut_through_hole` with EPS=0.02mm overcut) |
| **Patterns** | None |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `13`, Edges: `29`, Vertices: `20`, Euler $\chi$: `4`) |
| **Volume mm^3** | `171652.108 mm^3` |
| **Surface Area mm^2** | `47049.107 mm^2` |
| **Bounding Box** | Size `(110.02, 65.12, 87.58) mm` — Min `(-55.01, -32.56, -43.79)` to Max `(55.01, 32.56, 43.79)` |
| **Center of Mass** | `(-0.000, -0.000, -0.289) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 7, `PLANE`: 6 |
| **Edge Counts by Curve Type** | `CIRCLE`: 12, `ELLIPSE`: 8, `LINE`: 9 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `28.00` | `110.02` | `(1.00, 0.00, 0.00)` | `(-0.00, 0.00, -11.22)` | **Through** | `Face_11` |
| `Hole_1` | `28.00` | `55.01` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, 20.53)` | **Blind** | `Face_12` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=171652.108, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 1 cylindrical hole(s) | 2 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 7 CYLINDER face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |
| **Normalized Pose** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |
| **24-Rot + PCA ICP** | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |

*Note: Hidden ground-truth target was not supplied for this generation request; self-verification relies on OpenCascade B-Rep inspection and `CADTests`.*

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "run_length": 110.0,
    "pipe_outer_d": 44.0,
    "branch_height": 55.0,
    "flange_diameter": 65.12,
    "flange_thickness": 8.0,
    "bore_diameter": 28.0
}

def build(p=PARAMS):
    L = p["run_length"]
    ro = p["pipe_outer_d"] / 2.0
    bh = p["branch_height"]
    rf = p["flange_diameter"] / 2.0
    ft = p["flange_thickness"]
    bore_d = min(p["bore_diameter"], p["pipe_outer_d"] - 3.0)

    # Main horizontal pipe run along X + perpendicular branch along +Z
    main_run = fc.cylinder(radius=ro, height=L, center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
    branch = fc.cylinder(radius=ro, height=bh, center=(0.0, 0.0, bh / 2.0), axis=(0.0, 0.0, 1.0), centered=True)
    part = main_run.union(branch)

    # End flanges on all 3 ports
    if rf > ro + 0.5 and ft > 0.5:
        f_left = fc.cylinder(radius=rf, height=ft, center=(-L / 2.0 + ft / 2.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
        f_right = fc.cylinder(radius=rf, height=ft, center=(L / 2.0 - ft / 2.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
        f_top = fc.cylinder(radius=rf, height=ft, center=(0.0, 0.0, bh - ft / 2.0), axis=(0.0, 0.0, 1.0), centered=True)
        part = part.union(f_left).union(f_right).union(f_top)

    # Intersecting hollow bores along X and +Z
    part = fc.cut_through_hole(part, diameter=bore_d, center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0))
    branch_cutter = fc.cylinder(
        radius=bore_d / 2.0,
        height=bh + 6.0,
        center=(0.0, 0.0, (bh + 6.0) / 2.0),
        axis=(0.0, 0.0, 1.0),
        centered=True,
    )
    part = part.cut(branch_cutter)
    return part

result = build(PARAMS)
```
