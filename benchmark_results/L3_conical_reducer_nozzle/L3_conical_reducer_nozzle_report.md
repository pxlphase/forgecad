# ForgeCAD Engineering Audit Report: `L3_conical_reducer_nozzle`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `L3_conical_reducer_nozzle` |
| **Input Specification Prompt** | Model a hollow conical reducer bushing with bottom diameter 80 mm, top diameter 44 mm, height 56 mm, and a central through bore diameter of 28 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:conical_reducer_bushing` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 6/6 (100.0%)) |
| **Hackathon Similarity Score** | **97.57 / 100.0** |
| **Total Pipeline Execution Time** | `1357.3 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.2 | Extracted 0 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.5 | Family=conical_reducers | Top RAG=conical_reducer_bushing | +0 additive, -1 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.6 | Synthesized 3 candidate program(s) (['parametric_compiler:conical_reducer_bushing', 'parametric_compiler:flanged_pipe_coupling', 'parametric_compiler:ribbed_standoff_insulator']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 42.7 | Winner parametric_compiler:conical_reducer_bushing: CADTests=100% (6/6), faces=4, holes=1 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 159.0 | Canonicalized to center; ICP-24 IoU=97.9%, Hackathon Score=97.6 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `conical_reducers` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Conical frustum solid (`cq.Solid.makeCone`) centered on Z axis |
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
| **Solids** | `1` (Shells: `1`, Faces: `4`, Edges: `6`, Vertices: `4`, Euler $\chi$: `2`) |
| **Volume mm^3** | `139335.917 mm^3` |
| **Surface Area mm^2** | `21698.822 mm^2` |
| **Bounding Box** | Size `(80.16, 80.13, 56.16) mm` — Min `(-40.08, -40.07, -28.08)` to Max `(40.08, 40.07, 28.08)` |
| **Center of Mass** | `(-0.000, 0.000, -6.576) mm` (Symmetry X/Y/Z: `(True, True, False)`) |
| **Face Counts by Surface Type** | `CONE`: 1, `CYLINDER`: 1, `PLANE`: 2 |
| **Edge Counts by Curve Type** | `CIRCLE`: 4, `LINE`: 2 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `28.00` | `56.01` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -0.00)` | **Through** | `Face_3` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=139335.917, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 1 cylindrical hole(s) | 1 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 1 CYLINDER face(s) | **PASS** |
| `has_curved_fillet_or_taper_surfaces` | `WARNING` | >= 1 curved/fillet/taper face (CYLINDER/CONE/TORUS/BSPLINE) | 2 face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `100.00%` | `0.258` | `0.0342` | `54.00%` | `95.42%` | `98.55%` | **98.23** |
| **Normalized Pose** (`normalized`) | `100.00%` | `0.258` | `0.0342` | `54.00%` | `95.42%` | `98.55%` | **98.23** |
| **24-Rot + PCA ICP** (`icp_24`) | `97.92%` | `0.271` | `0.0376` | `50.95%` | `95.05%` | `98.23%` | **97.13** |

- **Volume Ratio (`V_pred / V_gt`):** `1.0000`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `1.0000`
- **Overall Hackathon Leaderboard Score:** **97.57 / 100.0**

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "bottom_outer_d": 80.0,
    "top_outer_d": 44.0,
    "height": 56.0,
    "bore_diameter": 28.0
}

def build(p=PARAMS):
    h = p["height"]
    r1 = p["bottom_outer_d"] / 2.0
    r2 = p["top_outer_d"] / 2.0
    cone = cq.Solid.makeCone(r1, r2, h, pnt=cq.Vector(0, 0, -h / 2.0), dir=cq.Vector(0, 0, 1))
    part = cq.Workplane("XY").newObject([cone])
    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
```
