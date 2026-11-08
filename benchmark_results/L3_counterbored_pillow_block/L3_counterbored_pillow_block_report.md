# ForgeCAD Engineering Audit Report: `L3_counterbored_pillow_block`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `L3_counterbored_pillow_block` |
| **Input Specification Prompt** | Create a counterbored bearing housing pillow block with base length 120 mm, base width 44 mm, base thickness 16 mm, boss outer diameter 60 mm, boss height 42 mm, through bore diameter 26 mm, counterbore diameter 42 mm with counterbore depth 12 mm, and 2 mounting bolt holes of diameter 11 mm with spacing 92 mm x 0 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:counterbored_bearing_housing` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **98.56 / 100.0** |
| **Total Pipeline Execution Time** | `1311.3 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.2 | Extracted 0 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.5 | Family=bearing_housings | Top RAG=counterbored_bearing_housing | +1 additive, -3 subtractive, 1 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.9 | Synthesized 3 candidate program(s) (['parametric_compiler:counterbored_bearing_housing', 'parametric_compiler:flanged_pipe_coupling', 'parametric_compiler:rectangular_mounting_plate']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 146.0 | Winner parametric_compiler:counterbored_bearing_housing: CADTests=100% (5/5), faces=16, holes=4 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 195.8 | Canonicalized to center; ICP-24 IoU=97.4%, Hackathon Score=98.6 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `bearing_housings` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Centered base plate or prismatic block (`fc.box`) at origin (0, 0, 0) |
| **Additive** | Raised coaxial cylindrical boss/hub unioned to base stock |
| **Subtractive** | Central axial through-bore (`fc.cut_through_hole` with EPS=0.02mm overcut), Stepped coaxial counterbore (`fc.cut_counterbore_global`), Through mounting/pin holes (`fc.cut_through_hole`) |
| **Patterns** | Symmetric rectangular hole pattern (`fc.rect_holes`) |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `16`, Edges: `39`, Vertices: `26`, Euler $\chi$: `3`) |
| **Volume mm^3** | `129570.614 mm^3` |
| **Surface Area mm^2** | `25433.001 mm^2` |
| **Bounding Box** | Size `(120.00, 60.04, 42.04) mm` — Min `(-60.00, -30.02, -21.02)` to Max `(60.00, 30.02, 21.02)` |
| **Center of Mass** | `(-0.000, -0.000, -5.539) mm` (Symmetry X/Y/Z: `(True, True, False)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 5, `PLANE`: 11 |
| **Edge Counts by Curve Type** | `CIRCLE`: 14, `LINE`: 25 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `11.00` | `16.00` | `(0.00, 0.00, 1.00)` | `(-46.00, 0.00, -13.00)` | **Blind** | `Face_6` |
| `Hole_1` | `26.00` | `30.01` | `(-0.00, -0.00, 1.00)` | `(0.00, 0.00, -6.00)` | **Through (Stepped)** | `Face_10` |
| `Hole_2` | `11.00` | `16.00` | `(0.00, 0.00, 1.00)` | `(46.00, 0.00, -13.00)` | **Blind** | `Face_11` |
| `Hole_3` | `42.00` | `12.01` | `(-0.00, -0.00, 1.00)` | `(0.00, 0.00, 15.00)` | **Blind (Counterbore)** | `Face_15` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=129570.614, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 2 cylindrical hole(s) | 4 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 5 CYLINDER face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `100.00%` | `0.135` | `0.0257` | `77.78%` | `99.69%` | `95.24%` | **99.30** |
| **Normalized Pose** (`normalized`) | `100.00%` | `0.135` | `0.0257` | `77.78%` | `99.69%` | `95.24%` | **99.30** |
| **24-Rot + PCA ICP** (`icp_24`) | `97.35%` | `0.139` | `0.0247` | `77.00%` | `99.62%` | `95.13%` | **98.07** |

- **Volume Ratio (`V_pred / V_gt`):** `1.0000`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `1.0000`
- **Overall Hackathon Leaderboard Score:** **98.56 / 100.0**

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "base_length": 120.0,
    "base_width": 44.0,
    "base_height": 16.0,
    "boss_outer_d": 60.0,
    "boss_height": 42.0,
    "through_bore_d": 26.0,
    "counterbore_d": 42.0,
    "counterbore_depth": 12.0,
    "bolt_spacing_x": 92.0,
    "bolt_hole_d": 11.0
}

def build(p=PARAMS):
    z0 = -p["boss_height"] / 2.0
    base = fc.box(
        p["base_length"],
        p["base_width"],
        p["base_height"],
        center=(0.0, 0.0, z0 + p["base_height"] / 2.0),
    )
    boss = fc.cylinder(
        radius=p["boss_outer_d"] / 2.0,
        height=p["boss_height"],
        center=(0.0, 0.0, z0),
        centered=False,
    )
    part = base.union(boss)
    part = fc.cut_counterbore_global(
        part,
        hole_diameter=p["through_bore_d"],
        cbore_diameter=p["counterbore_d"],
        cbore_depth=p["counterbore_depth"],
        surface_point=(0.0, 0.0, z0 + p["boss_height"]),
        inward_normal=(0.0, 0.0, -1.0),
    )
    if p.get("bolt_hole_d", 0.0) > 0.2:
        part = fc.rect_holes(
            part,
            hole_diameter=p["bolt_hole_d"],
            x_spacing=p["bolt_spacing_x"],
            y_spacing=0.0,
            nx=2,
            ny=1,
            center=(0.0, 0.0, 0.0),
        )
    return part

result = build(PARAMS)
```
