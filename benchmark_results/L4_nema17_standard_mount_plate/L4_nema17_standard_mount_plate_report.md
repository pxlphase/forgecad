# ForgeCAD Engineering Audit Report: `L4_nema17_standard_mount_plate`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `L4_nema17_standard_mount_plate` |
| **Input Specification Prompt** | Create a flat rectangular NEMA 17 stepper motor mounting plate with thickness 6 mm and corner fillet 3 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:rectangular_mounting_plate` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **98.30 / 100.0** |
| **Total Pipeline Execution Time** | `1502.9 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.1 | Extracted 1 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=plates_and_brackets (rectangular_mounting_plate) | Top RAG=rectangular_mounting_plate | +0 additive, -2 subtractive, 1 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.5 | Synthesized 3 candidate program(s) (['parametric_compiler:rectangular_mounting_plate', 'parametric_compiler:counterbored_bearing_housing', 'parametric_compiler:l_bracket_reinforced']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 184.4 | Winner parametric_compiler:rectangular_mounting_plate: CADTests=100% (5/5), faces=15, holes=5 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 239.4 | Canonicalized to center; ICP-24 IoU=97.5%, Hackathon Score=98.3 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `plates_and_brackets (rectangular_mounting_plate)` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Centered base plate or prismatic block (`fc.box`) at origin (0, 0, 0) |
| **Additive** | None (Single Base Solid) |
| **Subtractive** | Axial keyway / D-shaft flat cutout intersecting bore or shaft, Through mounting/pin holes (`fc.cut_through_hole`) |
| **Patterns** | Symmetric rectangular hole pattern (`fc.rect_holes`) |
| **Finishing** | Late-stage vertical/edge fillet via `safe_fillet` (`part.edges('|Z').fillet(r)`) |
| **Standards** | Standard NEMA 17 Motor Mount: frame=42.3x42.3mm, 4 mounting holes spaced 31.0mmx31.0mm (Ø=3.2mm), central pilot bore Ø=22.0mm. |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `15`, Edges: `39`, Vertices: `26`, Euler $\chi$: `2`) |
| **Volume mm^3** | `8215.570 mm^3` |
| **Surface Area mm^2** | `4378.785 mm^2` |
| **Bounding Box** | Size `(42.30, 42.30, 6.01) mm` — Min `(-21.15, -21.15, -3.00)` to Max `(21.15, 21.15, 3.00)` |
| **Center of Mass** | `(0.000, 0.000, 0.000) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 9, `PLANE`: 6 |
| **Edge Counts by Curve Type** | `CIRCLE`: 18, `LINE`: 21 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `3.20` | `6.00` | `(0.00, 0.00, 1.00)` | `(-15.50, -15.50, -0.00)` | **Through** | `Face_10` |
| `Hole_1` | `3.20` | `6.00` | `(0.00, 0.00, 1.00)` | `(15.50, -15.50, -0.00)` | **Through** | `Face_11` |
| `Hole_2` | `3.20` | `6.00` | `(0.00, 0.00, 1.00)` | `(-15.50, 15.50, -0.00)` | **Through** | `Face_12` |
| `Hole_3` | `22.00` | `6.01` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -0.00)` | **Through** | `Face_13` |
| `Hole_4` | `3.20` | `6.00` | `(0.00, 0.00, 1.00)` | `(15.50, 15.50, -0.00)` | **Through** | `Face_14` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=8215.570, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 9 CYLINDER face(s) | **PASS** |
| `has_curved_fillet_or_taper_surfaces` | `WARNING` | >= 1 curved/fillet/taper face (CYLINDER/CONE/TORUS/BSPLINE) | 9 face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `100.00%` | `0.186` | `0.0277` | `65.10%` | `98.76%` | `96.09%` | **99.05** |
| **Normalized Pose** (`normalized`) | `100.00%` | `0.186` | `0.0277` | `65.10%` | `98.76%` | `96.09%` | **99.05** |
| **24-Rot + PCA ICP** (`icp_24`) | `97.46%` | `0.197` | `0.0307` | `63.67%` | `98.49%` | `95.95%` | **97.80** |

- **Volume Ratio (`V_pred / V_gt`):** `1.0000`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `1.0000`
- **Overall Hackathon Leaderboard Score:** **98.30 / 100.0**

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "length": 42.3,
    "width": 42.3,
    "thickness": 6.0,
    "corner_fillet": 3.0,
    "hole_spacing_x": 31.0,
    "hole_spacing_y": 31.0,
    "mount_hole_d": 3.2,
    "center_bore_d": 22.0
}

def build(p=PARAMS):
    part = fc.box(p["length"], p["width"], p["thickness"], center=(0, 0, 0))
    if p.get("corner_fillet", 0.0) > 0.2:
        part = part.edges("|Z").fillet(p["corner_fillet"])
    if p.get("mount_hole_d", 0.0) > 0.2:
        part = fc.rect_holes(
            part,
            hole_diameter=p["mount_hole_d"],
            x_spacing=p["hole_spacing_x"],
            y_spacing=p["hole_spacing_y"],
            nx=2,
            ny=2,
            center=(0, 0, 0),
        )
    if p.get("center_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_bore_d"], center=(0, 0, 0))
    return part

result = build(PARAMS)
```
