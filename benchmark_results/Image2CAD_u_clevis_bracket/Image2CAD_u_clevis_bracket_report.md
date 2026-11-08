# ForgeCAD Engineering Audit Report: `Image2CAD_u_clevis_bracket`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `Image2CAD_u_clevis_bracket` |
| **Input Specification Prompt** | Reconstruct the symmetric U-channel clevis bracket shown in the image with coaxial side pin holes and a bottom mounting hole. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:u_channel_bracket` |
| **Internal Self-Verification Confidence** | **98.8%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **93.68 / 100.0** |
| **Total Pipeline Execution Time** | `11783.5 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.1 | Extracted 0 standard note(s); modality=shaded_cad_render |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=u_clevis_brackets | Top RAG=u_channel_bracket | +1 additive, -2 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.5 | Synthesized 3 candidate program(s) (['parametric_compiler:u_channel_bracket', 'parametric_compiler:l_bracket_reinforced', 'parametric_compiler:rectangular_mounting_plate']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 86.9 | Winner parametric_compiler:u_channel_bracket: CADTests=100% (5/5), faces=13, holes=2 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SUCCESS` | 0.0 | Optimized score 0.946 -> 0.974 |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 165.0 | Canonicalized to center; ICP-24 IoU=91.0%, Hackathon Score=93.7 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `u_clevis_brackets` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | 3D base stock matching 2D silhouette aspect W/H=0.91 and fill ratio=0.60 |
| **Additive** | Orthogonal structural wall/legs forming bracket profile |
| **Subtractive** | Interior channel/cavity boolean cut (`outer.cut(inner)`), Through mounting/pin holes (`fc.cut_through_hole`) |
| **Patterns** | None |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `13`, Edges: `33`, Vertices: `22`, Euler $\chi$: `2`) |
| **Volume mm^3** | `66141.278 mm^3` |
| **Surface Area mm^2** | `19600.061 mm^2` |
| **Bounding Box** | Size `(80.00, 44.00, 56.16) mm` — Min `(-40.00, -22.00, -28.08)` to Max `(40.00, 22.00, 28.08)` |
| **Center of Mass** | `(-0.000, -0.000, -9.070) mm` (Symmetry X/Y/Z: `(True, True, False)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 3, `PLANE`: 10 |
| **Edge Counts by Curve Type** | `CIRCLE`: 6, `LINE`: 27 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `14.00` | `80.00` | `(1.00, 0.00, 0.00)` | `(-35.46, 0.00, 12.00)` | **Through** | `Face_5, Face_12` |
| `Hole_1` | `9.50` | `9.08` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -23.54)` | **Blind** | `Face_11` |

### Continuous Parameter Optimization (`CADFit`)

- **Evaluations:** `16` (`1806.3 ms`)
- **Objective Score:** `0.9465` $\rightarrow$ `0.9740`
- **Optimized Parameters:** `{"outer_span_x": 80.0, "width_y": 44.0, "height_z": 56.16, "wall_thickness": 9.08, "pin_hole_d": 14.0, "pin_hole_z_offset": 12.0, "base_hole_d": 9.5}`

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=66141.278, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 1 cylindrical hole(s) | 2 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 3 CYLINDER face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `74.48%` | `0.660` | `0.0404` | `11.93%` | `69.32%` | `91.30%` | **77.80** |
| **Normalized Pose** (`normalized`) | `90.60%` | `0.299` | `0.0363` | `43.94%` | `95.39%` | `95.05%` | **93.59** |
| **24-Rot + PCA ICP** (`icp_24`) | `91.02%` | `0.289` | `0.0366` | `46.50%` | `95.45%` | `94.26%` | **93.73** |

- **Volume Ratio (`V_pred / V_gt`):** `0.8379`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `0.9524`
- **Overall Hackathon Leaderboard Score:** **93.68 / 100.0**
- **Pose / Alignment Diagnostic:** `Origin or scale offset detected! Normalized IoU is 90.6%, but raw world-coord IoU is 74.5% (scale_ratio=0.95).`

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq

PARAMS = {
    "outer_span_x": 80.0,
    "width_y": 44.0,
    "height_z": 60.0,
    "wall_thickness": 10.0,
    "pin_hole_d": 14.0,
    "pin_hole_z_offset": 12.0,
    "base_hole_d": 10.0
}

def build(p=PARAMS):
    L = p["outer_span_x"]
    W = p["width_y"]
    H = p["height_z"]
    T = p["wall_thickness"]

    outer = fc.box(L, W, H, center=(0, 0, 0))
    inner_cut = fc.box(L - 2.0 * T, W + 2.0, H - T + 1.0, center=(0, 0, (T + 1.0) / 2.0))
    part = outer.cut(inner_cut)

    if p.get("pin_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(
            part,
            diameter=p["pin_hole_d"],
            center=(0.0, 0.0, p["pin_hole_z_offset"]),
            axis=(1.0, 0.0, 0.0),
        )
    if p.get("base_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(
            part,
            diameter=p["base_hole_d"],
            center=(0.0, 0.0, 0.0),
            axis=(0.0, 0.0, 1.0),
        )
    return part

result = build(PARAMS)
```
