# ForgeCAD Engineering Audit Report: `L4_spur_gear_keyway`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `L4_spur_gear_keyway` |
| **Input Specification Prompt** | Design a spur gear with module 2, 18 teeth, face width 12 mm, hub diameter 24 mm, total height 22 mm, central bore diameter 12 mm, and a DIN 6885 keyway slot. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `parametric_compiler:spur_gear_with_keyway` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 5/5 (100.0%)) |
| **Hackathon Similarity Score** | **95.37 / 100.0** |
| **Total Pipeline Execution Time** | `2338.7 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.6 | Extracted 2 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=gears_and_power_transmission | Top RAG=spur_gear_with_keyway | +2 additive, -3 subtractive, 1 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.7 | Synthesized 3 candidate program(s) (['parametric_compiler:spur_gear_with_keyway', 'parametric_compiler:flanged_pipe_coupling', 'parametric_compiler:slotted_adjustment_link']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 1271.9 | Winner parametric_compiler:spur_gear_with_keyway: CADTests=100% (5/5), faces=82, holes=1 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 159.5 | Canonicalized to center; ICP-24 IoU=95.8%, Hackathon Score=95.4 |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `gears_and_power_transmission` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Coaxial cylindrical stock (`fc.cylinder`) centered on Z axis |
| **Additive** | Raised coaxial cylindrical boss/hub unioned to base stock, Radial involute/trapezoidal gear teeth unioned around pitch circle |
| **Subtractive** | Central axial through-bore (`fc.cut_through_hole` with EPS=0.02mm overcut), Axial keyway / D-shaft flat cutout intersecting bore or shaft, Elongated stadium slot / T-slot channel cutout |
| **Patterns** | Circular polar array of radial teeth/features (`360 / N` angular pitch) |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | ISO Spur Gear (M2_Z18): module=2.0mm, teeth=18, pitch Ø=36.0mm, outer Ø=40.0mm, root Ø=31.0mm, tooth thickness=3.1416mm.; Standard DIN 6885 Keyway (bore Ø=12.0mm, range 10-12mm): width=4.0mm, hub depth=1.8mm, shaft depth=2.5mm. |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `82`, Edges: `234`, Vertices: `156`, Euler $\chi$: `4`) |
| **Volume mm^3** | `14139.434 mm^3` |
| **Surface Area mm^2** | `7036.962 mm^2` |
| **Bounding Box** | Size `(41.20, 41.12, 22.01) mm` — Min `(-20.60, -20.56, -11.00)` to Max `(20.60, 20.56, 11.00)` |
| **Center of Mass** | `(0.000, -0.255, 0.000) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 21, `PLANE`: 61 |
| **Edge Counts by Curve Type** | `CIRCLE`: 42, `LINE`: 192 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `12.00` | `22.00` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -0.00)` | **Through** | `Face_8` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=14139.434, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `min_cylindrical_hole_count` | `ERROR` | >= 1 cylindrical hole(s) | 1 cylindrical hole(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 21 CYLINDER face(s) | **PASS** |

## 6. Multi-Regime Hidden-Target Geometric Similarity Table

| Regime | Volumetric IoU | Chamfer L2 x10^3 | Hausdorff | F-Score @ 1% | F-Score @ 2% | Normal Consistency | GMS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw World** (`raw`) | `100.00%` | `0.305` | `0.0343` | `47.77%` | `92.89%` | `90.23%` | **96.59** |
| **Normalized Pose** (`normalized`) | `100.00%` | `0.305` | `0.0343` | `47.77%` | `92.89%` | `90.23%` | **96.59** |
| **24-Rot + PCA ICP** (`icp_24`) | `95.83%` | `0.319` | `0.0338` | `45.04%` | `92.53%` | `89.89%` | **94.56** |

- **Volume Ratio (`V_pred / V_gt`):** `1.0000`
- **Bounding-Box Scale Ratio (`MaxExt_pred / MaxExt_gt`):** `1.0000`
- **Overall Hackathon Leaderboard Score:** **95.37 / 100.0**

## 7. Final Parameterized `CadQuery` Code

```python
import cadquery as cq
import math

PARAMS = {
    "module_m": 2.0,
    "teeth_count": 18.0,
    "face_width": 12.0,
    "hub_diameter": 24.0,
    "hub_total_height": 22.0,
    "bore_diameter": 12.0,
    "keyway_width": 4.0,
    "keyway_depth": 1.8
}

def build(p=PARAMS):
    m = max(0.4, float(p["module_m"]))
    z = max(6, int(round(p["teeth_count"])))
    fw = float(p["face_width"])
    outer_d = m * (z + 2.0)
    root_d = max(m * (z - 2.5), m * 2.0)
    root_r = root_d / 2.0
    outer_r = outer_d / 2.0
    tooth_thickness = 1.5708 * m
    tooth_len = (outer_r - root_r) + 0.6 * m
    r_mid = root_r - 0.3 * m + tooth_len / 2.0

    part = fc.cylinder(radius=root_r, height=fw, center=(0, 0, 0), centered=True)
    for i in range(z):
        ang_deg = i * (360.0 / z)
        ang_rad = math.radians(ang_deg)
        cx = r_mid * math.cos(ang_rad)
        cy = r_mid * math.sin(ang_rad)
        tooth = (
            cq.Workplane("XY")
            .box(tooth_len, tooth_thickness, fw)
            .rotate((0, 0, 0), (0, 0, 1), ang_deg)
            .translate((cx, cy, 0.0))
        )
        part = part.union(tooth)

    hub_h = max(fw, float(p.get("hub_total_height", fw)))
    if p.get("hub_diameter", 0.0) > 0.2 and hub_h > fw:
        hub = fc.cylinder(radius=p["hub_diameter"] / 2.0, height=hub_h, center=(0, 0, 0), centered=True)
        part = part.union(hub)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
        if p.get("keyway_width", 0.0) > 0.1 and p.get("keyway_depth", 0.0) > 0.1:
            kw_box = fc.box(
                p["keyway_width"],
                p["bore_diameter"] / 2.0 + p["keyway_depth"],
                hub_h + 1.0,
                center=(0.0, p["bore_diameter"] / 2.0 + p["keyway_depth"] / 2.0, 0.0),
            )
            part = part.cut(kw_box)
    return part

result = build(PARAMS)
```
