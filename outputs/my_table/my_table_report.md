# ForgeCAD Engineering Audit Report: `my_table`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `my_table` |
| **Input Specification Prompt** | Custom gear |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `interactive_code_editor` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 4/4 (100.0%)) |
| **Hackathon Similarity Score** | **N/A (No Hidden Target Provided)** |
| **Total Pipeline Execution Time** | `2356.3 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `ForgeCADOrchestrator` | End-to-End Multimodal CAD Pipeline | `SUCCESS` | 2356.3 | Selected `interactive_code_editor` |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `general_mechanical_solid` |
| **Coordinate Datum** | Origin (0, 0, 0) at bounding-box center; principal axis +Z |
| **Primary Stock** | Centered prismatic or cylindrical base solid |
| **Additive** | None (Single Base Solid) |
| **Subtractive** | None |
| **Patterns** | None |
| **Finishing** | Sharp analytical edges |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `98`, Edges: `282`, Vertices: `188`, Euler $\chi$: `4`) |
| **Volume mm^3** | `37858.935 mm^3` |
| **Surface Area mm^2** | `13316.912 mm^2` |
| **Bounding Box** | Size `(61.50, 61.43, 25.01) mm` — Min `(-30.75, -30.72, -12.50)` to Max `(30.75, 30.72, 12.50)` |
| **Center of Mass** | `(-0.000, -0.193, -0.000) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `CYLINDER`: 25, `PLANE`: 73 |
| **Edge Counts by Curve Type** | `CIRCLE`: 50, `LINE`: 232 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `14.00` | `25.00` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -0.00)` | **Through** | `Face_8` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=37858.935, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 25 CYLINDER face(s) | **PASS** |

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
import math

PARAMS = {
    "module_m": 2.5,
    "teeth_count": 22.0,
    "face_width": 15.0,
    "hub_diameter": 28.0,
    "hub_total_height": 25.0,
    "bore_diameter": 14.0,
    "keyway_width": 5.0,
    "keyway_depth": 2.3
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
