# ForgeCAD Engineering Audit Report: `hex_bolt`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `hex_bolt` |
| **Input Specification Prompt** | Create a hex head bolt with head across flats 24 mm, head height 10 mm, cylindrical shaft diameter 14 mm, and shaft length 50 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `freeform_csg:bolt_or_screw` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 4/4 (100.0%)) |
| **Hackathon Similarity Score** | **N/A (No Hidden Target Provided)** |
| **Total Pipeline Execution Time** | `726.5 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.1 | Extracted 0 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=pipe_manifolds | Top RAG=hex_flange_nut_spacer | +1 additive, -2 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.6 | Synthesized 2 candidate program(s) (['freeform_csg:bolt_or_screw', 'parametric_compiler:hex_flange_nut_spacer']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 57.0 | Winner freeform_csg:bolt_or_screw: CADTests=100% (4/4), faces=11, holes=0 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 0.0 | Canonicalized to center; Confidence=100.0% |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `pipe_manifolds` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Coaxial cylindrical stock (`fc.cylinder`) centered on Z axis |
| **Additive** | Orthogonal intersecting cylindrical pipe arms along X and Y axes |
| **Subtractive** | Axial keyway / D-shaft flat cutout intersecting bore or shaft, Through mounting/pin holes (`fc.cut_through_hole`) |
| **Patterns** | None |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `11`, Edges: `23`, Vertices: `15`, Euler $\chi$: `3`) |
| **Volume mm^3** | `11436.223 mm^3` |
| **Surface Area mm^2** | `3631.390 mm^2` |
| **Bounding Box** | Size `(24.00, 20.78, 60.01) mm` — Min `(-12.00, -10.39, -30.01)` to Max `(12.00, 10.39, 30.01)` |
| **Center of Mass** | `(-0.000, 0.000, 5.016) mm` (Symmetry X/Y/Z: `(True, True, False)`) |
| **Face Counts by Surface Type** | `CONE`: 1, `CYLINDER`: 1, `PLANE`: 9 |
| **Edge Counts by Curve Type** | `CIRCLE`: 3, `LINE`: 20 |

### Detected Cylindrical Holes

*No internal cylindrical holes detected in B-Rep solid.*

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=11436.223, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `has_cylindrical_surfaces` | `ERROR` | >= 1 CYLINDER face | 1 CYLINDER face(s) | **PASS** |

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
    "head_diameter": 24.0,
    "head_height": 10.0,
    "shaft_diameter": 14.0,
    "shaft_length": 50.0,
    "is_hex_head": 1.0,
    "socket_diameter": 0.0,
    "tip_chamfer": 1.5
}

def build(p=PARAMS):
    hd = p["head_diameter"]
    hh = p["head_height"]
    sd = p["shaft_diameter"]
    sl = p["shaft_length"]

    shank = fc.cylinder(radius=sd / 2.0, height=sl, center=(0.0, 0.0, -hh / 2.0), centered=True)
    z_head_base = sl / 2.0 - hh / 2.0 - 0.2
    if p.get("is_hex_head", 1.0) > 0.5:
        head = (
            cq.Workplane("XY")
            .workplane(offset=z_head_base)
            .polygon(6, hd)
            .extrude(hh + 0.2)
        )
    else:
        head = fc.cylinder(
            radius=hd / 2.0,
            height=hh + 0.2,
            center=(0.0, 0.0, z_head_base + (hh + 0.2) / 2.0),
            centered=True,
        )
    part = shank.union(head)

    if p.get("socket_diameter", 0.0) > 0.5:
        z_top = z_head_base + hh + 0.2
        sock_depth = hh * 0.65
        sock = (
            cq.Workplane("XY")
            .workplane(offset=z_top - sock_depth)
            .polygon(6, p["socket_diameter"])
            .extrude(sock_depth + 1.0)
        )
        part = part.cut(sock)

    if p.get("tip_chamfer", 0.0) > 0.1:
        part = part.edges("<Z").chamfer(min(p["tip_chamfer"], sd * 0.25))
    return part

result = build(PARAMS)
```
