# ForgeCAD Engineering Audit Report: `funnel_part`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `funnel_part` |
| **Input Specification Prompt** | Create a conical funnel with top outer diameter 90 mm, spout diameter 22 mm, total height 85 mm, and wall thickness 3.5 mm. |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `freeform_csg:funnel_or_hopper` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 4/4 (100.0%)) |
| **Hackathon Similarity Score** | **N/A (No Hidden Target Provided)** |
| **Total Pipeline Execution Time** | `1034.7 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `MetrologyAndStandardsSubAgent` | 2D CV Metrology & Engineering Standards KB | `SUCCESS` | 0.2 | Extracted 0 standard note(s); modality=text_only |
| `TopologyPlannerSubAgent` | CSG Feature Tree & Datum Architect | `SUCCESS` | 0.4 | Family=conical_reducers | Top RAG=conical_reducer_bushing | +1 additive, -0 subtractive, 0 pattern(s) |
| `ParametricSynthesisSubAgent` | Multi-Candidate Parametric Code Synthesis | `SUCCESS` | 0.5 | Synthesized 2 candidate program(s) (['freeform_csg:funnel_or_hopper', 'parametric_compiler:conical_reducer_bushing']) |
| `BRepVerificationAndRepairSubAgent` | OpenCascade Sandbox & Executable CADTests Critic | `SUCCESS` | 145.1 | Winner freeform_csg:funnel_or_hopper: CADTests=100% (4/4), faces=10, holes=2 |
| `CADFitOptimizationSubAgent` | Derivative-Free Continuous Parameter Optimizer | `SKIPPED` | 0.0 | Direct parametric match (no continuous shift required) |
| `PoseCanonicalizerAndJudgeSubAgent` | Origin/Scale Canonicalizer & 24-Octahedral ICP Judge | `SUCCESS` | 0.0 | Canonicalized to center; Confidence=100.0% |

## 3. CSG Feature Decomposition Plan

| CSG Stage / Attribute | Specification |
| :--- | :--- |
| **Part Family** | `conical_reducers` |
| **Coordinate Datum** | Bounding-box center at global origin (0, 0, 0); primary extrusion/revolve axis along +Z; right-handed millimeter (mm) coordinate system |
| **Primary Stock** | Conical frustum solid (`cq.Solid.makeCone`) centered on Z axis |
| **Additive** | Orthogonal structural wall/legs forming bracket profile |
| **Subtractive** | None |
| **Patterns** | None |
| **Finishing** | Preserve crisp analytical B-Rep edges (no unrequested fillets) |
| **Standards** | Direct metric specification (mm) |

## 4. Exact OpenCascade B-Rep Topology Audit

| B-Rep Property | Measured Value |
| :--- | :--- |
| **Valid B-Rep (`BRepCheck_Analyzer`)** | `True` |
| **Watertight Manifold** | `True` |
| **Solids** | `1` (Shells: `1`, Faces: `10`, Edges: `16`, Vertices: `10`, Euler $\chi$: `4`) |
| **Volume mm^3** | `43830.501 mm^3` |
| **Surface Area mm^2** | `30310.428 mm^2` |
| **Bounding Box** | Size `(90.03, 90.00, 85.22) mm` — Min `(-45.01, -45.00, -42.61)` to Max `(45.01, 45.00, 42.61)` |
| **Center of Mass** | `(-0.000, 0.000, 13.258) mm` (Symmetry X/Y/Z: `(True, True, False)`) |
| **Face Counts by Surface Type** | `CONE`: 2, `CYLINDER`: 4, `PLANE`: 4 |
| **Edge Counts by Curve Type** | `CIRCLE`: 10, `LINE`: 6 |

### Detected Cylindrical Holes

| Hole ID | Diameter (mm) | Depth (mm) | Axis `(ux, uy, uz)` | Axial Center `(x, y, z)` | Through / Blind Status | B-Rep Faces |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Hole_0` | `15.00` | `25.20` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, -30.01)` | **Blind (Counterbore)** | `Face_4` |
| `Hole_1` | `83.00` | `14.13` | `(0.00, 0.00, 1.00)` | `(0.00, 0.00, 35.54)` | **Blind (Counterbore)** | `Face_9` |

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=43830.501, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |
| `has_curved_fillet_or_taper_surfaces` | `WARNING` | >= 1 curved/fillet/taper face (CYLINDER/CONE/TORUS/BSPLINE) | 6 face(s) | **PASS** |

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
    "top_diameter": 90.0,
    "rim_height": 11.9,
    "cone_height": 47.6,
    "spout_diameter": 22.0,
    "spout_length": 25.5,
    "wall_thickness": 3.5
}

def build(p=PARAMS):
    r_top = p["top_diameter"] / 2.0
    r_spout = max(p["spout_diameter"] / 2.0, 4.0)
    w = min(p["wall_thickness"], r_spout * 0.45)
    rim_h = p["rim_height"]
    cone_h = p["cone_height"]
    spout_l = p["spout_length"]

    z0 = -(rim_h + cone_h + spout_l) / 2.0
    z_cone_bot = z0 + spout_l
    z_cone_top = z_cone_bot + cone_h

    # Outer shell: spout tube + conical frustum + upper cylindrical rim
    spout_out = fc.cylinder(
        radius=r_spout,
        height=spout_l + 0.5,
        center=(0.0, 0.0, z0 + (spout_l + 0.5) / 2.0),
        centered=True,
    )
    cone_out_solid = cq.Solid.makeCone(
        r_spout,
        r_top,
        cone_h + 0.4,
        cq.Vector(0.0, 0.0, z_cone_bot - 0.2),
        cq.Vector(0.0, 0.0, 1.0),
    )
    cone_out = cq.Workplane("XY").newObject([cone_out_solid])
    rim_out = fc.cylinder(
        radius=r_top,
        height=rim_h + 0.4,
        center=(0.0, 0.0, z_cone_top + (rim_h + 0.4) / 2.0 - 0.2),
        centered=True,
    )
    outer = spout_out.union(cone_out).union(rim_out)

    # Inner through-channel: inner cone + inner rim + through-bore along spout
    cone_in_solid = cq.Solid.makeCone(
        max(r_spout - w, 1.5),
        max(r_top - w, 3.0),
        cone_h + 0.6,
        cq.Vector(0.0, 0.0, z_cone_bot - 0.3),
        cq.Vector(0.0, 0.0, 1.0),
    )
    cone_in = cq.Workplane("XY").newObject([cone_in_solid])
    rim_in = fc.cylinder(
        radius=max(r_top - w, 3.0),
        height=rim_h + 4.0,
        center=(0.0, 0.0, z_cone_top + rim_h / 2.0),
        centered=True,
    )
    part = outer.cut(cone_in).cut(rim_in)
    part = fc.cut_through_hole(part, diameter=max(r_spout - w, 1.5) * 2.0, center=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0))
    return part

result = build(PARAMS)
```
