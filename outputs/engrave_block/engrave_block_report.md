# ForgeCAD Engineering Audit Report: `engrave_block`

## 1. Executive Summary Banner

| Metric | Value |
| :--- | :--- |
| **Part Identifier** | `engrave_block` |
| **Input Specification Prompt** | Interactive CAD Edit (direct_op:emboss_text) |
| **Verification Status** | **VERIFIED PASS** |
| **Selected Backend / Template** | `direct_op:emboss_text` |
| **Internal Self-Verification Confidence** | **100.0%** (`CADTests`: 3/3 (100.0%)) |
| **Hackathon Similarity Score** | **N/A (No Hidden Target Provided)** |
| **Total Pipeline Execution Time** | `1204.3 ms` |

## 2. Sub-Agent Execution Telemetry Table

| Agent | Role | Status | Time (ms) | Summary |
| :--- | :--- | :---: | :---: | :--- |
| `ForgeCADOrchestrator` | End-to-End Multimodal CAD Pipeline | `SUCCESS` | 1204.3 | Selected `direct_op:emboss_text` |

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
| **Solids** | `1` (Shells: `1`, Faces: `36`, Edges: `96`, Vertices: `64`, Euler $\chi$: `4`) |
| **Volume mm^3** | `108079.789 mm^3` |
| **Surface Area mm^2** | `16954.593 mm^2` |
| **Bounding Box** | Size `(90.00, 60.00, 22.15) mm` — Min `(-45.00, -30.00, -11.08)` to Max `(45.00, 30.00, 11.08)` |
| **Center of Mass** | `(0.000, 0.000, -1.068) mm` (Symmetry X/Y/Z: `(True, True, True)`) |
| **Face Counts by Surface Type** | `OTHER`: 16, `PLANE`: 20 |
| **Edge Counts by Curve Type** | `BSPLINE`: 16, `LINE`: 64, `OTHER`: 16 |

### Detected Cylindrical Holes

*No internal cylindrical holes detected in B-Rep solid.*

## 5. Executable `CADTests` Unit Test Table

| Test Name | Severity | Expected | Actual | Pass/Fail |
| :--- | :---: | :--- | :--- | :---: |
| `valid_brep_topology` | `CRITICAL` | True (BRepCheck_Analyzer valid) | True | **PASS** |
| `positive_solid_volume` | `CRITICAL` | volume >= 0.001 | volume=108079.789, watertight=True | **PASS** |
| `connected_solid_count` | `CRITICAL` | 1 connected solid(s) | 1 solid(s) | **PASS** |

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
    "base_type": 0.0,
    "dim_x_or_d": 90.0,
    "dim_y": 60.0,
    "height_z": 20.0,
    "top_cone_d": 49.5,
    "center_cut_d": 0.0,
    "has_hex_cut": 0.0,
    "has_square_pocket": 0.0,
    "has_top_boss": 0.0,
    "top_boss_d": 30.0,
    "top_boss_h": 12.0,
    "has_cross_hole": 0.0,
    "cross_hole_d": 7.0,
    "has_slot": 0.0,
    "slot_width": 13.2,
    "corner_hole_count": 0.0,
    "corner_hole_d": 6.0,
    "polar_hole_count": 0.0,
    "fillet_radius": 0.0,
    "chamfer_size": 0.0,
    "feat1_text_size": 12.0,
    "feat1_text_height": 2.0,
}

def build(p=PARAMS):
    btype = int(round(p.get("base_type", 0.0)))
    dx = p["dim_x_or_d"]
    dy = p["dim_y"]
    dz = p["height_z"]

    if btype == 1:
        part = fc.cylinder(radius=dx / 2.0, height=dz, center=(0, 0, 0), centered=True)
    elif btype == 2:
        cone = cq.Solid.makeCone(dx / 2.0, p["top_cone_d"] / 2.0, dz, cq.Vector(0, 0, -dz / 2.0), cq.Vector(0, 0, 1))
        part = cq.Workplane("XY").newObject([cone])
    else:
        part = fc.box(dx, dy, dz, center=(0, 0, 0))

    if p.get("has_top_boss", 0.0) > 0.5:
        boss = fc.cylinder(
            radius=p["top_boss_d"] / 2.0,
            height=p["top_boss_h"] + 0.5,
            center=(0.0, 0.0, dz / 2.0 + p["top_boss_h"] / 2.0 - 0.25),
            centered=True,
        )
        part = part.union(boss)

    total_z = dz + (p["top_boss_h"] if p.get("has_top_boss", 0.0) > 0.5 else 0.0)

    if p.get("has_hex_cut", 0.0) > 0.5 and p.get("center_cut_d", 0.0) > 0.2:
        hex_cut = cq.Workplane("XY").polygon(6, p["center_cut_d"]).extrude(total_z + 4.0, both=True)
        part = part.cut(hex_cut)
    elif p.get("has_square_pocket", 0.0) > 0.5 and p.get("center_cut_d", 0.0) > 0.2:
        sq_cut = fc.box(p["center_cut_d"], p["center_cut_d"], dz * 0.7, center=(0.0, 0.0, dz * 0.2))
        part = part.cut(sq_cut)
    elif p.get("center_cut_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_cut_d"], center=(0, 0, 0), axis=(0, 0, 1))

    if p.get("has_cross_hole", 0.0) > 0.5 and p.get("cross_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["cross_hole_d"], center=(0, 0, 0), axis=(1, 0, 0))

    if p.get("has_slot", 0.0) > 0.5 and p.get("slot_width", 0.0) > 0.2:
        slot_box = fc.box(dx + 4.0, p["slot_width"], dz * 0.5, center=(0.0, 0.0, dz * 0.3))
        part = part.cut(slot_box)

    if int(round(p.get("corner_hole_count", 0.0))) >= 4 and btype == 0:
        part = fc.rect_holes(
            part,
            hole_diameter=p["corner_hole_d"],
            x_spacing=dx * 0.76,
            y_spacing=dy * 0.76,
            nx=2,
            ny=2,
            center=(0, 0, 0),
        )

    if int(round(p.get("polar_hole_count", 0.0))) >= 3:
        part = fc.polar_holes(
            part,
            bolt_circle_diameter=min(dx, dy) * 0.68,
            hole_diameter=p["corner_hole_d"],
            count=int(round(p["polar_hole_count"])),
            center=(0, 0, 0),
        )

    if p.get("fillet_radius", 0.0) > 0.2:
        part = part.edges("|Z").fillet(p["fillet_radius"])
    elif p.get("chamfer_size", 0.0) > 0.2:
        part = part.edges(">Z").chamfer(p["chamfer_size"])

    return part

result = build(PARAMS)
def _apply_feature_1(part, p):
    return fc.emboss_text(
        part,
        text='V2',
        font_size=float(p.get("feat1_text_size", 12.0)),
        height=float(p.get("feat1_text_height", 2.0)),
        center=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        face='top',
    )


if "build" in globals() and callable(build):
    _prev_build_1 = build

    def build(p=PARAMS):
        return _apply_feature_1(_prev_build_1(p), p)

    result = build(PARAMS)
else:
    _base_obj_1 = (
        result
        if "result" in globals()
        else (
            part
            if "part" in globals()
            else (
                model
                if "model" in globals()
                else (
                    solid
                    if "solid" in globals()
                    else (shape if "shape" in globals() else r)
                )
            )
        )
    )
    if isinstance(_base_obj_1, cq.Shape):
        _base_obj_1 = cq.Workplane("XY").newObject([_base_obj_1])

    def build(p=PARAMS):
        return _apply_feature_1(_base_obj_1, p)

    result = build(PARAMS)
```
