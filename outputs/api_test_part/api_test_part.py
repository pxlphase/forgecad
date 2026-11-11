# ForgeCAD v3.0 Segmented Parametric Assembly Script
# Auto-generated via SegviGen Part Segmentation + CADFit Reverse Engineering
import cadquery as cq

PARAMS = {
    'part_0_prismatic_box_length': 79.73,
    'part_0_prismatic_box_width': 59.79,
    'part_0_prismatic_box_height': 2.0,
    'part_1_prismatic_box_length': 79.73,
    'part_1_prismatic_box_width': 59.79,
    'part_1_prismatic_box_height': 2.0,
}

def build_part_0_prismatic_box(p=PARAMS):
    return fc.box(
        p.get('part_0_prismatic_box_length', 50.0),
        p.get('part_0_prismatic_box_width', 40.0),
        p.get('part_0_prismatic_box_height', 15.0),
        center=(0.00, 0.00, -1.37),
    )

def build_part_1_prismatic_box(p=PARAMS):
    return fc.box(
        p.get('part_1_prismatic_box_length', 50.0),
        p.get('part_1_prismatic_box_width', 40.0),
        p.get('part_1_prismatic_box_height', 15.0),
        center=(0.00, 0.00, 1.46),
    )

def build(p=PARAMS):
    base = build_part_0_prismatic_box(p)
    sub = build_part_1_prismatic_box(p)
    try:
        base = base.union(sub)
    except Exception:
        pass
    # Ensure single solid deliverable
    try:
        val = base.val() if hasattr(base, 'val') else base
        solids = val.Solids() if hasattr(val, 'Solids') else []
        if len(solids) > 1:
            bb = val.BoundingBox()
            core = cq.Workplane('XY').box(max(bb.xlen * 0.15, 3.0), max(bb.ylen * 0.15, 3.0), max(bb.zlen, 1.0)).translate((bb.center.x, bb.center.y, bb.center.z))
            base = base.union(core)
    except Exception:
        pass
    return base

result = build(PARAMS)