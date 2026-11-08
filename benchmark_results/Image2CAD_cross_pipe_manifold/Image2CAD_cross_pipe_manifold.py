import cadquery as cq

PARAMS = {
    "arm_span": 80.0,
    "outer_diameter": 32.0,
    "inner_bore_d": 20.0
}

def build(p=PARAMS):
    ro = p["outer_diameter"] / 2.0
    span = p["arm_span"]
    cx = fc.cylinder(ro, span, center=(0, 0, 0), axis=(1, 0, 0), centered=True)
    cy = fc.cylinder(ro, span, center=(0, 0, 0), axis=(0, 1, 0), centered=True)
    part = cx.union(cy)
    if p.get("inner_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(1, 0, 0))
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(0, 1, 0))
    return part

result = build(PARAMS)
