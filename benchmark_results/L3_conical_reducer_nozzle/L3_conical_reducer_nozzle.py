import cadquery as cq

PARAMS = {
    "bottom_outer_d": 80.0,
    "top_outer_d": 44.0,
    "height": 56.0,
    "bore_diameter": 28.0
}

def build(p=PARAMS):
    h = p["height"]
    r1 = p["bottom_outer_d"] / 2.0
    r2 = p["top_outer_d"] / 2.0
    cone = cq.Solid.makeCone(r1, r2, h, pnt=cq.Vector(0, 0, -h / 2.0), dir=cq.Vector(0, 0, 1))
    part = cq.Workplane("XY").newObject([cone])
    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
