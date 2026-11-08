import cadquery as cq

PARAMS = {
    "outer_diameter": 80.0,
    "height": 95.0,
    "wall_thickness": 5.0,
    "handle_radius": 26.6,
    "handle_tube_r": 4.5,
    "has_handle": 1.0
}

def build(p=PARAMS):
    r_out = p["outer_diameter"] / 2.0
    h = p["height"]
    w = min(p["wall_thickness"], r_out * 0.45)
    outer = fc.cylinder(radius=r_out, height=h, center=(0, 0, 0), centered=True)
    if p.get("has_handle", 1.0) > 0.5:
        hr = p["handle_radius"]
        tr = p["handle_tube_r"]
        torus = cq.Workplane("XZ").newObject([
            cq.Solid.makeTorus(hr, tr, cq.Vector(r_out - w * 0.3, 0, 0), cq.Vector(0, 1, 0))
        ])
        outer = outer.union(torus)
    inner = fc.cylinder(
        radius=r_out - w,
        height=h - w + 1.0,
        center=(0.0, 0.0, w / 2.0 + 0.5),
        centered=True,
    )
    part = outer.cut(inner)
    return part

result = build(PARAMS)
