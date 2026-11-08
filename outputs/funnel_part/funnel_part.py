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
