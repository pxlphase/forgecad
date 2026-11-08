import cadquery as cq

PARAMS = {
    "outer_span_x": 80.0,
    "width_y": 44.0,
    "height_z": 60.0,
    "wall_thickness": 10.0,
    "pin_hole_d": 14.0,
    "pin_hole_z_offset": 12.0,
    "base_hole_d": 10.0
}

def build(p=PARAMS):
    L = p["outer_span_x"]
    W = p["width_y"]
    H = p["height_z"]
    T = p["wall_thickness"]

    outer = fc.box(L, W, H, center=(0, 0, 0))
    inner_cut = fc.box(L - 2.0 * T, W + 2.0, H - T + 1.0, center=(0, 0, (T + 1.0) / 2.0))
    part = outer.cut(inner_cut)

    if p.get("pin_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(
            part,
            diameter=p["pin_hole_d"],
            center=(0.0, 0.0, p["pin_hole_z_offset"]),
            axis=(1.0, 0.0, 0.0),
        )
    if p.get("base_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(
            part,
            diameter=p["base_hole_d"],
            center=(0.0, 0.0, 0.0),
            axis=(0.0, 0.0, 1.0),
        )
    return part

result = build(PARAMS)
