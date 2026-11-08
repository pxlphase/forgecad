import cadquery as cq

PARAMS = {
    "base_length": 120.0,
    "base_width": 44.0,
    "base_height": 16.0,
    "boss_outer_d": 60.0,
    "boss_height": 42.0,
    "through_bore_d": 26.0,
    "counterbore_d": 42.0,
    "counterbore_depth": 12.0,
    "bolt_spacing_x": 92.0,
    "bolt_hole_d": 11.0
}

def build(p=PARAMS):
    z0 = -p["boss_height"] / 2.0
    base = fc.box(
        p["base_length"],
        p["base_width"],
        p["base_height"],
        center=(0.0, 0.0, z0 + p["base_height"] / 2.0),
    )
    boss = fc.cylinder(
        radius=p["boss_outer_d"] / 2.0,
        height=p["boss_height"],
        center=(0.0, 0.0, z0),
        centered=False,
    )
    part = base.union(boss)
    part = fc.cut_counterbore_global(
        part,
        hole_diameter=p["through_bore_d"],
        cbore_diameter=p["counterbore_d"],
        cbore_depth=p["counterbore_depth"],
        surface_point=(0.0, 0.0, z0 + p["boss_height"]),
        inward_normal=(0.0, 0.0, -1.0),
    )
    if p.get("bolt_hole_d", 0.0) > 0.2:
        part = fc.rect_holes(
            part,
            hole_diameter=p["bolt_hole_d"],
            x_spacing=p["bolt_spacing_x"],
            y_spacing=0.0,
            nx=2,
            ny=1,
            center=(0.0, 0.0, 0.0),
        )
    return part

result = build(PARAMS)
