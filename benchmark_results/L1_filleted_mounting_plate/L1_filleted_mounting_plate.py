import cadquery as cq

PARAMS = {
    "length": 120.0,
    "width": 80.0,
    "thickness": 12.0,
    "corner_fillet": 6.0,
    "hole_spacing_x": 90.0,
    "hole_spacing_y": 50.0,
    "mount_hole_d": 10.0,
    "center_bore_d": 22.0
}

def build(p=PARAMS):
    part = fc.box(p["length"], p["width"], p["thickness"], center=(0, 0, 0))
    if p.get("corner_fillet", 0.0) > 0.2:
        part = part.edges("|Z").fillet(p["corner_fillet"])
    if p.get("mount_hole_d", 0.0) > 0.2:
        part = fc.rect_holes(
            part,
            hole_diameter=p["mount_hole_d"],
            x_spacing=p["hole_spacing_x"],
            y_spacing=p["hole_spacing_y"],
            nx=2,
            ny=2,
            center=(0, 0, 0),
        )
    if p.get("center_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_bore_d"], center=(0, 0, 0))
    return part

result = build(PARAMS)
