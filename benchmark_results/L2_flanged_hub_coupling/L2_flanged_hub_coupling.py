import cadquery as cq

PARAMS = {
    "flange_diameter": 110.0,
    "flange_thickness": 14.0,
    "hub_diameter": 56.0,
    "hub_height": 30.0,
    "bore_diameter": 30.0,
    "bolt_circle_d": 76.0,
    "bolt_hole_d": 10.0,
    "bolt_count": 6.0
}

def build(p=PARAMS):
    total_h = p["flange_thickness"] + p["hub_height"]
    z0 = -total_h / 2.0
    flange = fc.cylinder(
        radius=p["flange_diameter"] / 2.0,
        height=p["flange_thickness"],
        center=(0, 0, z0),
        centered=False,
    )
    if p.get("hub_height", 0.0) > 0.1 and p.get("hub_diameter", 0.0) > 0.1:
        hub = fc.cylinder(
            radius=p["hub_diameter"] / 2.0,
            height=total_h,
            center=(0, 0, z0),
            centered=False,
        )
        part = flange.union(hub)
    else:
        part = flange

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))

    if int(p.get("bolt_count", 0)) > 0 and p.get("bolt_hole_d", 0.0) > 0.2:
        part = fc.polar_holes(
            part,
            bolt_circle_diameter=p["bolt_circle_d"],
            hole_diameter=p["bolt_hole_d"],
            count=int(p["bolt_count"]),
            center=(0, 0, 0),
        )
    return part

result = build(PARAMS)
