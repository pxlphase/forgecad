import cadquery as cq
import math

PARAMS = {
    "module_m": 2.5,
    "teeth_count": 22.0,
    "face_width": 15.0,
    "hub_diameter": 28.0,
    "hub_total_height": 25.0,
    "bore_diameter": 14.0,
    "keyway_width": 5.0,
    "keyway_depth": 2.3
}

def build(p=PARAMS):
    m = max(0.4, float(p["module_m"]))
    z = max(6, int(round(p["teeth_count"])))
    fw = float(p["face_width"])
    outer_d = m * (z + 2.0)
    root_d = max(m * (z - 2.5), m * 2.0)
    root_r = root_d / 2.0
    outer_r = outer_d / 2.0
    tooth_thickness = 1.5708 * m
    tooth_len = (outer_r - root_r) + 0.6 * m
    r_mid = root_r - 0.3 * m + tooth_len / 2.0

    part = fc.cylinder(radius=root_r, height=fw, center=(0, 0, 0), centered=True)
    for i in range(z):
        ang_deg = i * (360.0 / z)
        ang_rad = math.radians(ang_deg)
        cx = r_mid * math.cos(ang_rad)
        cy = r_mid * math.sin(ang_rad)
        tooth = (
            cq.Workplane("XY")
            .box(tooth_len, tooth_thickness, fw)
            .rotate((0, 0, 0), (0, 0, 1), ang_deg)
            .translate((cx, cy, 0.0))
        )
        part = part.union(tooth)

    hub_h = max(fw, float(p.get("hub_total_height", fw)))
    if p.get("hub_diameter", 0.0) > 0.2 and hub_h > fw:
        hub = fc.cylinder(radius=p["hub_diameter"] / 2.0, height=hub_h, center=(0, 0, 0), centered=True)
        part = part.union(hub)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
        if p.get("keyway_width", 0.0) > 0.1 and p.get("keyway_depth", 0.0) > 0.1:
            kw_box = fc.box(
                p["keyway_width"],
                p["bore_diameter"] / 2.0 + p["keyway_depth"],
                hub_h + 1.0,
                center=(0.0, p["bore_diameter"] / 2.0 + p["keyway_depth"] / 2.0, 0.0),
            )
            part = part.cut(kw_box)
    return part

result = build(PARAMS)
