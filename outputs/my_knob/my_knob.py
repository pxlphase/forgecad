import cadquery as cq
import math

PARAMS = {
    "outer_diameter": 64.0,
    "thickness": 18.0,
    "lobe_count": 6,
    "lobe_diameter": 20.48,
    "hub_diameter": 33.28,
    "hub_height": 26.1,
    "bore_diameter": 10.0
}

def build(p=PARAMS):
    R = p["outer_diameter"] / 2.0
    h = p["thickness"]
    n = max(3, int(round(p["lobe_count"])))
    lobe_r = p["lobe_diameter"] / 2.0
    core_r = max(R - lobe_r * 0.55, lobe_r)

    part = fc.cylinder(radius=core_r, height=h, center=(0, 0, 0), centered=True)
    for i in range(n):
        ang = math.radians(i * 360.0 / n)
        cx = core_r * math.cos(ang)
        cy = core_r * math.sin(ang)
        lobe = fc.cylinder(radius=lobe_r, height=h, center=(cx, cy, 0.0), centered=True)
        part = part.union(lobe)

    if p.get("hub_diameter", 0.0) > 0.2:
        hub = fc.cylinder(radius=p["hub_diameter"] / 2.0, height=p["hub_height"], center=(0, 0, 0), centered=True)
        part = part.union(hub)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
