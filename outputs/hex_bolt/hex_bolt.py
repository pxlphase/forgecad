import cadquery as cq

PARAMS = {
    "head_diameter": 24.0,
    "head_height": 10.0,
    "shaft_diameter": 14.0,
    "shaft_length": 50.0,
    "is_hex_head": 1.0,
    "socket_diameter": 0.0,
    "tip_chamfer": 1.5
}

def build(p=PARAMS):
    hd = p["head_diameter"]
    hh = p["head_height"]
    sd = p["shaft_diameter"]
    sl = p["shaft_length"]

    shank = fc.cylinder(radius=sd / 2.0, height=sl, center=(0.0, 0.0, -hh / 2.0), centered=True)
    z_head_base = sl / 2.0 - hh / 2.0 - 0.2
    if p.get("is_hex_head", 1.0) > 0.5:
        head = (
            cq.Workplane("XY")
            .workplane(offset=z_head_base)
            .polygon(6, hd)
            .extrude(hh + 0.2)
        )
    else:
        head = fc.cylinder(
            radius=hd / 2.0,
            height=hh + 0.2,
            center=(0.0, 0.0, z_head_base + (hh + 0.2) / 2.0),
            centered=True,
        )
    part = shank.union(head)

    if p.get("socket_diameter", 0.0) > 0.5:
        z_top = z_head_base + hh + 0.2
        sock_depth = hh * 0.65
        sock = (
            cq.Workplane("XY")
            .workplane(offset=z_top - sock_depth)
            .polygon(6, p["socket_diameter"])
            .extrude(sock_depth + 1.0)
        )
        part = part.cut(sock)

    if p.get("tip_chamfer", 0.0) > 0.1:
        part = part.edges("<Z").chamfer(min(p["tip_chamfer"], sd * 0.25))
    return part

result = build(PARAMS)
