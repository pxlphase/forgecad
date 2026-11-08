import cadquery as cq

PARAMS = {
    "base_length": 80.0,
    "width": 56.0,
    "vertical_height": 70.0,
    "thickness": 10.0,
    "base_hole_d": 9.0,
    "wall_hole_d": 9.0,
    "hole_count_per_leg": 2,
    "hole_spacing": 28.0,
    "rib_thickness": 10.0
}

def build(p=PARAMS):
    L = p["base_length"]
    W = p["width"]
    H = p["vertical_height"]
    T = p["thickness"]

    # Base leg along X in [-L/2, +L/2], Y in [-W/2, +W/2], Z in [-H/2, -H/2 + T]
    base = fc.box(L, W, T, center=(0.0, 0.0, -H / 2.0 + T / 2.0))
    # Vertical leg at X in [-L/2, -L/2 + T], Y in [-W/2, +W/2], Z in [-H/2, +H/2]
    wall = fc.box(T, W, H, center=(-L / 2.0 + T / 2.0, 0.0, 0.0))
    part = base.union(wall)

    if p.get("rib_thickness", 0.0) > 0.5:
        rt = p["rib_thickness"]
        pts = [
            (-L / 2.0 + T, -H / 2.0 + T),
            (L / 2.0 - T * 0.5, -H / 2.0 + T),
            (-L / 2.0 + T, H / 2.0 - T * 0.5),
        ]
        rib = (
            cq.Workplane("XZ")
            .polyline(pts)
            .close()
            .extrude(rt / 2.0, both=True)
        )
        part = part.union(rib)

    n_holes = int(p.get("hole_count_per_leg", 2))
    x_hole_base = (-L / 2.0 + T + L / 2.0) / 2.0
    z_hole_wall = (-H / 2.0 + T + H / 2.0) / 2.0

    if p.get("base_hole_d", 0.0) > 0.2 and n_holes > 0:
        part = fc.rect_holes(
            part,
            hole_diameter=p["base_hole_d"],
            x_spacing=0.0,
            y_spacing=p["hole_spacing"],
            nx=1,
            ny=n_holes,
            center=(x_hole_base, 0.0, 0.0),
            axis=(0, 0, 1),
        )
    if p.get("wall_hole_d", 0.0) > 0.2 and n_holes > 0:
        part = fc.rect_holes(
            part,
            hole_diameter=p["wall_hole_d"],
            x_spacing=p["hole_spacing"],
            y_spacing=0.0,
            nx=n_holes,
            ny=1,
            center=(0.0, 0.0, z_hole_wall),
            axis=(1, 0, 0),
        )
        # Note: for wall along Y, space holes along Y
        if n_holes > 1:
            part = base.union(wall)
            if p.get("rib_thickness", 0.0) > 0.5:
                rt = p["rib_thickness"]
                pts = [
                    (-L / 2.0 + T, -H / 2.0 + T),
                    (L / 2.0 - T * 0.5, -H / 2.0 + T),
                    (-L / 2.0 + T, H / 2.0 - T * 0.5),
                ]
                rib = cq.Workplane("XZ").polyline(pts).close().extrude(rt / 2.0, both=True)
                part = part.union(rib)
            for iy in range(n_holes):
                dy = (iy - (n_holes - 1) / 2.0) * p["hole_spacing"]
                if p.get("base_hole_d", 0.0) > 0.2:
                    part = fc.cut_through_hole(part, p["base_hole_d"], center=(x_hole_base, dy, 0.0), axis=(0, 0, 1))
                if p.get("wall_hole_d", 0.0) > 0.2:
                    part = fc.cut_through_hole(part, p["wall_hole_d"], center=(0.0, dy, z_hole_wall), axis=(1, 0, 0))
    return part

result = build(PARAMS)
