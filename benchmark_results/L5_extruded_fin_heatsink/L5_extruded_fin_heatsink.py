import cadquery as cq

PARAMS = {
    "length": 76.0,
    "width": 54.0,
    "base_thickness": 6.0,
    "fin_height": 22.0,
    "fin_thickness": 3.0,
    "fin_count": 7.0,
    "mount_hole_d": 4.5
}

def build(p=PARAMS):
    L = p["length"]
    W = p["width"]
    tb = p["base_thickness"]
    fh = p["fin_height"]
    ft = p["fin_thickness"]
    n_fins = max(2, int(round(p.get("fin_count", 9))))

    part = fc.box(L, W, tb, center=(0.0, 0.0, -fh / 2.0))
    step = (L - ft) / float(n_fins - 1)
    for i in range(n_fins):
        xi = -L / 2.0 + ft / 2.0 + i * step
        fin = fc.box(ft, W, fh + tb / 2.0, center=(xi, 0.0, tb / 4.0))
        part = part.union(fin)

    if p.get("mount_hole_d", 0.0) > 0.2:
        x_hole = max(L / 2.0 - ft - step / 2.0, step / 2.0)
        part = fc.cut_through_hole(part, diameter=p["mount_hole_d"], center=(-x_hole, 0.0, 0.0), axis=(0, 0, 1))
        part = fc.cut_through_hole(part, diameter=p["mount_hole_d"], center=(x_hole, 0.0, 0.0), axis=(0, 0, 1))
    return part

result = build(PARAMS)
