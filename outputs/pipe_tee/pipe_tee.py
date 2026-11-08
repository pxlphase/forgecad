import cadquery as cq

PARAMS = {
    "run_length": 110.0,
    "pipe_outer_d": 44.0,
    "branch_height": 55.0,
    "flange_diameter": 65.12,
    "flange_thickness": 8.0,
    "bore_diameter": 28.0
}

def build(p=PARAMS):
    L = p["run_length"]
    ro = p["pipe_outer_d"] / 2.0
    bh = p["branch_height"]
    rf = p["flange_diameter"] / 2.0
    ft = p["flange_thickness"]
    bore_d = min(p["bore_diameter"], p["pipe_outer_d"] - 3.0)

    # Main horizontal pipe run along X + perpendicular branch along +Z
    main_run = fc.cylinder(radius=ro, height=L, center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
    branch = fc.cylinder(radius=ro, height=bh, center=(0.0, 0.0, bh / 2.0), axis=(0.0, 0.0, 1.0), centered=True)
    part = main_run.union(branch)

    # End flanges on all 3 ports
    if rf > ro + 0.5 and ft > 0.5:
        f_left = fc.cylinder(radius=rf, height=ft, center=(-L / 2.0 + ft / 2.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
        f_right = fc.cylinder(radius=rf, height=ft, center=(L / 2.0 - ft / 2.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0), centered=True)
        f_top = fc.cylinder(radius=rf, height=ft, center=(0.0, 0.0, bh - ft / 2.0), axis=(0.0, 0.0, 1.0), centered=True)
        part = part.union(f_left).union(f_right).union(f_top)

    # Intersecting hollow bores along X and +Z
    part = fc.cut_through_hole(part, diameter=bore_d, center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0))
    branch_cutter = fc.cylinder(
        radius=bore_d / 2.0,
        height=bh + 6.0,
        center=(0.0, 0.0, (bh + 6.0) / 2.0),
        axis=(0.0, 0.0, 1.0),
        centered=True,
    )
    part = part.cut(branch_cutter)
    return part

result = build(PARAMS)
