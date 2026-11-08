"""Parametric CAD Macro & Few-Shot RAG Library (`BenchCAD` / `CADEvolve-G` Exemplar Index).

Provides a curated, 100%-verified collection of parameterized CadQuery generators (`PARAMS` + `build(PARAMS)`)
covering core industrial mechanical families:
1. `rectangular_mounting_plate`: Plate with corner fillets, 4 mounting holes, and optional central bore.
2. `flanged_pipe_coupling`: Circular flange with raised cylindrical hub, central bore, and bolt-circle holes.
3. `l_bracket_reinforced`: Orthogonal L-bracket with mounting holes on both legs and optional gusset rib.
4. `u_channel_bracket`: Symmetric U-bracket / clevis with base hole and coaxial side pin holes.
5. `stepped_transmission_shaft`: Multi-stage coaxial stepped shaft with axial bore or keyway flat.
6. `counterbored_bearing_housing`: Pillow-block housing with central counterbore and base mounting flange.
7. `slotted_adjustment_link`: Stadium link bar with rounded ends and elongated slot / pin holes.
8. `conical_reducer_bushing`: Hollow lofted/revolved conical pipe reducer between two diameters.
9. `hollow_enclosure_box`: Shelled rectangular housing with corner fillets and top rim.
10. `cross_manifold_fitting`: Orthogonal intersecting cylindrical pipe tee/cross manifold with hollow bores.
11. `t_profile_structural_block`: Extruded T-profile structural block with mounting holes.
12. `hex_flange_nut_spacer`: Hexagonal prism body with central threaded/clearance bore and collar.
13. `spur_gear_with_keyway`: Parametric spur gear with radial teeth, raised hub, bore, and DIN 6885 keyway slot.
14. `v_belt_pulley_sheave`: Grooved V-belt pulley wheel with outer rim groove, hub, bore, and polar web holes.
15. `slotted_shaft_clamp_collar`: Split clamping collar with central bore, radial expansion slot, and cross-bolt hole.
16. `fin_heatsink_extrusion`: Multi-fin heatsink block with thermal base plate, vertical cooling fins, and mounting holes.
17. `flanged_90deg_pipe_elbow`: Orthogonal 90-degree flanged pipe elbow manifold with end flanges and internal bores.
18. `ribbed_standoff_insulator`: Ribbed cylindrical bushing/insulator with radial shed discs and central bore.

Every template uses `PARAMS = {...}` so `param_optimizer.py` (`CADFit` loop) and the Live Web Studio
sliders can tune all dimensions continuously without rewriting code!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParametricTemplate:
    """A verified parametric CadQuery generator template."""

    template_id: str
    family: str
    description: str
    keywords: List[str]
    default_params: Dict[str, float]
    code: str


BUILTIN_TEMPLATES: List[ParametricTemplate] = [
    ParametricTemplate(
        template_id="rectangular_mounting_plate",
        family="plates_and_brackets",
        description="Rectangular mounting plate with rounded corner fillets, 4 symmetric corner mounting holes, and optional central bore.",
        keywords=["plate", "baseplate", "rectangular", "corner", "holes", "bore", "flat", "panel", "mount", "nema"],
        default_params={
            "length": 100.0,
            "width": 60.0,
            "thickness": 10.0,
            "corner_fillet": 6.0,
            "hole_spacing_x": 76.0,
            "hole_spacing_y": 36.0,
            "mount_hole_d": 8.0,
            "center_bore_d": 22.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "length": 100.0,
    "width": 60.0,
    "thickness": 10.0,
    "corner_fillet": 6.0,
    "hole_spacing_x": 76.0,
    "hole_spacing_y": 36.0,
    "mount_hole_d": 8.0,
    "center_bore_d": 22.0,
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
''',
    ),
    ParametricTemplate(
        template_id="flanged_pipe_coupling",
        family="flanges_and_fittings",
        description="Circular flange with a raised central cylindrical hub/boss, central through-bore, and a polar bolt-circle of mounting holes.",
        keywords=["flange", "circular", "hub", "boss", "bolt", "circle", "polar", "coupling", "bore", "collar", "bushing", "disc"],
        default_params={
            "flange_diameter": 100.0,
            "flange_thickness": 12.0,
            "hub_diameter": 52.0,
            "hub_height": 28.0,
            "bore_diameter": 28.0,
            "bolt_circle_d": 76.0,
            "bolt_hole_d": 8.5,
            "bolt_count": 6,
        },
        code='''import cadquery as cq

PARAMS = {
    "flange_diameter": 100.0,
    "flange_thickness": 12.0,
    "hub_diameter": 52.0,
    "hub_height": 28.0,
    "bore_diameter": 28.0,
    "bolt_circle_d": 76.0,
    "bolt_hole_d": 8.5,
    "bolt_count": 6,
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
''',
    ),
    ParametricTemplate(
        template_id="l_bracket_reinforced",
        family="plates_and_brackets",
        description="90-degree L-bracket with base leg, vertical wall leg, mounting holes in both legs, and optional central triangular gusset rib.",
        keywords=["l-bracket", "angle", "bracket", "90", "orthogonal", "vertical", "base", "wall", "gusset", "rib", "mount"],
        default_params={
            "base_length": 70.0,
            "width": 50.0,
            "vertical_height": 60.0,
            "thickness": 8.0,
            "base_hole_d": 8.0,
            "wall_hole_d": 8.0,
            "hole_count_per_leg": 2,
            "hole_spacing": 28.0,
            "rib_thickness": 0.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "base_length": 70.0,
    "width": 50.0,
    "vertical_height": 60.0,
    "thickness": 8.0,
    "base_hole_d": 8.0,
    "wall_hole_d": 8.0,
    "hole_count_per_leg": 2,
    "hole_spacing": 28.0,
    "rib_thickness": 0.0,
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
''',
    ),
    ParametricTemplate(
        template_id="u_channel_bracket",
        family="plates_and_brackets",
        description="Symmetric U-channel / clevis bracket with bottom base plate, two parallel vertical side walls, coaxial clevis pin holes, and base mounting hole.",
        keywords=["u-bracket", "clevis", "channel", "u-channel", "fork", "yoke", "parallel", "walls", "coaxial", "pin"],
        default_params={
            "outer_span_x": 80.0,
            "width_y": 44.0,
            "height_z": 60.0,
            "wall_thickness": 10.0,
            "pin_hole_d": 14.0,
            "pin_hole_z_offset": 12.0,
            "base_hole_d": 10.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "outer_span_x": 80.0,
    "width_y": 44.0,
    "height_z": 60.0,
    "wall_thickness": 10.0,
    "pin_hole_d": 14.0,
    "pin_hole_z_offset": 12.0,
    "base_hole_d": 10.0,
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
''',
    ),
    ParametricTemplate(
        template_id="stepped_transmission_shaft",
        family="shafts_and_rotors",
        description="Coaxial 3-stage stepped cylindrical shaft with large central collar, intermediate shoulder, and smaller journal end, with optional axial bore.",
        keywords=["shaft", "stepped", "spindle", "axle", "pin", "coaxial", "collar", "shoulder", "cylinder", "revolve"],
        default_params={
            "d1_large": 50.0,
            "l1_large": 24.0,
            "d2_mid": 34.0,
            "l2_mid": 36.0,
            "d3_small": 20.0,
            "l3_small": 30.0,
            "axial_bore_d": 0.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "d1_large": 50.0,
    "l1_large": 24.0,
    "d2_mid": 34.0,
    "l2_mid": 36.0,
    "d3_small": 20.0,
    "l3_small": 30.0,
    "axial_bore_d": 0.0,
}

def build(p=PARAMS):
    total_l = p["l1_large"] + p["l2_mid"] + p["l3_small"]
    z0 = -total_l / 2.0
    c1 = fc.cylinder(p["d1_large"] / 2.0, p["l1_large"], center=(0, 0, z0), centered=False)
    z1 = z0 + p["l1_large"]
    c2 = fc.cylinder(p["d2_mid"] / 2.0, p["l2_mid"], center=(0, 0, z1), centered=False)
    z2 = z1 + p["l2_mid"]
    c3 = fc.cylinder(p["d3_small"] / 2.0, p["l3_small"], center=(0, 0, z2), centered=False)
    part = c1.union(c2).union(c3)
    if p.get("axial_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["axial_bore_d"], center=(0, 0, 0), axis=(0, 0, 1))
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="counterbored_bearing_housing",
        family="housings_and_blocks",
        description="Pillow-block bearing housing with rectangular mounting base, raised cylindrical boss, stepped central counterbore, and two base bolt holes.",
        keywords=["pillow", "block", "bearing", "housing", "counterbore", "pedestal", "mount", "boss", "support"],
        default_params={
            "base_length": 110.0,
            "base_width": 40.0,
            "base_height": 14.0,
            "boss_outer_d": 56.0,
            "boss_height": 38.0,
            "through_bore_d": 24.0,
            "counterbore_d": 38.0,
            "counterbore_depth": 10.0,
            "bolt_spacing_x": 84.0,
            "bolt_hole_d": 10.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "base_length": 110.0,
    "base_width": 40.0,
    "base_height": 14.0,
    "boss_outer_d": 56.0,
    "boss_height": 38.0,
    "through_bore_d": 24.0,
    "counterbore_d": 38.0,
    "counterbore_depth": 10.0,
    "bolt_spacing_x": 84.0,
    "bolt_hole_d": 10.0,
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
''',
    ),
    ParametricTemplate(
        template_id="slotted_adjustment_link",
        family="links_and_bars",
        description="Stadium / oblong link bar with semicircular ends and either two end pin holes or a central adjustment slot.",
        keywords=["slot", "slotted", "link", "stadium", "oblong", "bar", "arm", "lever", "connecting", "rod"],
        default_params={
            "center_to_center": 70.0,
            "width": 30.0,
            "thickness": 10.0,
            "end_hole_d": 12.0,
            "slot_width": 10.0,
            "slot_length": 36.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "center_to_center": 70.0,
    "width": 30.0,
    "thickness": 10.0,
    "end_hole_d": 12.0,
    "slot_width": 10.0,
    "slot_length": 36.0,
}

def build(p=PARAMS):
    L = p["center_to_center"]
    W = p["width"]
    T = p["thickness"]
    total_len = L + W
    part = (
        cq.Workplane("XY")
        .slot2D(total_len, W, 0.0)
        .extrude(T / 2.0, both=True)
    )
    if p.get("slot_width", 0.0) > 0.2 and p.get("slot_length", 0.0) > p.get("slot_width", 0.0):
        slot_cut = (
            cq.Workplane("XY")
            .slot2D(p["slot_length"], p["slot_width"], 0.0)
            .extrude(T, both=True)
        )
        part = part.cut(slot_cut)
    if p.get("end_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, p["end_hole_d"], center=(-L / 2.0, 0.0, 0.0))
        part = fc.cut_through_hole(part, p["end_hole_d"], center=(L / 2.0, 0.0, 0.0))
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="conical_reducer_bushing",
        family="flanges_and_fittings",
        description="Hollow conical frustum reducer / tapered bushing transitioning smoothly between a larger base diameter and smaller top diameter.",
        keywords=["cone", "conical", "frustum", "taper", "tapered", "reducer", "nozzle", "funnel", "loft", "bushing"],
        default_params={
            "bottom_outer_d": 70.0,
            "top_outer_d": 40.0,
            "height": 50.0,
            "bore_diameter": 24.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "bottom_outer_d": 70.0,
    "top_outer_d": 40.0,
    "height": 50.0,
    "bore_diameter": 24.0,
}

def build(p=PARAMS):
    h = p["height"]
    r1 = p["bottom_outer_d"] / 2.0
    r2 = p["top_outer_d"] / 2.0
    cone = cq.Solid.makeCone(r1, r2, h, pnt=cq.Vector(0, 0, -h / 2.0), dir=cq.Vector(0, 0, 1))
    part = cq.Workplane("XY").newObject([cone])
    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="hollow_enclosure_box",
        family="housings_and_blocks",
        description="Open-top hollow rectangular enclosure box (shelled cavity) with uniform wall thickness and exterior corner fillets.",
        keywords=["box", "enclosure", "housing", "hollow", "shell", "cavity", "tray", "container", "case", "pocket"],
        default_params={
            "outer_length": 90.0,
            "outer_width": 65.0,
            "outer_height": 40.0,
            "wall_thickness": 5.0,
            "floor_thickness": 5.0,
            "outer_fillet": 4.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "outer_length": 90.0,
    "outer_width": 65.0,
    "outer_height": 40.0,
    "wall_thickness": 5.0,
    "floor_thickness": 5.0,
    "outer_fillet": 4.0,
}

def build(p=PARAMS):
    L = p["outer_length"]
    W = p["outer_width"]
    H = p["outer_height"]
    tw = p["wall_thickness"]
    tf = p["floor_thickness"]

    outer = fc.box(L, W, H, center=(0, 0, 0))
    if p.get("outer_fillet", 0.0) > 0.2:
        outer = outer.edges("|Z").fillet(p["outer_fillet"])

    cav_h = H - tf + 1.0
    cavity = fc.box(
        L - 2.0 * tw,
        W - 2.0 * tw,
        cav_h,
        center=(0.0, 0.0, -H / 2.0 + tf + cav_h / 2.0),
    )
    if p.get("outer_fillet", 0.0) > tw + 0.5:
        cavity = cavity.edges("|Z").fillet(p["outer_fillet"] - tw)
    return outer.cut(cavity)

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="cross_manifold_fitting",
        family="flanges_and_fittings",
        description="Orthogonal 4-way intersecting cylindrical pipe cross / manifold fitting with intersecting hollow through-bores.",
        keywords=["cross", "manifold", "tee", "pipe", "fitting", "intersecting", "orthogonal", "tubes", "junction"],
        default_params={
            "arm_span": 80.0,
            "outer_diameter": 32.0,
            "inner_bore_d": 20.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "arm_span": 80.0,
    "outer_diameter": 32.0,
    "inner_bore_d": 20.0,
}

def build(p=PARAMS):
    ro = p["outer_diameter"] / 2.0
    span = p["arm_span"]
    cx = fc.cylinder(ro, span, center=(0, 0, 0), axis=(1, 0, 0), centered=True)
    cy = fc.cylinder(ro, span, center=(0, 0, 0), axis=(0, 1, 0), centered=True)
    part = cx.union(cy)
    if p.get("inner_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(1, 0, 0))
        part = fc.cut_through_hole(part, p["inner_bore_d"], center=(0, 0, 0), axis=(0, 1, 0))
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="t_profile_structural_block",
        family="plates_and_brackets",
        description="Symmetric T-shaped structural support block with horizontal base flange, central vertical web, and mounting holes.",
        keywords=["t-block", "t-bracket", "t-profile", "tee", "web", "rib", "symmetric", "support", "stand"],
        default_params={
            "base_length": 80.0,
            "width": 45.0,
            "total_height": 55.0,
            "base_thickness": 10.0,
            "web_thickness": 12.0,
            "hole_d": 8.0,
            "hole_spacing_x": 54.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "base_length": 80.0,
    "width": 45.0,
    "total_height": 55.0,
    "base_thickness": 10.0,
    "web_thickness": 12.0,
    "hole_d": 8.0,
    "hole_spacing_x": 54.0,
}

def build(p=PARAMS):
    L = p["base_length"]
    W = p["width"]
    H = p["total_height"]
    tb = p["base_thickness"]
    tw = p["web_thickness"]

    base = fc.box(L, W, tb, center=(0.0, 0.0, -H / 2.0 + tb / 2.0))
    web = fc.box(tw, W, H, center=(0.0, 0.0, 0.0))
    part = base.union(web)
    if p.get("hole_d", 0.0) > 0.2:
        part = fc.rect_holes(
            part,
            hole_diameter=p["hole_d"],
            x_spacing=p["hole_spacing_x"],
            y_spacing=0.0,
            nx=2,
            ny=1,
            center=(0.0, 0.0, 0.0),
        )
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="hex_flange_nut_spacer",
        family="fasteners_and_hardware",
        description="Hexagonal prism nut / standoff spacer with optional circular base flange and central clearance/threaded bore.",
        keywords=["hex", "hexagon", "hexagonal", "nut", "standoff", "spacer", "bolt", "fastener", "prism"],
        default_params={
            "across_flats": 24.0,
            "hex_height": 18.0,
            "flange_d": 32.0,
            "flange_h": 4.0,
            "bore_d": 12.0,
        },
        code='''import cadquery as cq
import math

PARAMS = {
    "across_flats": 24.0,
    "hex_height": 18.0,
    "flange_d": 32.0,
    "flange_h": 4.0,
    "bore_d": 12.0,
}

def build(p=PARAMS):
    af = p["across_flats"]
    circum_d = af / math.cos(math.pi / 6.0)
    total_h = p["hex_height"] + p.get("flange_h", 0.0)
    z0 = -total_h / 2.0

    part = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .polygon(6, circum_d)
        .extrude(total_h)
    )
    if p.get("flange_h", 0.0) > 0.1 and p.get("flange_d", 0.0) > af:
        flange = fc.cylinder(
            radius=p["flange_d"] / 2.0,
            height=p["flange_h"],
            center=(0.0, 0.0, z0),
            centered=False,
        )
        part = part.union(flange)
    if p.get("bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_d"], center=(0, 0, 0))
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="spur_gear_with_keyway",
        family="shafts_and_rotors",
        description="Parametric spur gear with radial involute-approximated teeth, raised central hub, axial through-bore, and DIN 6885 internal keyway slot.",
        keywords=["gear", "spur", "teeth", "tooth", "pinion", "module", "keyway", "hub", "sprocket", "transmission", "wheel"],
        default_params={
            "module_m": 2.0,
            "teeth_count": 20,
            "face_width": 12.0,
            "hub_diameter": 24.0,
            "hub_total_height": 22.0,
            "bore_diameter": 12.0,
            "keyway_width": 4.0,
            "keyway_depth": 1.8,
        },
        code='''import cadquery as cq
import math

PARAMS = {
    "module_m": 2.0,
    "teeth_count": 20,
    "face_width": 12.0,
    "hub_diameter": 24.0,
    "hub_total_height": 22.0,
    "bore_diameter": 12.0,
    "keyway_width": 4.0,
    "keyway_depth": 1.8,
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
''',
    ),
    ParametricTemplate(
        template_id="v_belt_pulley_sheave",
        family="shafts_and_rotors",
        description="Grooved V-belt pulley wheel / sheave with outer circumferential groove, central hub boss, axial bore, and polar lightening holes.",
        keywords=["pulley", "sheave", "wheel", "groove", "grooved", "belt", "v-belt", "roller", "hub", "web", "polar"],
        default_params={
            "outer_diameter": 90.0,
            "rim_width": 20.0,
            "groove_depth": 8.0,
            "groove_width": 10.0,
            "hub_diameter": 34.0,
            "hub_height": 26.0,
            "bore_diameter": 16.0,
            "web_hole_d": 12.0,
            "web_hole_bcd": 54.0,
            "web_hole_count": 6,
        },
        code='''import cadquery as cq

PARAMS = {
    "outer_diameter": 90.0,
    "rim_width": 20.0,
    "groove_depth": 8.0,
    "groove_width": 10.0,
    "hub_diameter": 34.0,
    "hub_height": 26.0,
    "bore_diameter": 16.0,
    "web_hole_d": 12.0,
    "web_hole_bcd": 54.0,
    "web_hole_count": 6,
}

def build(p=PARAMS):
    ro = p["outer_diameter"] / 2.0
    rw = p["rim_width"]
    part = fc.cylinder(radius=ro, height=rw, center=(0, 0, 0), centered=True)

    if p.get("groove_depth", 0.0) > 0.2 and p.get("groove_width", 0.0) > 0.2:
        r_inner = max(ro - p["groove_depth"], p.get("hub_diameter", 20.0) / 2.0 + 2.0)
        outer_cyl_ring = fc.cylinder(radius=ro + 1.0, height=p["groove_width"], center=(0, 0, 0), centered=True)
        inner_cyl_ring = fc.cylinder(radius=r_inner, height=p["groove_width"] + 1.0, center=(0, 0, 0), centered=True)
        part = part.cut(outer_cyl_ring.cut(inner_cyl_ring))

    if p.get("hub_diameter", 0.0) > 0.2 and p.get("hub_height", 0.0) > 0.2:
        hub = fc.cylinder(radius=p["hub_diameter"] / 2.0, height=p["hub_height"], center=(0, 0, 0), centered=True)
        part = part.union(hub)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))

    if p.get("web_hole_d", 0.0) > 0.2 and int(p.get("web_hole_count", 0)) > 0:
        part = fc.polar_holes(
            part,
            bolt_circle_diameter=p["web_hole_bcd"],
            hole_diameter=p["web_hole_d"],
            count=int(p["web_hole_count"]),
            center=(0, 0, 0),
        )
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="slotted_shaft_clamp_collar",
        family="fasteners_and_hardware",
        description="Split shaft clamping collar with central bore, radial expansion clamping slot, and tangential cross-bolt hole.",
        keywords=["collar", "clamp", "clamping", "split", "shaft", "slot", "slotted", "ring", "retainer", "cross-bolt"],
        default_params={
            "outer_diameter": 48.0,
            "inner_bore_d": 20.0,
            "thickness": 15.0,
            "slot_width": 3.0,
            "clamp_bolt_d": 5.5,
        },
        code='''import cadquery as cq

PARAMS = {
    "outer_diameter": 48.0,
    "inner_bore_d": 20.0,
    "thickness": 15.0,
    "slot_width": 3.0,
    "clamp_bolt_d": 5.5,
}

def build(p=PARAMS):
    od = p["outer_diameter"]
    id_bore = p["inner_bore_d"]
    th = p["thickness"]
    part = fc.cylinder(radius=od / 2.0, height=th, center=(0, 0, 0), centered=True)

    if id_bore > 0.2:
        part = fc.cut_through_hole(part, diameter=id_bore, center=(0, 0, 0))

    if p.get("slot_width", 0.0) > 0.1:
        slot_box = fc.box(
            p["slot_width"],
            od / 2.0 + 2.0,
            th + 2.0,
            center=(0.0, od / 4.0, 0.0),
        )
        part = part.cut(slot_box)

    if p.get("clamp_bolt_d", 0.0) > 0.2:
        y_bolt = (od / 2.0 + id_bore / 2.0) / 2.0
        part = fc.cut_through_hole(
            part,
            diameter=p["clamp_bolt_d"],
            center=(0.0, y_bolt, 0.0),
            axis=(1.0, 0.0, 0.0),
        )
    return part

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="fin_heatsink_extrusion",
        family="housings_and_blocks",
        description="Multi-fin extruded aluminum heatsink block with flat thermal base plate, evenly spaced vertical cooling fins, and mounting holes.",
        keywords=["heatsink", "heat", "sink", "fin", "fins", "finned", "cooling", "radiator", "extrusion", "thermal"],
        default_params={
            "length": 80.0,
            "width": 60.0,
            "base_thickness": 6.0,
            "fin_height": 24.0,
            "fin_thickness": 3.0,
            "fin_count": 9,
            "mount_hole_d": 4.5,
        },
        code='''import cadquery as cq

PARAMS = {
    "length": 80.0,
    "width": 60.0,
    "base_thickness": 6.0,
    "fin_height": 24.0,
    "fin_thickness": 3.0,
    "fin_count": 9,
    "mount_hole_d": 4.5,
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
''',
    ),
    ParametricTemplate(
        template_id="flanged_90deg_pipe_elbow",
        family="flanges_and_fittings",
        description="Orthogonal 90-degree flanged pipe elbow manifold block with intersecting X and Z pipe arms, circular end flanges, bolt holes, and internal bores.",
        keywords=["elbow", "90", "pipe", "flanged", "flange", "bend", "corner", "manifold", "fitting", "orthogonal"],
        default_params={
            "arm_length": 55.0,
            "pipe_outer_d": 36.0,
            "flange_diameter": 72.0,
            "flange_thickness": 10.0,
            "bore_diameter": 22.0,
            "bolt_circle_d": 54.0,
            "bolt_hole_d": 7.0,
            "bolt_count": 4,
        },
        code='''import cadquery as cq
import math

PARAMS = {
    "arm_length": 55.0,
    "pipe_outer_d": 36.0,
    "flange_diameter": 72.0,
    "flange_thickness": 10.0,
    "bore_diameter": 22.0,
    "bolt_circle_d": 54.0,
    "bolt_hole_d": 7.0,
    "bolt_count": 4,
}

def build(p=PARAMS):
    L = p["arm_length"]
    ro = p["pipe_outer_d"] / 2.0
    rf = p["flange_diameter"] / 2.0
    tf = p["flange_thickness"]
    ri = p["bore_diameter"] / 2.0

    junction = cq.Workplane("XY").sphere(ro)
    arm_x = fc.cylinder(radius=ro, height=L, center=(0, 0, 0), axis=(1, 0, 0), centered=False)
    arm_z = fc.cylinder(radius=ro, height=L, center=(0, 0, 0), axis=(0, 0, 1), centered=False)
    flange_x = fc.cylinder(radius=rf, height=tf, center=(L - tf, 0, 0), axis=(1, 0, 0), centered=False)
    flange_z = fc.cylinder(radius=rf, height=tf, center=(0, 0, L - tf), axis=(0, 0, 1), centered=False)
    part = junction.union(arm_x).union(arm_z).union(flange_x).union(flange_z)

    if ri > 0.1:
        bore_j = cq.Workplane("XY").sphere(ri)
        bore_x = fc.cylinder(radius=ri, height=L + 2.0, center=(0, 0, 0), axis=(1, 0, 0), centered=False)
        bore_z = fc.cylinder(radius=ri, height=L + 2.0, center=(0, 0, 0), axis=(0, 0, 1), centered=False)
        part = part.cut(bore_j.union(bore_x).union(bore_z))

    n_bolts = int(round(p.get("bolt_count", 0)))
    bh_r = p.get("bolt_hole_d", 0.0) / 2.0
    bcd_r = p.get("bolt_circle_d", 0.0) / 2.0
    if n_bolts > 0 and bh_r > 0.1 and bcd_r > ro:
        for i in range(n_bolts):
            ang = math.radians(i * (360.0 / n_bolts) + 45.0)
            u = bcd_r * math.cos(ang)
            v = bcd_r * math.sin(ang)
            hz = fc.cylinder(radius=bh_r, height=tf + 4.0, center=(u, v, L - tf / 2.0), axis=(0, 0, 1), centered=True)
            hx = fc.cylinder(radius=bh_r, height=tf + 4.0, center=(L - tf / 2.0, u, v), axis=(1, 0, 0), centered=True)
            part = part.cut(hz).cut(hx)

    return part.translate((-L / 3.0, 0.0, -L / 3.0))

result = build(PARAMS)
''',
    ),
    ParametricTemplate(
        template_id="ribbed_standoff_insulator",
        family="fasteners_and_hardware",
        description="Ribbed cylindrical bushing / standoff insulator with central core cylinder, evenly spaced radial shed discs, and central through-bore.",
        keywords=["insulator", "ribbed", "bushing", "standoff", "sheds", "rings", "fins", "cylindrical", "sleeve", "spacer"],
        default_params={
            "core_diameter": 28.0,
            "rib_outer_d": 48.0,
            "total_height": 60.0,
            "rib_thickness": 5.0,
            "rib_count": 4,
            "bore_diameter": 12.0,
        },
        code='''import cadquery as cq

PARAMS = {
    "core_diameter": 28.0,
    "rib_outer_d": 48.0,
    "total_height": 60.0,
    "rib_thickness": 5.0,
    "rib_count": 4,
    "bore_diameter": 12.0,
}

def build(p=PARAMS):
    rc = p["core_diameter"] / 2.0
    ro = p["rib_outer_d"] / 2.0
    H = p["total_height"]
    rt = p["rib_thickness"]
    n_ribs = max(1, int(round(p.get("rib_count", 4))))

    part = fc.cylinder(radius=rc, height=H, center=(0, 0, 0), centered=True)
    span = max(H - 3.0 * rt, rt)
    for i in range(n_ribs):
        zc = 0.0 if n_ribs == 1 else (-span / 2.0 + i * (span / float(n_ribs - 1)))
        rib = fc.cylinder(radius=ro, height=rt, center=(0, 0, zc), centered=True)
        part = part.union(rib)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
''',
    ),
]


class RAGLibrary:
    """In-memory and disk-extensible Parametric CAD Exemplar & Macro Retriever."""

    def __init__(self, templates: Optional[List[ParametricTemplate]] = None) -> None:
        self.templates: List[ParametricTemplate] = list(
            templates if templates is not None else BUILTIN_TEMPLATES
        )

    def add_template(self, template: ParametricTemplate) -> None:
        self.templates.append(template)

    def load_jsonl(self, path: Path) -> int:
        """Load additional parametric exemplars from a pre-indexed JSONL file (e.g. Text2CAD-Bench / CADEvolve)."""
        if not path.exists():
            return 0
        added = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                self.templates.append(
                    ParametricTemplate(
                        template_id=item["template_id"],
                        family=item.get("family", "external_corpus"),
                        description=item.get("description", ""),
                        keywords=item.get("keywords", []),
                        default_params=item.get("default_params", {}),
                        code=item["code"],
                    )
                )
                added += 1
        return added

    def retrieve(self, query: str, top_k: int = 3) -> List[ParametricTemplate]:
        """Retrieve top-k matching parametric templates using keyword + token overlap scoring."""
        if not query.strip():
            return self.templates[:top_k]

        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: List[Tuple[float, ParametricTemplate]] = []
        for tmpl in self.templates:
            score = 0.0
            for kw in tmpl.keywords:
                kw_low = kw.lower()
                if kw_low in query.lower():
                    score += 3.0
                elif kw_low in q_tokens:
                    score += 2.0
            desc_tokens = set(re.findall(r"[a-z0-9_]+", tmpl.description.lower()))
            overlap = len(q_tokens & desc_tokens)
            score += 0.5 * overlap
            scored.append((score, tmpl))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:top_k]]

    def format_few_shot_context(self, query: str, top_k: int = 2) -> str:
        """Format retrieved parametric templates as few-shot context for the VLM Architect."""
        matches = self.retrieve(query, top_k=top_k)
        blocks = ["=== RETRIEVED PARAMETRIC CAD EXEMPLARS (USE `PARAMS` + `build(PARAMS)` PATTERN) ==="]
        for idx, m in enumerate(matches, 1):
            blocks.append(
                f"--- Exemplar {idx}: {m.template_id} ({m.description}) ---\n```python\n{m.code.strip()}\n```"
            )
        return "\n\n".join(blocks)


_DEFAULT_RAG: Optional[RAGLibrary] = None


def get_default_rag_library() -> RAGLibrary:
    global _DEFAULT_RAG
    if _DEFAULT_RAG is None:
        _DEFAULT_RAG = RAGLibrary()
    return _DEFAULT_RAG
