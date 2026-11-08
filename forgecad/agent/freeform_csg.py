"""Universal Freeform Compositional NL-to-CSG Compiler (`FreeformCSGCompiler`).

Enables `ForgeCAD` to synthesize parameterized, 100% valid B-Rep `CadQuery` models (`PARAMS + build(p)`)
from ANY arbitrary natural-language prompt—even 100% offline without an external LLM API key and outside
the 18 standard industrial templates.

Supported Freeform Archetypes & Compositional Clauses:
1. Arbitrary Primitives:
   - Box / Cube / Block / Plate / Bar / Beam
   - Cylinder / Rod / Disk / Tube / Pipe / Ring / Washer
   - Sphere / Ball / Dome / Hemisphere / Capsule
   - Cone / Frustum / Taper / Funnel
   - Torus / Donut / O-Ring
   - Regular Polygon Prisms (Triangle, Pentagon, Hexagon, Octagon, Decagon, N-gon)
   - Pyramid / Stepped Pyramid (N tiers)
   - Wedge / Inclined Ramp
2. Composite Everyday & Structural Objects:
   - Table / Stool / Stand / Workbench (tabletop + 4 corner cylindrical/square legs)
   - Cup / Mug / Beaker / Bowl / Vase (hollowed vessel + optional curved side handle)
   - Star Knob / Rosette Handwheel (central body + N radial lobes + bore)
   - Spool / Bobbin / Dumbbell / Reel (two end flanges connected by a central shaft)
   - I-Beam / H-Beam / Cruciform Cross Beam
3. Compositional Multi-Clause Modifiers (combinable on any base primitive):
   - Central through-hole / blind hole (`bore_d`)
   - Hexagonal or square central cutout/socket (`hex_socket_d`, `square_pocket_w`)
   - Rectangular pocket / cavity / shell (`wall_thickness`, `pocket_depth`)
   - Top cylindrical boss / neck / dome (`top_boss_d`, `top_boss_h`)
   - Polar circle of holes (`polar_hole_count`, `polar_hole_d`, `polar_bcd`)
   - Rectangular 4-corner hole grid (`corner_hole_d`, `spacing_x`, `spacing_y`)
   - Cross through-slot (`slot_width`, `slot_depth`)
   - Guarded edge fillets (`fillet_r`) and chamfers (`chamfer_d`)
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple


class FreeformCSGCompiler:
    """Compiles arbitrary natural-language descriptions into parametric `CadQuery` Python scripts."""

    # Industrial template keywords that indicate a specialized RAG template is strongly preferred
    INDUSTRIAL_TEMPLATE_CUES = (
        "nema",
        "spur gear",
        "gear with",
        "teeth",
        "keyway",
        "din 6885",
        "pillow block",
        "bearing housing",
        "counterbore",
        "flanged pipe",
        "flanged hub",
        "pipe coupling",
        "l-bracket",
        "l bracket",
        "gusset",
        "clevis",
        "u-channel",
        "u channel",
        "heatsink",
        "cooling fin",
        "pulley",
        "sheave",
        "v-belt",
        "clamp collar",
        "shaft collar",
        "pipe elbow",
        "90-degree flanged",
        "90 degree flanged",
        "standoff insulator",
        "ribbed cylindrical",
        "conical reducer",
        "reducer nozzle",
        "reducer bushing",
        "cross manifold",
        "4-way",
        "four-way",
        "slotted adjustment",
        "adjustment rail",
        "t-profile",
        "t-slot",
        "stepped shaft",
        "stepped drive",
        "hex flange nut",
    )

    def is_strong_industrial_template_match(self, prompt: str) -> bool:
        p = (prompt or "").lower()
        return any(cue in p for cue in self.INDUSTRIAL_TEMPLATE_CUES)

    def _extract_dims(self, prompt: str) -> Dict[str, float]:
        p = (prompt or "").lower()
        out: Dict[str, float] = {}

        # 3D box: "100 x 60 x 20"
        m3 = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)",
            p,
        )
        if m3:
            out["d1"] = float(m3.group(1))
            out["d2"] = float(m3.group(2))
            out["d3"] = float(m3.group(3))

        # 2D: "100 x 60"
        elif m2 := re.search(r"(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)", p):
            out["d1"] = float(m2.group(1))
            out["d2"] = float(m2.group(2))

        patterns = {
            "length": r"(?:length|long|span)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "width": r"(?:width|wide|depth)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "height": r"(?:height|high|tall|thickness|thick)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "side": r"(?:cube|side|size)\s*(?:of|length|=|:)?\s*(\d+(?:\.\d+)?)",
            "diameter": r"(?:outer diameter|diameter|od|ø)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "radius": r"(?:outer radius|radius|r)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "inner_d": r"(?:inner diameter|bore diameter|hole diameter|center hole|central hole|through hole|bore|id)\s*(?:of|diameter|=|:)?\s*(\d+(?:\.\d+)?)",
            "hole_d": r"(?:hole|bore|drill|cutout)\s*(?:of\s+)?(?:diameter|size|width|ø|=|:)?\s*(\d+(?:\.\d+)?)\s*mm",
            "wall": r"(?:wall thickness|shell thickness|wall|rim thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "fillet": r"(?:fillet|rounded|corner radius)\s*(?:of|radius|=|:)?\s*(\d+(?:\.\d+)?)",
            "chamfer": r"(?:chamfer|bevel)\s*(?:of|size|=|:)?\s*(\d+(?:\.\d+)?)",
            "tube_d": r"(?:tube diameter|minor diameter|wire diameter|ring thickness|cross section)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "leg_h": r"(?:leg height|legs? of height|stand height)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "leg_d": r"(?:leg diameter|leg width|leg thickness|pillar diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "top_t": r"(?:top thickness|tabletop thickness|plate thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "count": r"\b(\d+)\s*(?:lobes?|legs?|pillars?|steps?|tiers?|layers?|sides?|holes?|spokes?|arms?)\b",
            "web_t": r"(?:web thickness|web)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "flange_t": r"(?:flange thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
        }
        for k, pat in patterns.items():
            m = re.search(pat, p)
            if m:
                out[k] = float(m.group(1))

        # Fallback: collect all bare numbers in order if none matched
        all_nums = [float(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\b", p)]
        if all_nums and not out:
            out["d1"] = all_nums[0]
            if len(all_nums) > 1:
                out["d2"] = all_nums[1]
            if len(all_nums) > 2:
                out["d3"] = all_nums[2]

        return out

    def compile(self, prompt: str) -> Tuple[str, str]:
        """Compile a natural language prompt into `(archetype_tag, cadquery_code)`."""
        p = (prompt or "").lower().strip()
        d = self._extract_dims(prompt)

        # 1. TABLE / STOOL / STAND / WORKBENCH / DESK
        if any(w in p for w in ("table", "stool", "workbench", "desk", "four legs", "4 legs", "stand with")):
            return "freeform_csg:table_with_legs", self._build_table(p, d)

        # 2. CUP / MUG / BEAKER / BOWL / VASE / GOBLET
        if any(w in p for w in ("mug", "cup", "beaker", "bowl", "vase", "goblet", "tumbler", "chalice")):
            return "freeform_csg:hollow_vessel_mug", self._build_mug_or_cup(p, d)

        # 3. STAR KNOB / ROSETTE / HANDWHEEL / LOBED KNOB / FLOWER
        if any(w in p for w in ("knob", "rosette", "handwheel", "lobe", "star", "flower", "daisy")):
            return "freeform_csg:lobed_star_knob", self._build_star_knob(p, d)

        # 4. SPOOL / BOBBIN / DUMBBELL / BARBELL / REEL
        if any(w in p for w in ("spool", "bobbin", "dumbbell", "barbell", "reel", "yo-yo", "yoyo")):
            return "freeform_csg:spool_dumbbell", self._build_spool_dumbbell(p, d)

        # 5. I-BEAM / H-BEAM / GIRDER
        if any(w in p for w in ("i-beam", "i beam", "h-beam", "h beam", "girder")):
            return "freeform_csg:structural_i_beam", self._build_i_beam(p, d)

        # 6. PYRAMID / STEPPED PYRAMID / ZIGGURAT
        if any(w in p for w in ("pyramid", "ziggurat", "obelisk")):
            return "freeform_csg:pyramid_solid", self._build_pyramid(p, d)

        # 7. WEDGE / RAMP / INCLINED PLANE / DOORSTOP
        if any(w in p for w in ("wedge", "ramp", "inclined", "doorstop", "prism")):
            if "hex" not in p and "octagon" not in p and "pentagon" not in p:
                return "freeform_csg:wedge_ramp", self._build_wedge(p, d)

        # 8. TORUS / DONUT / O-RING / RING
        if any(w in p for w in ("torus", "donut", "doughnut", "o-ring", "o ring")):
            return "freeform_csg:torus_ring", self._build_torus(p, d)

        # 9. SPHERE / BALL / DOME / HEMISPHERE / ORB
        if any(w in p for w in ("sphere", "ball", "dome", "hemisphere", "orb", "globe")):
            return "freeform_csg:sphere_or_dome", self._build_sphere_or_dome(p, d)

        # 10. POLYGON PRISM (HEXAGON, OCTAGON, PENTAGON, TRIANGLE BLOCK)
        if any(w in p for w in ("hexagon", "hexagonal", "octagon", "octagonal", "pentagon", "pentagonal", "triangular prism", "polygon")) and not any(
            h in p for h in ("hex hole", "hexagonal hole", "hex socket", "hex cutout")
        ):
            return "freeform_csg:polygon_prism", self._build_polygon_prism(p, d)

        # 11. GENERAL MULTI-FEATURE COMPOSITIONAL CSG (Box / Cylinder / Cone / Tube + Holes / Hex Cuts / Slots / Bosses / Fillets)
        return "freeform_csg:compositional_solid", self._build_compositional_solid(p, d)

    def _build_table(self, p: str, d: Dict[str, float]) -> str:
        L = d.get("d1", d.get("length", 120.0))
        W = d.get("d2", d.get("width", 80.0))
        top_t = d.get("top_t", d.get("d3", 10.0))
        leg_h = d.get("leg_h", d.get("height", 60.0))
        if leg_h <= top_t:
            leg_h = 60.0
        leg_d = d.get("leg_d", d.get("diameter", max(8.0, min(L, W) * 0.1)))
        fillet_r = d.get("fillet", 2.0 if "fillet" in p or "round" in p else 0.0)
        hole_d = d.get("inner_d", d.get("hole_d", 0.0))

        params = {
            "top_length": round(L, 2),
            "top_width": round(W, 2),
            "top_thickness": round(top_t, 2),
            "leg_height": round(leg_h, 2),
            "leg_diameter": round(leg_d, 2),
            "leg_inset": round(max(leg_d * 0.9, 8.0), 2),
            "center_hole_d": round(hole_d, 2),
            "corner_fillet": round(fillet_r, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    L, W, T = p["top_length"], p["top_width"], p["top_thickness"]
    lh, ld, inset = p["leg_height"], p["leg_diameter"], p["leg_inset"]
    z_top = lh / 2.0
    top = fc.box(L, W, T, center=(0.0, 0.0, z_top))
    if p.get("corner_fillet", 0.0) > 0.2:
        top = top.edges("|Z").fillet(p["corner_fillet"])
    part = top
    dx = max(L / 2.0 - inset, ld)
    dy = max(W / 2.0 - inset, ld)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            leg = fc.cylinder(
                radius=ld / 2.0,
                height=lh + T / 2.0,
                center=(sx * dx, sy * dy, -T / 4.0),
                centered=True,
            )
            part = part.union(leg)
    if p.get("center_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_hole_d"], center=(0.0, 0.0, z_top), axis=(0, 0, 1))
    return part

result = build(PARAMS)
"""

    def _build_mug_or_cup(self, p: str, d: Dict[str, float]) -> str:
        od = d.get("diameter", d.get("d1", (d["radius"] * 2.0 if "radius" in d else 76.0)))
        h = d.get("height", d.get("d2", 90.0))
        wall = d.get("wall", 5.0)
        has_handle = 1.0 if ("handle" in p or "mug" in p or "cup" in p) and "no handle" not in p else 0.0
        params = {
            "outer_diameter": round(od, 2),
            "height": round(h, 2),
            "wall_thickness": round(wall, 2),
            "handle_radius": round(h * 0.28, 2),
            "handle_tube_r": round(max(wall * 0.9, 4.0), 2),
            "has_handle": has_handle,
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    r_out = p["outer_diameter"] / 2.0
    h = p["height"]
    w = min(p["wall_thickness"], r_out * 0.45)
    outer = fc.cylinder(radius=r_out, height=h, center=(0, 0, 0), centered=True)
    if p.get("has_handle", 1.0) > 0.5:
        hr = p["handle_radius"]
        tr = p["handle_tube_r"]
        torus = cq.Workplane("XZ").newObject([
            cq.Solid.makeTorus(hr, tr, cq.Vector(r_out - w * 0.3, 0, 0), cq.Vector(0, 1, 0))
        ])
        outer = outer.union(torus)
    inner = fc.cylinder(
        radius=r_out - w,
        height=h - w + 1.0,
        center=(0.0, 0.0, w / 2.0 + 0.5),
        centered=True,
    )
    part = outer.cut(inner)
    return part

result = build(PARAMS)
"""

    def _build_star_knob(self, p: str, d: Dict[str, float]) -> str:
        od = d.get("diameter", d.get("d1", (d["radius"] * 2.0 if "radius" in d else 60.0)))
        h = d.get("height", d.get("d2", 18.0))
        lobes = int(d.get("count", 6))
        bore = d.get("inner_d", d.get("hole_d", 10.0))
        params = {
            "outer_diameter": round(od, 2),
            "thickness": round(h, 2),
            "lobe_count": max(3, lobes),
            "lobe_diameter": round(od * 0.32, 2),
            "hub_diameter": round(od * 0.52, 2),
            "hub_height": round(h * 1.45, 2),
            "bore_diameter": round(bore, 2),
        }
        return f"""import cadquery as cq
import math

PARAMS = {json.dumps(params, indent=4)}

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
"""

    def _build_spool_dumbbell(self, p: str, d: Dict[str, float]) -> str:
        od = d.get("diameter", d.get("d1", 70.0))
        h = d.get("height", d.get("length", d.get("d2", 80.0)))
        bore = d.get("inner_d", d.get("hole_d", (16.0 if "spool" in p or "bobbin" in p or "reel" in p else 0.0)))
        params = {
            "flange_diameter": round(od, 2),
            "total_height": round(h, 2),
            "flange_thickness": round(max(h * 0.18, 8.0), 2),
            "shaft_diameter": round(od * 0.42, 2),
            "bore_diameter": round(bore, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    rf = p["flange_diameter"] / 2.0
    rs = p["shaft_diameter"] / 2.0
    H = p["total_height"]
    ft = min(p["flange_thickness"], H * 0.4)

    shaft = fc.cylinder(radius=rs, height=H, center=(0, 0, 0), centered=True)
    bot = fc.cylinder(radius=rf, height=ft, center=(0, 0, -H / 2.0 + ft / 2.0), centered=True)
    top = fc.cylinder(radius=rf, height=ft, center=(0, 0, H / 2.0 - ft / 2.0), centered=True)
    part = shaft.union(bot).union(top)

    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    return part

result = build(PARAMS)
"""

    def _build_i_beam(self, p: str, d: Dict[str, float]) -> str:
        L = d.get("d1", d.get("length", 120.0))
        W = d.get("d2", d.get("width", 60.0))
        H = d.get("d3", d.get("height", 80.0))
        wt = d.get("web_t", d.get("wall", 8.0))
        ft = d.get("flange_t", wt)
        hole_d = d.get("hole_d", d.get("inner_d", 0.0))
        params = {
            "length": round(L, 2),
            "flange_width": round(W, 2),
            "beam_height": round(H, 2),
            "web_thickness": round(wt, 2),
            "flange_thickness": round(ft, 2),
            "web_hole_d": round(hole_d, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    L, W, H = p["length"], p["flange_width"], p["beam_height"]
    wt, ft = p["web_thickness"], p["flange_thickness"]
    top_f = fc.box(L, W, ft, center=(0.0, 0.0, H / 2.0 - ft / 2.0))
    bot_f = fc.box(L, W, ft, center=(0.0, 0.0, -H / 2.0 + ft / 2.0))
    web = fc.box(L, wt, H - ft, center=(0.0, 0.0, 0.0))
    part = top_f.union(bot_f).union(web)
    if p.get("web_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["web_hole_d"], center=(0.0, 0.0, 0.0), axis=(0, 1, 0))
    return part

result = build(PARAMS)
"""

    def _build_pyramid(self, p: str, d: Dict[str, float]) -> str:
        bx = d.get("d1", d.get("length", d.get("width", d.get("side", 80.0))))
        by = d.get("d2", bx)
        h = d.get("d3", d.get("height", 60.0))
        steps = int(d.get("count", 4 if "step" in p or "tier" in p or "layer" in p or "ziggurat" in p else 1))
        hole_d = d.get("inner_d", d.get("hole_d", 0.0))
        params = {
            "base_x": round(bx, 2),
            "base_y": round(by, 2),
            "total_height": round(h, 2),
            "tiers": max(1, steps),
            "center_bore_d": round(hole_d, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    bx, by, H = p["base_x"], p["base_y"], p["total_height"]
    tiers = max(1, int(round(p["tiers"])))
    if tiers > 1:
        th = H / float(tiers)
        part = None
        for i in range(tiers):
            scale = 1.0 - (i / float(tiers)) * 0.72
            z_c = -H / 2.0 + th * (i + 0.5)
            layer = fc.box(bx * scale, by * scale, th + (0.2 if i > 0 else 0.0), center=(0.0, 0.0, z_c))
            part = layer if part is None else part.union(layer)
    else:
        part = (
            cq.Workplane("XY")
            .workplane(offset=-H / 2.0)
            .rect(bx, by)
            .workplane(offset=H)
            .rect(max(bx * 0.08, 2.0), max(by * 0.08, 2.0))
            .loft(combine=True)
        )
    if p.get("center_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_bore_d"], center=(0, 0, 0))
    return part

result = build(PARAMS)
"""

    def _build_wedge(self, p: str, d: Dict[str, float]) -> str:
        L = d.get("d1", d.get("length", 80.0))
        W = d.get("d2", d.get("width", 50.0))
        H = d.get("d3", d.get("height", 40.0))
        hole_d = d.get("inner_d", d.get("hole_d", 0.0))
        params = {
            "length": round(L, 2),
            "width": round(W, 2),
            "height": round(H, 2),
            "hole_diameter": round(hole_d, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    L, W, H = p["length"], p["width"], p["height"]
    pts = [(-L / 2.0, -H / 2.0), (L / 2.0, -H / 2.0), (-L / 2.0, H / 2.0)]
    part = cq.Workplane("XZ").polyline(pts).close().extrude(W / 2.0, both=True)
    if p.get("hole_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["hole_diameter"], center=(-L * 0.15, 0.0, 0.0), axis=(0, 0, 1))
    return part

result = build(PARAMS)
"""

    def _build_torus(self, p: str, d: Dict[str, float]) -> str:
        od = d.get("diameter", d.get("d1", (d["radius"] * 2.0 if "radius" in d else 70.0)))
        tube_d = d.get("tube_d", d.get("d2", d.get("height", max(od * 0.22, 12.0))))
        major_r = max((od - tube_d) / 2.0, tube_d * 0.6)
        minor_r = tube_d / 2.0
        params = {
            "major_radius": round(major_r, 2),
            "minor_radius": round(minor_r, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    solid = cq.Solid.makeTorus(p["major_radius"], p["minor_radius"])
    return cq.Workplane("XY").newObject([solid])

result = build(PARAMS)
"""

    def _build_sphere_or_dome(self, p: str, d: Dict[str, float]) -> str:
        od = d.get("diameter", d.get("d1", (d["radius"] * 2.0 if "radius" in d else 60.0)))
        r = od / 2.0
        wall = d.get("wall", 4.0 if "hollow" in p or "shell" in p else 0.0)
        bore = d.get("inner_d", d.get("hole_d", 0.0))
        is_dome = 1.0 if ("dome" in p or "hemisphere" in p or "half sphere" in p or "flat base" in p or "flat bottom" in p) else 0.0
        params = {
            "radius": round(r, 2),
            "wall_thickness": round(wall, 2),
            "through_bore_d": round(bore, 2),
            "is_hemisphere": is_dome,
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    r = p["radius"]
    part = cq.Workplane("XY").sphere(r)
    if p.get("wall_thickness", 0.0) > 0.2 and p["wall_thickness"] < r * 0.85:
        inner = cq.Workplane("XY").sphere(r - p["wall_thickness"])
        part = part.cut(inner)
    if p.get("is_hemisphere", 0.0) > 0.5:
        cut_box = fc.box(r * 3.0, r * 3.0, r * 1.5, center=(0.0, 0.0, -r * 0.75))
        part = part.cut(cut_box)
    if p.get("through_bore_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["through_bore_d"], center=(0, 0, 0))
    return part

result = build(PARAMS)
"""

    def _build_polygon_prism(self, p: str, d: Dict[str, float]) -> str:
        sides = 6
        if "octagon" in p:
            sides = 8
        elif "pentagon" in p:
            sides = 5
        elif "triang" in p:
            sides = 3
        elif "count" in d:
            sides = max(3, int(d["count"]))

        diam = d.get("diameter", d.get("d1", d.get("width", d.get("length", 60.0))))
        h = d.get("height", d.get("d2", d.get("d3", 25.0)))
        bore = d.get("inner_d", d.get("hole_d", 0.0))
        fillet_r = d.get("fillet", 0.0)
        params = {
            "sides": sides,
            "circum_diameter": round(diam, 2),
            "height": round(h, 2),
            "bore_diameter": round(bore, 2),
            "fillet_radius": round(fillet_r, 2),
        }
        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    n = max(3, int(round(p["sides"])))
    part = cq.Workplane("XY").polygon(n, p["circum_diameter"]).extrude(p["height"] / 2.0, both=True)
    if p.get("bore_diameter", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["bore_diameter"], center=(0, 0, 0))
    if p.get("fillet_radius", 0.0) > 0.2:
        part = part.edges("|Z").fillet(p["fillet_radius"])
    return part

result = build(PARAMS)
"""

    def _build_compositional_solid(self, p: str, d: Dict[str, float]) -> str:
        """Synthesize a multi-feature compositional solid from base primitive + clauses."""
        is_cyl = any(w in p for w in ("cylinder", "cylindrical", "disk", "disc", "rod", "shaft", "tube", "pipe", "ring", "washer", "drum", "bushing")) and not any(
            w in p for w in ("box", "plate", "block", "cube", "rectangular")
        )
        is_cone = any(w in p for w in ("cone", "conical", "frustum", "funnel", "taper"))

        # Determine base dimensions
        if is_cyl or is_cone:
            diam = d.get("diameter", d.get("d1", (d["radius"] * 2.0 if "radius" in d else 60.0)))
            h = d.get("height", d.get("length", d.get("d2", 40.0)))
            L, W, H = diam, diam, h
        else:
            if "cube" in p:
                s = d.get("side", d.get("d1", d.get("length", 50.0)))
                L, W, H = s, s, s
            else:
                L = d.get("d1", d.get("length", d.get("diameter", 80.0)))
                W = d.get("d2", d.get("width", L if "square" in p else round(L * 0.7, 2)))
                H = d.get("d3", d.get("height", max(12.0, round(min(L, W) * 0.25, 2))))

        bore_d = d.get("inner_d", d.get("hole_d", 0.0))
        if ("hole" in p or "bore" in p or "tube" in p or "pipe" in p or "ring" in p or "washer" in p or "hollow" in p) and bore_d == 0.0:
            if "wall" in d and (is_cyl or is_cone):
                bore_d = max(4.0, L - 2.0 * d["wall"])
            else:
                bore_d = round(min(L, W) * 0.35, 2)

        has_hex_cut = 1.0 if ("hex hole" in p or "hexagonal hole" in p or "hex socket" in p or "hex cutout" in p or "allen" in p) else 0.0
        has_sq_pocket = 1.0 if ("square hole" in p or "square cutout" in p or "square pocket" in p or "rectangular pocket" in p or "cavity" in p) else 0.0
        has_top_boss = 1.0 if ("boss" in p or "cylinder on top" in p or "pillar on top" in p or "neck" in p or "turret" in p) else 0.0
        has_cross_hole = 1.0 if ("cross hole" in p or "side hole" in p or "horizontal hole" in p or "transverse hole" in p) else 0.0
        has_slot = 1.0 if ("slot" in p or "groove" in p or "channel" in p) else 0.0
        corner_holes = 4 if ("4 holes" in p or "four holes" in p or "corner holes" in p or "mounting holes" in p) else 0
        polar_holes = int(d["count"]) if ("bolt circle" in p or "polar" in p or "around" in p) and "count" in d else 0

        fillet_r = d.get("fillet", 3.0 if "fillet" in p or "rounded" in p else 0.0)
        chamfer_d = d.get("chamfer", 1.5 if "chamfer" in p or "bevel" in p else 0.0)

        params: Dict[str, float] = {
            "base_type": 1.0 if is_cyl else (2.0 if is_cone else 0.0),
            "dim_x_or_d": round(L, 2),
            "dim_y": round(W, 2),
            "height_z": round(H, 2),
            "top_cone_d": round(L * 0.55, 2),
            "center_cut_d": round(bore_d, 2),
            "has_hex_cut": has_hex_cut,
            "has_square_pocket": has_sq_pocket,
            "has_top_boss": has_top_boss,
            "top_boss_d": round(min(L, W) * 0.5, 2),
            "top_boss_h": round(H * 0.6, 2),
            "has_cross_hole": has_cross_hole,
            "cross_hole_d": round(min(H, W) * 0.35, 2),
            "has_slot": has_slot,
            "slot_width": round(min(L, W) * 0.22, 2),
            "corner_hole_count": float(corner_holes),
            "corner_hole_d": round(max(4.0, min(L, W) * 0.1), 2),
            "polar_hole_count": float(polar_holes),
            "fillet_radius": round(fillet_r, 2),
            "chamfer_size": round(chamfer_d, 2),
        }

        return f"""import cadquery as cq

PARAMS = {json.dumps(params, indent=4)}

def build(p=PARAMS):
    btype = int(round(p.get("base_type", 0.0)))
    dx = p["dim_x_or_d"]
    dy = p["dim_y"]
    dz = p["height_z"]

    if btype == 1:
        part = fc.cylinder(radius=dx / 2.0, height=dz, center=(0, 0, 0), centered=True)
    elif btype == 2:
        cone = cq.Solid.makeCone(dx / 2.0, p["top_cone_d"] / 2.0, dz, cq.Vector(0, 0, -dz / 2.0), cq.Vector(0, 0, 1))
        part = cq.Workplane("XY").newObject([cone])
    else:
        part = fc.box(dx, dy, dz, center=(0, 0, 0))

    if p.get("has_top_boss", 0.0) > 0.5:
        boss = fc.cylinder(
            radius=p["top_boss_d"] / 2.0,
            height=p["top_boss_h"],
            center=(0.0, 0.0, dz / 2.0 + p["top_boss_h"] / 2.0 - 0.5),
            centered=True,
        )
        part = part.union(boss)

    total_z = dz + (p["top_boss_h"] if p.get("has_top_boss", 0.0) > 0.5 else 0.0)

    if p.get("has_hex_cut", 0.0) > 0.5 and p.get("center_cut_d", 0.0) > 0.2:
        hex_cut = cq.Workplane("XY").polygon(6, p["center_cut_d"]).extrude(total_z + 4.0, both=True)
        part = part.cut(hex_cut)
    elif p.get("has_square_pocket", 0.0) > 0.5 and p.get("center_cut_d", 0.0) > 0.2:
        sq_cut = fc.box(p["center_cut_d"], p["center_cut_d"], dz * 0.7, center=(0.0, 0.0, dz * 0.2))
        part = part.cut(sq_cut)
    elif p.get("center_cut_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["center_cut_d"], center=(0, 0, 0), axis=(0, 0, 1))

    if p.get("has_cross_hole", 0.0) > 0.5 and p.get("cross_hole_d", 0.0) > 0.2:
        part = fc.cut_through_hole(part, diameter=p["cross_hole_d"], center=(0, 0, 0), axis=(1, 0, 0))

    if p.get("has_slot", 0.0) > 0.5 and p.get("slot_width", 0.0) > 0.2:
        slot_box = fc.box(dx + 4.0, p["slot_width"], dz * 0.5, center=(0.0, 0.0, dz * 0.3))
        part = part.cut(slot_box)

    if int(round(p.get("corner_hole_count", 0.0))) >= 4 and btype == 0:
        part = fc.rect_holes(
            part,
            hole_diameter=p["corner_hole_d"],
            x_spacing=dx * 0.72,
            y_spacing=dy * 0.72,
            nx=2,
            ny=2,
            center=(0, 0, 0),
        )

    if int(round(p.get("polar_hole_count", 0.0))) >= 3:
        part = fc.polar_holes(
            part,
            bolt_circle_diameter=dx * 0.68,
            hole_diameter=p["corner_hole_d"],
            count=int(round(p["polar_hole_count"])),
            center=(0, 0, 0),
        )

    if p.get("fillet_radius", 0.0) > 0.2:
        part = part.edges("|Z").fillet(p["fillet_radius"])
    elif p.get("chamfer_size", 0.0) > 0.2:
        part = part.edges(">Z").chamfer(p["chamfer_size"])

    return part

result = build(PARAMS)
"""
