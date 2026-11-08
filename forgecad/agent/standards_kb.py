"""Engineering Standards Knowledge Base (`BenchCAD` & `Text2CAD-Bench` L4 Spec Compiler).

Solves Edge Case #7 (Underspecified Domain-Jargon Prompts):
Automatically resolves ISO metric fasteners (`M2`..`M24`), NEMA stepper mounts (`NEMA 14/17/23/34`),
standard bearings (`608`, `6000`..`6202`), and compiles natural language prompts into
executable `CADSpecAssertions` (`CADTests`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from forgecad.eval.cad_tests import CADSpecAssertions


# ISO 273 / ISO 4762 / ISO 4014 Metric Fastener Table (dimensions in mm)
ISO_METRIC_FASTENERS: Dict[str, Dict[str, float]] = {
    "M2": {"nominal_d": 2.0, "pitch": 0.4, "clearance_close": 2.2, "clearance_medium": 2.4, "tap_drill": 1.6, "cbore_d": 4.4, "cbore_h": 2.0, "hex_flats": 4.0, "hex_h": 1.4},
    "M2.5": {"nominal_d": 2.5, "pitch": 0.45, "clearance_close": 2.7, "clearance_medium": 2.9, "tap_drill": 2.05, "cbore_d": 5.4, "cbore_h": 2.5, "hex_flats": 5.0, "hex_h": 1.7},
    "M3": {"nominal_d": 3.0, "pitch": 0.5, "clearance_close": 3.2, "clearance_medium": 3.4, "tap_drill": 2.5, "cbore_d": 6.5, "cbore_h": 3.0, "hex_flats": 5.5, "hex_h": 2.0},
    "M4": {"nominal_d": 4.0, "pitch": 0.7, "clearance_close": 4.3, "clearance_medium": 4.5, "tap_drill": 3.3, "cbore_d": 8.0, "cbore_h": 4.0, "hex_flats": 7.0, "hex_h": 2.8},
    "M5": {"nominal_d": 5.0, "pitch": 0.8, "clearance_close": 5.3, "clearance_medium": 5.5, "tap_drill": 4.2, "cbore_d": 9.5, "cbore_h": 5.0, "hex_flats": 8.0, "hex_h": 3.5},
    "M6": {"nominal_d": 6.0, "pitch": 1.0, "clearance_close": 6.4, "clearance_medium": 6.6, "tap_drill": 5.0, "cbore_d": 11.0, "cbore_h": 6.0, "hex_flats": 10.0, "hex_h": 4.0},
    "M8": {"nominal_d": 8.0, "pitch": 1.25, "clearance_close": 8.4, "clearance_medium": 9.0, "tap_drill": 6.8, "cbore_d": 14.5, "cbore_h": 8.0, "hex_flats": 13.0, "hex_h": 5.3},
    "M10": {"nominal_d": 10.0, "pitch": 1.5, "clearance_close": 10.5, "clearance_medium": 11.0, "tap_drill": 8.5, "cbore_d": 17.5, "cbore_h": 10.0, "hex_flats": 16.0, "hex_h": 6.4},
    "M12": {"nominal_d": 12.0, "pitch": 1.75, "clearance_close": 13.0, "clearance_medium": 13.5, "tap_drill": 10.2, "cbore_d": 20.0, "cbore_h": 12.0, "hex_flats": 18.0, "hex_h": 7.5},
    "M16": {"nominal_d": 16.0, "pitch": 2.0, "clearance_close": 17.0, "clearance_medium": 17.5, "tap_drill": 14.0, "cbore_d": 26.0, "cbore_h": 16.0, "hex_flats": 24.0, "hex_h": 10.0},
    "M20": {"nominal_d": 20.0, "pitch": 2.5, "clearance_close": 21.0, "clearance_medium": 22.0, "tap_drill": 17.5, "cbore_d": 33.0, "cbore_h": 20.0, "hex_flats": 30.0, "hex_h": 12.5},
}

# Standard NEMA Stepper Motor Mounting Dimensions (in mm)
NEMA_MOUNTS: Dict[str, Dict[str, float]] = {
    "NEMA 14": {"frame_width": 35.2, "hole_spacing": 26.0, "pilot_bore_d": 22.0, "mount_hole_d": 3.2, "shaft_d": 5.0},
    "NEMA 17": {"frame_width": 42.3, "hole_spacing": 31.0, "pilot_bore_d": 22.0, "mount_hole_d": 3.2, "shaft_d": 5.0},
    "NEMA 23": {"frame_width": 57.2, "hole_spacing": 47.14, "pilot_bore_d": 38.1, "mount_hole_d": 5.2, "shaft_d": 6.35},
    "NEMA 34": {"frame_width": 86.0, "hole_spacing": 69.6, "pilot_bore_d": 73.0, "mount_hole_d": 6.6, "shaft_d": 14.0},
}

# Standard Metric Radial Ball Bearings (in mm)
STANDARD_BEARINGS: Dict[str, Dict[str, float]] = {
    "608": {"inner_d": 8.0, "outer_d": 22.0, "width": 7.0},
    "6000": {"inner_d": 10.0, "outer_d": 26.0, "width": 8.0},
    "6001": {"inner_d": 12.0, "outer_d": 28.0, "width": 8.0},
    "6002": {"inner_d": 15.0, "outer_d": 32.0, "width": 9.0},
    "6200": {"inner_d": 10.0, "outer_d": 30.0, "width": 9.0},
    "6201": {"inner_d": 12.0, "outer_d": 32.0, "width": 10.0},
    "6202": {"inner_d": 15.0, "outer_d": 35.0, "width": 11.0},
}

# DIN 6885 / ISO R773 Parallel Keyway Standard Dimensions (in mm)
# Maps shaft/bore diameter range label -> (min_d, max_d, width_mm, shaft_depth_mm, hub_depth_mm)
DIN_6885_KEYWAYS: Dict[str, Dict[str, float]] = {
    "6-8": {"min_d": 6.0, "max_d": 8.0, "width_mm": 2.0, "shaft_depth_mm": 1.2, "hub_depth_mm": 1.0},
    "8-10": {"min_d": 8.0, "max_d": 10.0, "width_mm": 3.0, "shaft_depth_mm": 1.8, "hub_depth_mm": 1.4},
    "10-12": {"min_d": 10.0, "max_d": 12.0, "width_mm": 4.0, "shaft_depth_mm": 2.5, "hub_depth_mm": 1.8},
    "12-17": {"min_d": 12.0, "max_d": 17.0, "width_mm": 5.0, "shaft_depth_mm": 3.0, "hub_depth_mm": 2.3},
    "17-22": {"min_d": 17.0, "max_d": 22.0, "width_mm": 6.0, "shaft_depth_mm": 3.5, "hub_depth_mm": 2.8},
    "22-30": {"min_d": 22.0, "max_d": 30.0, "width_mm": 8.0, "shaft_depth_mm": 4.0, "hub_depth_mm": 3.3},
    "30-38": {"min_d": 30.0, "max_d": 38.0, "width_mm": 10.0, "shaft_depth_mm": 5.0, "hub_depth_mm": 3.3},
    "38-44": {"min_d": 38.0, "max_d": 44.0, "width_mm": 12.0, "shaft_depth_mm": 5.0, "hub_depth_mm": 3.3},
    "44-50": {"min_d": 44.0, "max_d": 50.0, "width_mm": 14.0, "shaft_depth_mm": 5.5, "hub_depth_mm": 3.8},
}


def lookup_din6885_keyway(bore_d: float) -> Dict[str, Any]:
    """Return standard DIN 6885 parallel keyway dimensions for a given shaft/bore diameter (in mm)."""
    d = float(bore_d)
    for rng, spec in DIN_6885_KEYWAYS.items():
        if spec["min_d"] <= d <= spec["max_d"]:
            return {
                "range": rng,
                "bore_d": d,
                "width_mm": spec["width_mm"],
                "shaft_depth_mm": spec["shaft_depth_mm"],
                "hub_depth_mm": spec["hub_depth_mm"],
                "width": spec["width_mm"],
                "depth": spec["hub_depth_mm"],
            }
    if d < 6.0:
        spec = DIN_6885_KEYWAYS["6-8"]
        rng = "6-8"
    else:
        spec = DIN_6885_KEYWAYS["44-50"]
        rng = "44-50"
    return {
        "range": rng,
        "bore_d": d,
        "width_mm": spec["width_mm"],
        "shaft_depth_mm": spec["shaft_depth_mm"],
        "hub_depth_mm": spec["hub_depth_mm"],
        "width": spec["width_mm"],
        "depth": spec["hub_depth_mm"],
    }


# ISO 54 Standard Spur Gear Modules (20-deg pressure angle full-depth teeth, in mm)
ISO_SPUR_GEAR_MODULES: Dict[float, Dict[str, float]] = {
    m: {
        "module_m": m,
        "addendum": 1.0 * m,
        "dedendum": 1.25 * m,
        "tooth_depth": 2.25 * m,
        "circular_pitch": round(3.14159265 * m, 4),
        "tooth_thickness": round(1.5708 * m, 4),
    }
    for m in (0.5, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
}


def compute_spur_gear_geometry(module_m: float, teeth_z: int) -> Dict[str, float]:
    """Compute standard ISO 54 20-deg involute spur gear diameters and tooth dimensions."""
    m = max(0.2, float(module_m))
    z = max(6, int(round(teeth_z)))
    pitch_d = m * z
    outer_d = m * (z + 2.0)
    root_d = max(m * (z - 2.5), m * 2.0)
    tooth_depth = 2.25 * m
    tooth_thickness = 1.5708 * m
    return {
        "module_m": round(m, 4),
        "teeth_z": float(z),
        "pitch_d": round(pitch_d, 4),
        "outer_d": round(outer_d, 4),
        "root_d": round(root_d, 4),
        "tooth_depth": round(tooth_depth, 4),
        "tooth_thickness": round(tooth_thickness, 4),
    }


def extract_engineering_standards(prompt: str) -> Dict[str, Any]:
    """Scan a natural-language prompt for engineering standard references and return exact dimensions."""
    if not prompt:
        return {"notes": [], "fasteners": {}, "nema": {}, "bearings": {}, "gears": {}, "keyways": {}}

    notes: List[str] = []
    matched_fasteners: Dict[str, Dict[str, float]] = {}
    matched_nema: Dict[str, Dict[str, float]] = {}
    matched_bearings: Dict[str, Dict[str, float]] = {}
    matched_gears: Dict[str, Dict[str, float]] = {}
    matched_keyways: Dict[str, Dict[str, Any]] = {}

    # Check ISO metric threads (e.g., M3, M4, M5, M6, M8, M10, M12)
    for m_match in re.finditer(r"\b(M(?:2\.5|20|16|12|10|2|3|4|5|6|8))\b", prompt, flags=re.IGNORECASE):
        key = m_match.group(1).upper()
        if key in ISO_METRIC_FASTENERS and key not in matched_fasteners:
            spec = ISO_METRIC_FASTENERS[key]
            matched_fasteners[key] = spec
            notes.append(
                f"Standard {key}: nominal Ø={spec['nominal_d']}mm, close clearance Ø={spec['clearance_close']}mm, "
                f"socket counterbore Ø={spec['cbore_d']}mm x {spec['cbore_h']}mm deep, hex head across-flats={spec['hex_flats']}mm."
            )

    # Check NEMA stepper motor standards
    for n_match in re.finditer(r"\bNEMA\s*[-_]?\s*(14|17|23|34)\b", prompt, flags=re.IGNORECASE):
        key = f"NEMA {n_match.group(1)}"
        if key in NEMA_MOUNTS and key not in matched_nema:
            spec = NEMA_MOUNTS[key]
            matched_nema[key] = spec
            notes.append(
                f"Standard {key} Motor Mount: frame={spec['frame_width']}x{spec['frame_width']}mm, "
                f"4 mounting holes spaced {spec['hole_spacing']}mmx{spec['hole_spacing']}mm (Ø={spec['mount_hole_d']}mm), "
                f"central pilot bore Ø={spec['pilot_bore_d']}mm."
            )

    # Check standard bearings
    for b_match in re.finditer(r"\b(608|6000|6001|6002|6200|6201|6202)\s*(?:ZZ|2RS|bearing)?\b", prompt, flags=re.IGNORECASE):
        key = b_match.group(1)
        if key in STANDARD_BEARINGS and key not in matched_bearings:
            spec = STANDARD_BEARINGS[key]
            matched_bearings[key] = spec
            notes.append(
                f"Standard {key} Bearing: ID={spec['inner_d']}mm, OD={spec['outer_d']}mm, width={spec['width']}mm."
            )

    # Check ISO spur gear specifications (e.g., "module 2", "m=2", "20 teeth", "z=20")
    p_low = prompt.lower()
    mod_match = re.search(r"\b(?:module|mod)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\b|\bm\s*[=:]\s*(\d+(?:\.\d+)?)\b", p_low)
    teeth_match = re.search(r"\b(\d+)\s*[- ]?(?:teeth|tooth)\b|\bz\s*[=:]\s*(\d+)\b", p_low)
    if mod_match or teeth_match or "spur gear" in p_low:
        m_val = float(mod_match.group(1) or mod_match.group(2)) if mod_match else 2.0
        z_val = int(teeth_match.group(1) or teeth_match.group(2)) if teeth_match else 20
        gear_spec = compute_spur_gear_geometry(m_val, z_val)
        gear_key = f"M{m_val:g}_Z{z_val}"
        matched_gears[gear_key] = gear_spec
        notes.append(
            f"ISO Spur Gear ({gear_key}): module={gear_spec['module_m']}mm, teeth={int(gear_spec['teeth_z'])}, "
            f"pitch Ø={gear_spec['pitch_d']}mm, outer Ø={gear_spec['outer_d']}mm, root Ø={gear_spec['root_d']}mm, "
            f"tooth thickness={gear_spec['tooth_thickness']}mm."
        )

    # Check DIN 6885 keyway references
    if any(k in p_low for k in ("keyway", "keyed", "din 6885", "din6885")):
        bore_match = re.search(
            r"(?:bore|shaft|inner|id)\s*(?:diameter|d|of|=|:)?\s*(?:ø)?\s*(\d+(?:\.\d+)?)",
            p_low,
        )
        bore_d = float(bore_match.group(1)) if bore_match else 12.0
        kw_spec = lookup_din6885_keyway(bore_d)
        matched_keyways[f"DIN6885_{kw_spec['range']}"] = kw_spec
        notes.append(
            f"Standard DIN 6885 Keyway (bore Ø={bore_d}mm, range {kw_spec['range']}mm): "
            f"width={kw_spec['width_mm']}mm, hub depth={kw_spec['hub_depth_mm']}mm, shaft depth={kw_spec['shaft_depth_mm']}mm."
        )

    return {
        "notes": notes,
        "fasteners": matched_fasteners,
        "nema": matched_nema,
        "bearings": matched_bearings,
        "gears": matched_gears,
        "keyways": matched_keyways,
    }


def compile_assertions_from_prompt(prompt: str) -> CADSpecAssertions:
    """Automatically compile a natural language CAD prompt into executable `CADSpecAssertions`."""
    spec = CADSpecAssertions(
        require_valid_brep=True,
        require_watertight=True,
        expected_num_solids=1,
    )
    if not prompt:
        return spec

    p_low = prompt.lower()

    # 1. Detect explicit A x B x C bounding box dimensions (e.g. "100 x 60 x 10 mm" or "80mm x 40mm x 20mm")
    dim_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(?:mm|cm)?",
        p_low,
    )
    if dim_match and not any(w in p_low for w in ("leg", "boss", "fin", "handle", "pillar", "turret")):
        d1, d2, d3 = float(dim_match.group(1)), float(dim_match.group(2)), float(dim_match.group(3))
        spec.expected_bbox_size = (d1, d2, d3)
        spec.allow_rotated_bbox_match = True

    # 2. Detect explicit hole counts (e.g., "4 mounting holes", "6 bolt holes", "a central hole and 4 corner holes")
    word_to_int = {
        "one": 1, "single": 1, "two": 2, "three": 3, "four": 4,
        "five": 5, "six": 6, "eight": 8, "ten": 10, "twelve": 12,
    }
    hole_counts: List[int] = []
    for m in re.finditer(
        r"\b(\d+|one|single|two|three|four|five|six|eight|ten|twelve)\s+(?!(?:mm|cm|in|inch|deg)\b)(?:(?:\w+[- ]){0,2})?(?:holes?|bores?)\b",
        p_low,
    ):
        tok = m.group(1)
        val = int(tok) if tok.isdigit() else word_to_int.get(tok, 0)
        if val > 0:
            hole_counts.append(val)

    if hole_counts:
        # If multiple hole groups are mentioned (e.g. "1 central bore and 4 corner holes"), sum them as minimum
        total_holes = sum(hole_counts) if len(hole_counts) <= 2 else max(hole_counts)
        spec.min_cylindrical_holes = max(1, min(total_holes, 24))
    elif any(w in p_low for w in ("hole", "bore", "pipe", "tube")) and not any(w in p_low for w in ("hex hole", "hexagonal hole", "square hole")):
        spec.min_cylindrical_holes = 1

    # 3. Detect cylindrical / round part requirements
    if any(
        w in p_low
        for w in (
            "cylinder", "cylindrical", "flange", "shaft", "pipe", "hole", "bore",
            "fillet", "round", "wheel", "pulley", "bushing", "gear", "collar",
            "elbow", "insulator", "standoff",
        )
    ):
        spec.require_cylindrical_faces = True

    # 4. Detect fillet / chamfer / cone / taper
    if any(w in p_low for w in ("fillet", "rounded", "cone", "conical", "taper", "frustum", "countersink", "loft")):
        spec.require_conical_or_toroidal_faces = True

    return spec
