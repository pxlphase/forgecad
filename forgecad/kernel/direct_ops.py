"""Interactive SolidWorks/FreeCAD-Style Direct CAD Feature Operations (`direct_ops.py`).

Modifies a parametric `CadQuery` script (`code`) by:
1. Injecting new named feature parameters into `PARAMS = {...}` (e.g. `feat1_hole_d`) so
   every interactively added feature immediately gets real-time UI sliders.
2. Appending a clean, composable feature function `_apply_feature_N(part, p)` chained onto
   `build(PARAMS)` / `result` so it works on any script structure (both `build(PARAMS)`
   and raw LLM / open-weight `CadQuery` scripts).
3. Verifying compilation via `execute_cad_script`; if an operation fails, returns a clear
   error message while preserving the previous valid code intact.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

from forgecad.kernel.safe_cq import ExecutionResult, execute_cad_script


SUPPORTED_DIRECT_OPS: Tuple[str, ...] = (
    "through_hole",
    "blind_hole",
    "counterbore_hole",
    "extrude_boss",
    "cut_pocket",
    "polar_holes",
    "rect_holes",
    "cut_slot",
    "engrave_text",
    "emboss_text",
    "fillet",
    "chamfer",
    "shell",
)


def _next_feature_index(code: str) -> int:
    """Find the next sequential feature index `N` (1-based) in `code`."""
    indices: List[int] = []
    for m in re.finditer(r"\bfeat(\d+)_", code):
        indices.append(int(m.group(1)))
    for m in re.finditer(r"\b_apply_feature_(\d+)\b", code):
        indices.append(int(m.group(1)))
    return (max(indices) + 1) if indices else 1


def _resolve_face_frame(
    op_params: Dict[str, Any],
    selected_face: Optional[Dict[str, Any]],
    prefer_cylinder_axis: bool = False,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Resolve 3D center `(cx, cy, cz)` and outward normal/axis `(nx, ny, nz)`."""
    cx, cy, cz = 0.0, 0.0, 0.0
    nx, ny, nz = 0.0, 0.0, 1.0

    face_name = str(op_params.get("face", "")).strip().lower()
    face_normals = {
        "top": (0.0, 0.0, 1.0),
        "+z": (0.0, 0.0, 1.0),
        "bottom": (0.0, 0.0, -1.0),
        "-z": (0.0, 0.0, -1.0),
        "front": (0.0, -1.0, 0.0),
        "-y": (0.0, -1.0, 0.0),
        "back": (0.0, 1.0, 0.0),
        "+y": (0.0, 1.0, 0.0),
        "right": (1.0, 0.0, 0.0),
        "+x": (1.0, 0.0, 0.0),
        "left": (-1.0, 0.0, 0.0),
        "-x": (-1.0, 0.0, 0.0),
    }
    if face_name in face_normals:
        nx, ny, nz = face_normals[face_name]

    if selected_face:
        c = selected_face.get("center")
        if isinstance(c, (list, tuple)) and len(c) == 3:
            cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        n = selected_face.get("normal")
        if isinstance(n, (list, tuple)) and len(n) == 3:
            nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
        if prefer_cylinder_axis and selected_face.get("geom_type") == "CYLINDER":
            cyl_ax = selected_face.get("cylinder_axis")
            if isinstance(cyl_ax, (list, tuple)) and len(cyl_ax) == 3:
                nx, ny, nz = float(cyl_ax[0]), float(cyl_ax[1]), float(cyl_ax[2])

    if "center" in op_params and isinstance(op_params["center"], (list, tuple)) and len(op_params["center"]) == 3:
        c = op_params["center"]
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
    else:
        if "cx" in op_params:
            cx = float(op_params["cx"])
        if "cy" in op_params:
            cy = float(op_params["cy"])
        if "cz" in op_params:
            cz = float(op_params["cz"])

    for key in ("axis", "normal"):
        if key in op_params and isinstance(op_params[key], (list, tuple)) and len(op_params[key]) == 3:
            a = op_params[key]
            nx, ny, nz = float(a[0]), float(a[1]), float(a[2])
            break
    else:
        if "nx" in op_params or "ny" in op_params or "nz" in op_params:
            nx = float(op_params.get("nx", nx))
            ny = float(op_params.get("ny", ny))
            nz = float(op_params.get("nz", nz))

    norm = (nx * nx + ny * ny + nz * nz) ** 0.5
    if norm > 1e-9:
        nx, ny, nz = nx / norm, ny / norm, nz / norm
    else:
        nx, ny, nz = 0.0, 0.0, 1.0

    return (round(cx, 4), round(cy, 4), round(cz, 4)), (round(nx, 4), round(ny, 4), round(nz, 4))


def _infer_face_selector_from_normal(normal: Tuple[float, float, float]) -> str:
    """Infer a CadQuery directional face selector (`>Z`, `<Z`, `>X`, `<X`, `>Y`, `<Y`) from a face normal."""
    nx, ny, nz = normal
    abs_vals = [abs(nx), abs(ny), abs(nz)]
    max_i = int(abs_vals.index(max(abs_vals)))
    if max_i == 0:
        return ">X" if nx >= 0 else "<X"
    if max_i == 1:
        return ">Y" if ny >= 0 else "<Y"
    return ">Z" if nz >= 0 else "<Z"


def _inject_params_into_code(code: str, new_params: Dict[str, Any]) -> str:
    """Inject `new_params` into top-level `PARAMS = {...}` dict or create one if absent."""
    if not new_params:
        return code

    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in tree.body:
            target_name = None
            val_node = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                val_node = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                target_name = node.target.id
                val_node = node.value

            if target_name == "PARAMS" and isinstance(val_node, ast.Dict):
                existing: Dict[str, Any] = {}
                for k_node, v_node in zip(val_node.keys, val_node.values):
                    if k_node is not None and v_node is not None:
                        try:
                            k_val = ast.literal_eval(k_node)
                            v_val = ast.literal_eval(v_node)
                            existing[str(k_val)] = v_val
                        except Exception:
                            pass
                existing.update(new_params)
                dict_lines = ["PARAMS = {"]
                for k, v in existing.items():
                    if isinstance(v, int) and not isinstance(v, bool):
                        dict_lines.append(f'    "{k}": {int(v)},')
                    elif isinstance(v, float):
                        dict_lines.append(f'    "{k}": {round(float(v), 4)},')
                    else:
                        dict_lines.append(f'    "{k}": {repr(v)},')
                dict_lines.append("}")

                start_idx = node.lineno - 1
                end_idx = (node.end_lineno or node.lineno)
                updated_lines = lines[:start_idx] + dict_lines + lines[end_idx:]
                return "\n".join(updated_lines) + "\n"

    # If no top-level PARAMS dict was found, insert one right after top-level imports
    dict_lines = ["PARAMS = {"]
    for k, v in new_params.items():
        if isinstance(v, int) and not isinstance(v, bool):
            dict_lines.append(f'    "{k}": {int(v)},')
        elif isinstance(v, float):
            dict_lines.append(f'    "{k}": {round(float(v), 4)},')
        else:
            dict_lines.append(f'    "{k}": {repr(v)},')
    dict_lines.append("}")

    insert_at = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from ") or stripped.startswith("#") or not stripped:
            insert_at = i + 1
        else:
            break

    updated_lines = lines[:insert_at] + [""] + dict_lines + [""] + lines[insert_at:]
    return "\n".join(updated_lines).lstrip("\n") + "\n"


def _build_feature_snippet(
    n: int,
    op_type: str,
    op_params: Dict[str, Any],
    selected_face: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Generate `(added_params, feature_code_block)` for feature `n` and `op_type`."""
    fn_name = f"_apply_feature_{n}"
    added_params: Dict[str, Any] = {}
    face_name = str(op_params.get("face", "")).strip().lower() or None

    if op_type == "through_hole":
        center, axis = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=True)
        diam = float(op_params.get("diameter", op_params.get("hole_diameter", 8.0)))
        offset_u = float(op_params.get("offset_u", 0.0))
        offset_v = float(op_params.get("offset_v", 0.0))

        k_d = f"feat{n}_hole_d"
        added_params[k_d] = round(diam, 4)

        has_offsets = ("offset_u" in op_params) or ("offset_v" in op_params) or abs(offset_u) > 1e-6 or abs(offset_v) > 1e-6
        if has_offsets:
            k_u = f"feat{n}_offset_u"
            k_v = f"feat{n}_offset_v"
            added_params[k_u] = round(offset_u, 4)
            added_params[k_v] = round(offset_v, 4)
            body = f"""def {fn_name}(part, p):
    _ax = np.array({list(axis)}, dtype=float)
    _ax = _ax / (np.linalg.norm(_ax) + 1e-12)
    _ref = np.array([0.0, 0.0, 1.0]) if abs(_ax[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    _u = np.cross(_ax, _ref)
    _u = _u / (np.linalg.norm(_u) + 1e-12)
    _v = np.cross(_ax, _u)
    _c = np.array({list(center)}, dtype=float) + float(p.get("{k_u}", {offset_u})) * _u + float(p.get("{k_v}", {offset_v})) * _v
    return fc.cut_through_hole(
        part,
        diameter=float(p.get("{k_d}", {diam})),
        center=(float(_c[0]), float(_c[1]), float(_c[2])),
        axis={axis},
    )"""
        else:
            body = f"""def {fn_name}(part, p):
    return fc.cut_through_hole(
        part,
        diameter=float(p.get("{k_d}", {diam})),
        center={center},
        axis={axis},
    )"""

    elif op_type == "blind_hole":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        diam = float(op_params.get("diameter", op_params.get("hole_diameter", 8.0)))
        depth = float(op_params.get("depth", op_params.get("hole_depth", 10.0)))

        k_d = f"feat{n}_hole_d"
        k_depth = f"feat{n}_hole_depth"
        added_params[k_d] = round(diam, 4)
        added_params[k_depth] = round(depth, 4)

        body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _inward = (-_out_n[0], -_out_n[1], -_out_n[2])
    return fc.cut_blind_hole(
        part,
        diameter=float(p.get("{k_d}", {diam})),
        depth=float(p.get("{k_depth}", {depth})),
        surface_point=_pt,
        inward_normal=_inward,
    )"""

    elif op_type == "counterbore_hole":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        hole_d = float(op_params.get("hole_diameter", op_params.get("diameter", 6.0)))
        cbore_d = float(op_params.get("cbore_diameter", max(hole_d * 1.8, hole_d + 4.0)))
        cbore_depth = float(op_params.get("cbore_depth", 4.0))

        k_hd = f"feat{n}_hole_d"
        k_cd = f"feat{n}_cbore_d"
        k_cdepth = f"feat{n}_cbore_depth"
        added_params[k_hd] = round(hole_d, 4)
        added_params[k_cd] = round(cbore_d, 4)
        added_params[k_cdepth] = round(cbore_depth, 4)

        body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _inward = (-_out_n[0], -_out_n[1], -_out_n[2])
    return fc.cut_counterbore_global(
        part,
        hole_diameter=float(p.get("{k_hd}", {hole_d})),
        cbore_diameter=float(p.get("{k_cd}", {cbore_d})),
        cbore_depth=float(p.get("{k_cdepth}", {cbore_depth})),
        surface_point=_pt,
        inward_normal=_inward,
    )"""

    elif op_type == "extrude_boss":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        is_box = (
            ("dx" in op_params or "dy" in op_params or op_params.get("shape") == "box" or op_params.get("boss_type") == "box")
            and "diameter" not in op_params
        )
        height = float(op_params.get("height", 10.0))
        k_h = f"feat{n}_boss_h"

        if is_box:
            dx = float(op_params.get("dx", op_params.get("width", 12.0)))
            dy = float(op_params.get("dy", op_params.get("length", 12.0)))
            k_dx = f"feat{n}_boss_dx"
            k_dy = f"feat{n}_boss_dy"
            added_params[k_dx] = round(dx, 4)
            added_params[k_dy] = round(dy, 4)
            added_params[k_h] = round(height, 4)
            body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _c = cq.Vector(*_pt)
    _n = cq.Vector(*_out_n).normalized()
    _plane = cq.Plane(origin=_c - _n * 0.5, normal=_n)
    _boss = cq.Workplane(_plane).box(
        float(p.get("{k_dx}", {dx})),
        float(p.get("{k_dy}", {dy})),
        float(p.get("{k_h}", {height})) + 0.5,
        centered=(True, True, False),
    )
    return part.union(_boss)"""
        else:
            diam = float(op_params.get("diameter", 14.0))
            k_d = f"feat{n}_boss_d"
            added_params[k_d] = round(diam, 4)
            added_params[k_h] = round(height, 4)
            body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _c = cq.Vector(*_pt)
    _n = cq.Vector(*_out_n).normalized()
    _solid = cq.Solid.makeCylinder(
        float(p.get("{k_d}", {diam})) / 2.0,
        float(p.get("{k_h}", {height})) + 0.5,
        pnt=_c - _n * 0.5,
        dir=_n,
    )
    return part.union(cq.Workplane("XY").newObject([_solid]))"""

    elif op_type == "cut_pocket":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        depth = float(op_params.get("depth", 5.0))
        is_circular = (
            ("diameter" in op_params or op_params.get("pocket_type") in ("circle", "circular"))
            and "width" not in op_params
        )
        k_depth = f"feat{n}_pocket_depth"
        if is_circular:
            diam = float(op_params.get("diameter", 14.0))
            k_d = f"feat{n}_pocket_d"
            added_params[k_d] = round(diam, 4)
            added_params[k_depth] = round(depth, 4)
            body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _inward = (-_out_n[0], -_out_n[1], -_out_n[2])
    return fc.cut_blind_hole(
        part,
        diameter=float(p.get("{k_d}", {diam})),
        depth=float(p.get("{k_depth}", {depth})),
        surface_point=_pt,
        inward_normal=_inward,
    )"""
        else:
            width = float(op_params.get("width", op_params.get("dx", 16.0)))
            length = float(op_params.get("length", op_params.get("dy", 16.0)))
            k_w = f"feat{n}_pocket_w"
            k_l = f"feat{n}_pocket_l"
            added_params[k_w] = round(width, 4)
            added_params[k_l] = round(length, 4)
            added_params[k_depth] = round(depth, 4)
            body = f"""def {fn_name}(part, p):
    _pt, _out_n = fc.snap_to_surface_if_origin(part, point={center}, normal={normal}, face_name={repr(face_name)})
    _c = cq.Vector(*_pt)
    _inward = cq.Vector(-_out_n[0], -_out_n[1], -_out_n[2]).normalized()
    _plane = cq.Plane(origin=_c - _inward * 0.05, normal=_inward)
    _cutter = cq.Workplane(_plane).box(
        float(p.get("{k_w}", {width})),
        float(p.get("{k_l}", {length})),
        float(p.get("{k_depth}", {depth})) + 0.05,
        centered=(True, True, False),
    )
    return part.cut(_cutter)"""

    elif op_type == "polar_holes":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=True)
        bcd = float(op_params.get("bolt_circle_diameter", op_params.get("bcd", 30.0)))
        hole_d = float(op_params.get("hole_diameter", op_params.get("diameter", 5.0)))
        count = int(op_params.get("count", 4))

        k_bcd = f"feat{n}_bcd"
        k_hd = f"feat{n}_hole_d"
        k_cnt = f"feat{n}_count"
        added_params[k_bcd] = round(bcd, 4)
        added_params[k_hd] = round(hole_d, 4)
        added_params[k_cnt] = int(count)

        body = f"""def {fn_name}(part, p):
    return fc.polar_holes(
        part,
        bolt_circle_diameter=float(p.get("{k_bcd}", {bcd})),
        hole_diameter=float(p.get("{k_hd}", {hole_d})),
        count=max(1, int(round(p.get("{k_cnt}", {count})))),
        center={center},
        axis={normal},
    )"""

    elif op_type == "rect_holes":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        hole_d = float(op_params.get("hole_diameter", op_params.get("diameter", 5.0)))
        x_sp = float(op_params.get("x_spacing", 20.0))
        y_sp = float(op_params.get("y_spacing", 20.0))
        nx_cnt = int(op_params.get("nx", 2))
        ny_cnt = int(op_params.get("ny", 2))

        k_hd = f"feat{n}_hole_d"
        k_xs = f"feat{n}_x_spacing"
        k_ys = f"feat{n}_y_spacing"
        k_nx = f"feat{n}_nx"
        k_ny = f"feat{n}_ny"
        added_params[k_hd] = round(hole_d, 4)
        added_params[k_xs] = round(x_sp, 4)
        added_params[k_ys] = round(y_sp, 4)
        added_params[k_nx] = int(nx_cnt)
        added_params[k_ny] = int(ny_cnt)

        body = f"""def {fn_name}(part, p):
    return fc.rect_holes(
        part,
        hole_diameter=float(p.get("{k_hd}", {hole_d})),
        x_spacing=float(p.get("{k_xs}", {x_sp})),
        y_spacing=float(p.get("{k_ys}", {y_sp})),
        nx=max(1, int(round(p.get("{k_nx}", {nx_cnt})))),
        ny=max(1, int(round(p.get("{k_ny}", {ny_cnt})))),
        center={center},
        axis={normal},
    )"""

    elif op_type == "cut_slot":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        slot_w = float(op_params.get("slot_width", op_params.get("width", 6.0)))
        slot_l = float(op_params.get("slot_length", op_params.get("length", 20.0)))
        slot_d = float(op_params.get("slot_depth", op_params.get("depth", 10.0)))
        inward = (round(-normal[0], 4), round(-normal[1], 4), round(-normal[2], 4))
        has_surface = selected_face is not None

        k_sw = f"feat{n}_slot_w"
        k_sl = f"feat{n}_slot_l"
        k_sd = f"feat{n}_slot_d"
        added_params[k_sw] = round(slot_w, 4)
        added_params[k_sl] = round(slot_l, 4)
        added_params[k_sd] = round(slot_d, 4)

        body = f"""def {fn_name}(part, p):
    _w = float(p.get("{k_sw}", {slot_w}))
    _l = max(float(p.get("{k_sl}", {slot_l})), _w + 0.1)
    _d = float(p.get("{k_sd}", {slot_d}))
    _c = cq.Vector{center}
    _inward = cq.Vector{inward}.normalized()
    _start = (_c - _inward * 0.05) if {has_surface} else (_c - _inward * (_d * 0.5))
    _ext = (_d + 0.05) if {has_surface} else _d
    _plane = cq.Plane(origin=_start, normal=_inward)
    _slot = cq.Workplane(_plane).slot2D(_l, _w).extrude(_ext)
    return part.cut(_slot)"""

    elif op_type == "engrave_text":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        text_val = str(op_params.get("text", "FORGECAD")).strip()[:24] or "FORGECAD"
        font_size = float(op_params.get("font_size", op_params.get("size", 11.0)))
        depth = float(op_params.get("depth", 1.5))

        k_fs = f"feat{n}_text_size"
        k_dp = f"feat{n}_text_depth"
        added_params[k_fs] = round(font_size, 4)
        added_params[k_dp] = round(depth, 4)

        body = f"""def {fn_name}(part, p):
    return fc.engrave_text(
        part,
        text={repr(text_val)},
        font_size=float(p.get("{k_fs}", {font_size})),
        depth=float(p.get("{k_dp}", {depth})),
        center={center},
        normal={normal},
        face={repr(face_name)},
    )"""

    elif op_type == "emboss_text":
        center, normal = _resolve_face_frame(op_params, selected_face, prefer_cylinder_axis=False)
        text_val = str(op_params.get("text", "FORGECAD")).strip()[:24] or "FORGECAD"
        font_size = float(op_params.get("font_size", op_params.get("size", 11.0)))
        height = float(op_params.get("height", op_params.get("depth", 2.0)))

        k_fs = f"feat{n}_text_size"
        k_ht = f"feat{n}_text_height"
        added_params[k_fs] = round(font_size, 4)
        added_params[k_ht] = round(height, 4)

        body = f"""def {fn_name}(part, p):
    return fc.emboss_text(
        part,
        text={repr(text_val)},
        font_size=float(p.get("{k_fs}", {font_size})),
        height=float(p.get("{k_ht}", {height})),
        center={center},
        normal={normal},
        face={repr(face_name)},
    )"""

    elif op_type == "fillet":
        radius = float(op_params.get("radius", 2.0))
        selector = str(op_params.get("selector", "|Z")).strip()
        k_r = f"feat{n}_fillet_r"
        added_params[k_r] = round(radius, 4)

        if selector.lower() in ("all", "", "*"):
            edge_expr = "part.edges()"
        else:
            edge_expr = f"part.edges({repr(selector)})"

        body = f"""def {fn_name}(part, p):
    return {edge_expr}.fillet(float(p.get("{k_r}", {radius})))"""

    elif op_type == "chamfer":
        dist = float(op_params.get("distance", op_params.get("length", 1.5)))
        selector = str(op_params.get("selector", "|Z")).strip()
        k_d = f"feat{n}_chamfer_d"
        added_params[k_d] = round(dist, 4)

        if selector.lower() in ("all", "", "*"):
            edge_expr = "part.edges()"
        else:
            edge_expr = f"part.edges({repr(selector)})"

        body = f"""def {fn_name}(part, p):
    return {edge_expr}.chamfer(float(p.get("{k_d}", {dist})))"""

    elif op_type == "shell":
        thickness = float(op_params.get("wall_thickness", op_params.get("thickness", 2.0)))
        if "selector" in op_params and op_params["selector"]:
            selector = str(op_params["selector"]).strip()
        elif selected_face is not None and isinstance(selected_face.get("normal"), (list, tuple)):
            n_tup = (
                float(selected_face["normal"][0]),
                float(selected_face["normal"][1]),
                float(selected_face["normal"][2]),
            )
            selector = _infer_face_selector_from_normal(n_tup)
        else:
            selector = ">Z"

        k_t = f"feat{n}_shell_t"
        added_params[k_t] = round(thickness, 4)

        body = f"""def {fn_name}(part, p):
    return part.faces({repr(selector)}).shell(-abs(float(p.get("{k_t}", {thickness}))))"""

    else:
        raise ValueError(
            f"Unsupported direct CAD operation '{op_type}'. Supported operations: {list(SUPPORTED_DIRECT_OPS)}"
        )

    chain_hook = f"""

{body}


if "build" in globals() and callable(build):
    _prev_build_{n} = build

    def build(p=PARAMS):
        return {fn_name}(_prev_build_{n}(p), p)

    result = build(PARAMS)
else:
    _base_obj_{n} = (
        result
        if "result" in globals()
        else (
            part
            if "part" in globals()
            else (
                model
                if "model" in globals()
                else (
                    solid
                    if "solid" in globals()
                    else (shape if "shape" in globals() else r)
                )
            )
        )
    )
    if isinstance(_base_obj_{n}, cq.Shape):
        _base_obj_{n} = cq.Workplane("XY").newObject([_base_obj_{n}])

    def build(p=PARAMS):
        return {fn_name}(_base_obj_{n}, p)

    result = build(PARAMS)
"""
    return added_params, chain_hook


def apply_direct_cad_operation(
    code: str,
    op_type: str,
    op_params: Optional[Dict[str, Any]] = None,
    selected_face: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply an interactive direct CAD feature operation to `code` and verify execution.

    Args:
        code: Existing CadQuery Python script.
        op_type: One of `SUPPORTED_DIRECT_OPS` (`through_hole`, `blind_hole`, `counterbore_hole`,
            `extrude_boss`, `cut_pocket`, `polar_holes`, `rect_holes`, `cut_slot`,
            `fillet`, `chamfer`, `shell`).
        op_params: Dictionary of operation parameters (e.g. `{"diameter": 8.0}`).
        selected_face: Optional face metadata dict from `extract_interactive_3d_scene`
            (`{"face_id": "Face_2", "center": [x, y, z], "normal": [nx, ny, nz], ...}`).

    Returns:
        Dictionary with:
        - `success`: `bool`
        - `code`: Updated script if `success` is True, otherwise the intact original `code`
        - `op_type`: `str`
        - `added_params`: `Dict[str, float]` added to `PARAMS`
        - `params`: Complete `PARAMS` dict after execution
        - `warnings`: List of execution warnings
        - `error`: Error message if `success` is False, else `None`
        - `execution_result`: `ExecutionResult` from `execute_cad_script`
    """
    op_type_clean = str(op_type).strip().lower()
    params_dict = dict(op_params or {})

    if op_type_clean not in SUPPORTED_DIRECT_OPS:
        return {
            "success": False,
            "code": code,
            "op_type": op_type_clean,
            "added_params": {},
            "params": {},
            "warnings": [],
            "error": (
                f"Unsupported direct CAD operation '{op_type}'. "
                f"Supported operations: {', '.join(SUPPORTED_DIRECT_OPS)}"
            ),
            "execution_result": None,
        }

    feat_idx = _next_feature_index(code)
    try:
        added_params, chain_hook = _build_feature_snippet(
            n=feat_idx,
            op_type=op_type_clean,
            op_params=params_dict,
            selected_face=selected_face,
        )
    except Exception as exc:
        return {
            "success": False,
            "code": code,
            "op_type": op_type_clean,
            "added_params": {},
            "params": {},
            "warnings": [],
            "error": f"Failed to construct direct operation '{op_type_clean}': {exc}",
            "execution_result": None,
        }

    modified_code = _inject_params_into_code(code, added_params).rstrip() + "\n" + chain_hook.lstrip("\n")

    exec_res: ExecutionResult = execute_cad_script(modified_code, tessellate=True)
    if not exec_res.success:
        return {
            "success": False,
            "code": code,
            "op_type": op_type_clean,
            "added_params": {},
            "params": exec_res.params,
            "warnings": exec_res.warnings,
            "error": f"Direct operation '{op_type_clean}' failed to compile B-Rep: {exec_res.error}",
            "execution_result": exec_res,
        }

    return {
        "success": True,
        "code": modified_code,
        "op_type": op_type_clean,
        "added_params": added_params,
        "params": exec_res.params,
        "warnings": exec_res.warnings,
        "error": None,
        "execution_result": exec_res,
    }
