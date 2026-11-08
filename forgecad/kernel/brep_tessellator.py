"""B-Rep 3D WebGL Tessellator for Interactive Three.js CAD Viewport.

Extracts a complete, JSON-serializable 3D CAD scene payload from any `cq.Workplane`
or `cq.Shape` with:
- Per-face triangle groups (`face_groups` + `face_ids_per_triangle`) for WebGL raycast face picking
- Crisp B-Rep feature edges (`edge_segments` + `edges_meta`) sampled directly from OpenCascade curves
- Topological and geometric metadata (`bbox`, `holes`, `summary`)
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import (
    GeomAbs_BSplineCurve,
    GeomAbs_Circle,
    GeomAbs_Ellipse,
    GeomAbs_Line,
)
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from forgecad.kernel.inspector import _curve_type_name, inspect_shape


def _extract_cq_shape(shape_or_wp: Union[cq.Workplane, cq.Shape]) -> cq.Shape:
    """Extract the underlying `cq.Shape` from a `cq.Workplane` or `cq.Shape`."""
    if isinstance(shape_or_wp, cq.Workplane):
        solids = shape_or_wp.solids().vals()
        if len(solids) == 1:
            return solids[0]
        if len(solids) > 1:
            return cq.Compound.makeCompound(solids)
        val = shape_or_wp.val()
        if isinstance(val, cq.Shape):
            return val
        raise TypeError(f"Workplane does not contain a valid cq.Shape (got {type(val)}).")
    if isinstance(shape_or_wp, cq.Shape):
        return shape_or_wp
    raise TypeError(f"Expected cq.Workplane or cq.Shape, got {type(shape_or_wp)}.")


def extract_interactive_3d_scene(
    shape_or_wp: Union[cq.Workplane, cq.Shape],
    tolerance: float = 0.06,
    angular_tolerance: float = 0.15,
) -> Dict[str, Any]:
    """Extract a complete, JSON-serializable 3D CAD scene payload for a Three.js WebGL viewport.

    Args:
        shape_or_wp: A CadQuery `Workplane` or `Shape`.
        tolerance: Linear deflection tolerance for `BRepMesh_IncrementalMesh`.
        angular_tolerance: Angular deflection tolerance (in radians) for `BRepMesh_IncrementalMesh`.

    Returns:
        Dictionary containing:
        - `positions`: Flat `[x, y, z, ...]` vertex buffer
        - `normals`: Flat `[nx, ny, nz, ...]` normal buffer
        - `indices`: Flat `[i0, i1, i2, ...]` triangle index buffer
        - `face_ids_per_triangle`: List of face indices (`0..num_faces-1`) per triangle
        - `face_groups`: Per-face metadata & buffer ranges for interactive picking
        - `edge_segments`: Flat `[x1, y1, z1, x2, y2, z2, ...]` buffer for `THREE.LineSegments`
        - `edges_meta`: Per-edge metadata & polylines
        - `bbox`: Bounding box (`min`, `max`, `size`, `center`, `max_extent`)
        - `holes`: Detected cylindrical holes from `BRepReport`
        - `summary`: Entity counts, volume, surface area, and validity flags
    """
    shape = _extract_cq_shape(shape_or_wp)

    # 1. Run OpenCascade incremental mesh generator so all faces have triangulation
    BRepMesh_IncrementalMesh(
        shape.wrapped,
        float(tolerance),
        False,
        float(angular_tolerance),
        True,
    )

    # 2. Run B-Rep topology & geometry inspector for exact face/hole/summary metadata
    report = inspect_shape(shape)

    positions: List[float] = []
    normals: List[float] = []
    indices: List[int] = []
    face_ids_per_triangle: List[int] = []
    face_groups: List[Dict[str, Any]] = []

    faces_list = shape.Faces()
    for idx, face in enumerate(faces_list):
        f_info = report.faces[idx] if idx < len(report.faces) else None

        geom_type = f_info.geom_type if f_info is not None else "OTHER"
        area = float(f_info.area) if f_info is not None else float(face.Area())
        cx, cy, cz = f_info.center if f_info is not None else (0.0, 0.0, 0.0)
        nx, ny, nz = f_info.normal if f_info is not None else (0.0, 0.0, 1.0)
        cyl_r = f_info.cylinder_radius if f_info is not None else None
        cyl_axis = f_info.cylinder_axis if f_info is not None else None
        is_hole = f_info.is_internal_hole if f_info is not None else None

        v_start = len(positions) // 3
        tri_start = len(indices) // 3

        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face.wrapped, loc)

        if tri is None:
            face_groups.append(
                {
                    "face_id": f"Face_{idx}",
                    "face_index": idx,
                    "tri_start": tri_start,
                    "tri_count": 0,
                    "vertex_start": v_start,
                    "vertex_count": 0,
                    "geom_type": geom_type,
                    "area": round(area, 3),
                    "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
                    "normal": [round(nx, 4), round(ny, 4), round(nz, 4)],
                    "cylinder_diameter": round(cyl_r * 2.0, 3) if cyl_r is not None else None,
                    "cylinder_axis": (
                        [round(cyl_axis[0], 4), round(cyl_axis[1], 4), round(cyl_axis[2], 4)]
                        if cyl_axis is not None
                        else None
                    ),
                    "is_internal_hole": is_hole,
                }
            )
            continue

        trsf = loc.Transformation()
        is_reversed = face.wrapped.Orientation() == TopAbs_REVERSED

        nb_nodes = int(tri.NbNodes())
        nb_tris = int(tri.NbTriangles())

        local_verts = np.zeros((nb_nodes, 3), dtype=np.float64)
        local_norms = np.zeros((nb_nodes, 3), dtype=np.float64)

        for node_i in range(1, nb_nodes + 1):
            pt = tri.Node(node_i).Transformed(trsf)
            local_verts[node_i - 1, 0] = pt.X()
            local_verts[node_i - 1, 1] = pt.Y()
            local_verts[node_i - 1, 2] = pt.Z()

        valid_tri_count = 0
        for tri_i in range(1, nb_tris + 1):
            t_obj = tri.Triangle(tri_i)
            try:
                n1, n2, n3 = t_obj.Get()
            except Exception:
                n1, n2, n3 = t_obj.Value(1), t_obj.Value(2), t_obj.Value(3)

            if is_reversed:
                n2, n3 = n3, n2

            i1, i2, i3 = int(n1) - 1, int(n2) - 1, int(n3) - 1
            if not (0 <= i1 < nb_nodes and 0 <= i2 < nb_nodes and 0 <= i3 < nb_nodes):
                continue

            # Compute triangle area-weighted normal
            v1 = local_verts[i1]
            v2 = local_verts[i2]
            v3 = local_verts[i3]
            fn = np.cross(v2 - v1, v3 - v1)
            local_norms[i1] += fn
            local_norms[i2] += fn
            local_norms[i3] += fn

            indices.extend([v_start + i1, v_start + i2, v_start + i3])
            face_ids_per_triangle.append(idx)
            valid_tri_count += 1

        # Normalize per-vertex normals within this B-Rep face
        fallback_n = np.array([nx, ny, nz], dtype=np.float64)
        fb_norm = np.linalg.norm(fallback_n)
        if fb_norm > 1e-9:
            fallback_n = fallback_n / fb_norm
        else:
            fallback_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        norms_len = np.linalg.norm(local_norms, axis=1, keepdims=True)
        zero_mask = (norms_len[:, 0] <= 1e-12)
        norms_len[zero_mask] = 1.0
        local_norms = local_norms / norms_len
        local_norms[zero_mask] = fallback_n

        for v_row in local_verts:
            positions.extend([round(float(v_row[0]), 5), round(float(v_row[1]), 5), round(float(v_row[2]), 5)])
        for n_row in local_norms:
            normals.extend([round(float(n_row[0]), 5), round(float(n_row[1]), 5), round(float(n_row[2]), 5)])

        face_groups.append(
            {
                "face_id": f"Face_{idx}",
                "face_index": idx,
                "tri_start": tri_start,
                "tri_count": valid_tri_count,
                "vertex_start": v_start,
                "vertex_count": nb_nodes,
                "geom_type": geom_type,
                "area": round(area, 3),
                "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
                "normal": [round(nx, 4), round(ny, 4), round(nz, 4)],
                "cylinder_diameter": round(cyl_r * 2.0, 3) if cyl_r is not None else None,
                "cylinder_axis": (
                    [round(cyl_axis[0], 4), round(cyl_axis[1], 4), round(cyl_axis[2], 4)]
                    if cyl_axis is not None
                    else None
                ),
                "is_internal_hole": is_hole,
            }
        )

    # 4. Sample crisp 3D B-Rep feature edges
    edge_segments: List[float] = []
    edges_meta: List[Dict[str, Any]] = []

    edges_list = shape.Edges()
    for e_idx, edge in enumerate(edges_list):
        e_info = report.edges[e_idx] if e_idx < len(report.edges) else None
        adaptor = BRepAdaptor_Curve(edge.wrapped)
        ctype_enum = adaptor.GetType()
        geom_type = _curve_type_name(ctype_enum)

        length = float(e_info.length) if e_info is not None else float(edge.Length())
        radius = (
            round(float(e_info.radius), 3)
            if (e_info is not None and e_info.radius is not None)
            else None
        )
        if radius is None and ctype_enum == GeomAbs_Circle:
            try:
                radius = round(float(adaptor.Circle().Radius()), 3)
            except Exception:
                radius = None

        if e_info is not None:
            mid = [round(e_info.midpoint[0], 3), round(e_info.midpoint[1], 3), round(e_info.midpoint[2], 3)]
        else:
            try:
                ec = edge.Center()
                mid = [round(float(ec.x), 3), round(float(ec.y), 3), round(float(ec.z), 3)]
            except Exception:
                mid = [0.0, 0.0, 0.0]

        u0 = float(adaptor.FirstParameter())
        u1 = float(adaptor.LastParameter())

        if ctype_enum == GeomAbs_Line:
            num_samples = 2
        elif ctype_enum in (GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_BSplineCurve):
            num_samples = 36
        else:
            num_samples = 24

        polyline: List[List[float]] = []
        if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-12:
            for s_i in range(num_samples):
                t = u0 + (u1 - u0) * (s_i / float(num_samples - 1))
                pt = adaptor.Value(t)
                polyline.append([round(float(pt.X()), 4), round(float(pt.Y()), 4), round(float(pt.Z()), 4)])

        for s_i in range(len(polyline) - 1):
            p_a = polyline[s_i]
            p_b = polyline[s_i + 1]
            edge_segments.extend([p_a[0], p_a[1], p_a[2], p_b[0], p_b[1], p_b[2]])

        edges_meta.append(
            {
                "edge_id": f"Edge_{e_idx}",
                "edge_index": e_idx,
                "geom_type": geom_type,
                "length": round(length, 3),
                "radius": radius,
                "midpoint": mid,
                "polyline": polyline,
            }
        )

    # 5. Bounding box, holes, and summary
    bmin = [round(v, 3) for v in report.bbox_min]
    bmax = [round(v, 3) for v in report.bbox_max]
    bsize = [round(v, 3) for v in report.bbox_size]
    bcenter = [
        round((report.bbox_min[0] + report.bbox_max[0]) * 0.5, 3),
        round((report.bbox_min[1] + report.bbox_max[1]) * 0.5, 3),
        round((report.bbox_min[2] + report.bbox_max[2]) * 0.5, 3),
    ]
    max_extent = round(float(max(report.bbox_size)) if report.bbox_size else 1.0, 3)

    holes_payload = [
        {
            "hole_id": h.hole_id,
            "diameter": round(float(h.diameter), 3),
            "radius": round(float(h.radius), 3),
            "axis": [round(float(a), 4) for a in h.axis],
            "center": [round(float(c), 3) for c in h.center],
            "area": round(float(h.area), 3),
            "face_ids": list(h.face_ids),
        }
        for h in report.cylindrical_holes
    ]

    summary_payload = {
        "num_faces": int(report.num_faces),
        "num_edges": int(report.num_edges),
        "num_vertices": int(report.num_vertices),
        "num_cylindrical_holes": len(holes_payload),
        "volume": round(float(report.volume), 3),
        "surface_area": round(float(report.surface_area), 3),
        "is_valid_brep": bool(report.is_valid_brep),
        "is_watertight": bool(report.is_watertight),
    }

    return {
        "positions": positions,
        "normals": normals,
        "indices": indices,
        "face_ids_per_triangle": face_ids_per_triangle,
        "face_groups": face_groups,
        "edge_segments": edge_segments,
        "edges_meta": edges_meta,
        "bbox": {
            "min": bmin,
            "max": bmax,
            "size": bsize,
            "center": bcenter,
            "max_extent": max_extent,
        },
        "holes": holes_payload,
        "summary": summary_payload,
    }
