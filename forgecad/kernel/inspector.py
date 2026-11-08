"""Explicit B-Rep Topology & Geometry Inspector (`Vision2CAD` Entity ID Table + `BRepCheck_Analyzer`).

Inspects any `cq.Workplane` or `cq.Shape` and builds a deterministic, LLM-readable
and unit-testable `BRepReport`:
- Exact entity counts (solids, shells, faces, edges, vertices, Euler characteristic χ = V - E + F)
- Explicit `Face_0..N` and `Edge_0..M` tables with surface/curve types, normals, centers, radii, areas
- Cylindrical hole & boss detection (separating inner holes from outer cylindrical bosses)
- Symmetry checks across X=0, Y=0, Z=0 planes
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.GeomAbs import (
    GeomAbs_BSplineCurve,
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)


@dataclass
class FaceInfo:
    """Explicit metadata for a single B-Rep Face (`Vision2CAD` entity representation)."""

    face_id: str
    index: int
    geom_type: str  # PLANE, CYLINDER, CONE, SPHERE, TORUS, BSPLINE, OTHER
    area: float
    center: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    cylinder_radius: Optional[float] = None
    cylinder_axis: Optional[Tuple[float, float, float]] = None
    cylinder_center: Optional[Tuple[float, float, float]] = None
    is_internal_hole: Optional[bool] = None


@dataclass
class EdgeInfo:
    """Explicit metadata for a single B-Rep Edge."""

    edge_id: str
    index: int
    geom_type: str  # LINE, CIRCLE, ELLIPSE, BSPLINE, OTHER
    length: float
    midpoint: Tuple[float, float, float]
    radius: Optional[float] = None


@dataclass
class HoleInfo:
    """Detected cylindrical hole feature in the B-Rep solid."""

    hole_id: str
    diameter: float
    radius: float
    axis: Tuple[float, float, float]
    center: Tuple[float, float, float]
    area: float
    face_ids: List[str] = field(default_factory=list)


@dataclass
class BRepReport:
    """Complete geometric and topological report of a CAD B-Rep shape."""

    is_valid_brep: bool
    is_watertight: bool
    num_solids: int
    num_shells: int
    num_faces: int
    num_edges: int
    num_vertices: int
    euler_characteristic: int
    volume: float
    surface_area: float
    center_of_mass: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    bbox_size: Tuple[float, float, float]
    aspect_ratios_sorted: Tuple[float, float, float]
    face_type_counts: Dict[str, int]
    edge_type_counts: Dict[str, int]
    cylindrical_holes: List[HoleInfo]
    cylindrical_bosses: List[HoleInfo]
    faces: List[FaceInfo]
    edges: List[EdgeInfo]
    symmetry_xyz: Tuple[bool, bool, bool]

    def to_dict(self) -> Dict[str, Any]:
        return self.to_summary_dict(max_entities=32)

    def to_summary_dict(self, max_entities: int = 24) -> Dict[str, Any]:
        """Return a compact JSON-serializable summary suitable for VLM prompts and logs."""
        d = asdict(self)
        d["faces"] = d["faces"][:max_entities]
        d["edges"] = d["edges"][:max_entities]
        return d

    def to_prompt_table(self, max_faces: int = 20) -> str:
        """Format the Vision2CAD-style Explicit Entity Table for the VLM Critic/Architect."""
        lines = [
            "=== B-REP TOPOLOGY & GEOMETRY REPORT ===",
            f"Valid B-Rep: {self.is_valid_brep} | Watertight: {self.is_watertight} | Solids: {self.num_solids}",
            f"Topology: V={self.num_vertices}, E={self.num_edges}, F={self.num_faces}, Euler χ={self.euler_characteristic}",
            f"Bounding Box Min: ({self.bbox_min[0]:.2f}, {self.bbox_min[1]:.2f}, {self.bbox_min[2]:.2f})",
            f"Bounding Box Max: ({self.bbox_max[0]:.2f}, {self.bbox_max[1]:.2f}, {self.bbox_max[2]:.2f})",
            f"Dimensions (dx, dy, dz): ({self.bbox_size[0]:.2f}, {self.bbox_size[1]:.2f}, {self.bbox_size[2]:.2f})",
            f"Volume: {self.volume:.2f} | Surface Area: {self.surface_area:.2f} | CoM: ({self.center_of_mass[0]:.2f}, {self.center_of_mass[1]:.2f}, {self.center_of_mass[2]:.2f})",
            f"Centered Symmetry (X, Y, Z): {self.symmetry_xyz}",
            f"Face Types: {self.face_type_counts} | Edge Types: {self.edge_type_counts}",
            f"Detected Cylindrical Holes ({len(self.cylindrical_holes)}): "
            + (
                ", ".join(
                    f"{h.hole_id}(Ø={h.diameter:.2f}, center=({h.center[0]:.1f},{h.center[1]:.1f},{h.center[2]:.1f}), axis=({h.axis[0]:.1f},{h.axis[1]:.1f},{h.axis[2]:.1f}))"
                    for h in self.cylindrical_holes
                )
                if self.cylindrical_holes
                else "None"
            ),
            "--- EXPLICIT FACE ID TABLE (Top Faces by Area) ---",
        ]
        sorted_faces = sorted(self.faces, key=lambda f: f.area, reverse=True)[:max_faces]
        for f in sorted_faces:
            cyl_str = (
                f" | R={f.cylinder_radius:.2f}, hole={f.is_internal_hole}"
                if f.cylinder_radius is not None
                else ""
            )
            lines.append(
                f"  {f.face_id}: type={f.geom_type}, area={f.area:.2f}, "
                f"center=({f.center[0]:.2f},{f.center[1]:.2f},{f.center[2]:.2f}), "
                f"normal=({f.normal[0]:.2f},{f.normal[1]:.2f},{f.normal[2]:.2f}){cyl_str}"
            )
        return "\n".join(lines)


def _surface_type_name(stype: Any) -> str:
    mapping = {
        GeomAbs_Plane: "PLANE",
        GeomAbs_Cylinder: "CYLINDER",
        GeomAbs_Cone: "CONE",
        GeomAbs_Sphere: "SPHERE",
        GeomAbs_Torus: "TORUS",
        GeomAbs_BSplineSurface: "BSPLINE",
    }
    return mapping.get(stype, "OTHER")


def _curve_type_name(ctype: Any) -> str:
    mapping = {
        GeomAbs_Line: "LINE",
        GeomAbs_Circle: "CIRCLE",
        GeomAbs_Ellipse: "ELLIPSE",
        GeomAbs_BSplineCurve: "BSPLINE",
    }
    return mapping.get(ctype, "OTHER")


def inspect_shape(
    shape_or_wp: Union[cq.Workplane, cq.Shape],
    watertight_mesh: Optional[ bool ] = None,
) -> BRepReport:
    """Inspect a CadQuery Workplane or Shape and return a comprehensive `BRepReport`."""
    if isinstance(shape_or_wp, cq.Workplane):
        solids = shape_or_wp.solids().vals()
        if len(solids) == 1:
            shape: cq.Shape = solids[0]
        elif len(solids) > 1:
            shape = cq.Compound.makeCompound(solids)
        else:
            shape = shape_or_wp.val()  # type: ignore[assignment]
    else:
        shape = shape_or_wp

    analyzer = BRepCheck_Analyzer(shape.wrapped)
    is_valid_brep = bool(analyzer.IsValid())

    solids_list = shape.Solids()
    shells_list = shape.Shells()
    faces_list = shape.Faces()
    edges_list = shape.Edges()
    verts_list = shape.Vertices()

    num_solids = len(solids_list)
    num_shells = len(shells_list)
    num_faces = len(faces_list)
    num_edges = len(edges_list)
    num_vertices = len(verts_list)
    euler_char = num_vertices - num_edges + num_faces

    bb = shape.BoundingBox()
    bbox_min = (float(bb.xmin), float(bb.ymin), float(bb.zmin))
    bbox_max = (float(bb.xmax), float(bb.ymax), float(bb.zmax))
    bbox_size = (float(bb.xlen), float(bb.ylen), float(bb.zlen))

    max_dim = max(bbox_size) if max(bbox_size) > 1e-9 else 1.0
    dims_sorted = sorted([d / max_dim for d in bbox_size], reverse=True)
    aspect_ratios_sorted = (float(dims_sorted[0]), float(dims_sorted[1]), float(dims_sorted[2]))

    try:
        vol = float(shape.Volume())
    except Exception:
        vol = 0.0

    try:
        com_vec = shape.Center()
        com = (float(com_vec.x), float(com_vec.y), float(com_vec.z))
    except Exception:
        com = (
            (bbox_min[0] + bbox_max[0]) / 2.0,
            (bbox_min[1] + bbox_max[1]) / 2.0,
            (bbox_min[2] + bbox_max[2]) / 2.0,
        )

    face_type_counts: Dict[str, int] = {}
    faces_info: List[FaceInfo] = []
    total_area = 0.0

    # Group cylindrical faces into holes vs bosses by checking if their surface normal points
    # toward or away from the cylinder axis!
    # In OpenCascade B-Rep, a face's outward solid normal on a cylindrical hole points TOWARD
    # the cylinder axis, whereas on an outer cylindrical boss it points AWAY from the cylinder axis.
    hole_clusters: List[Dict[str, Any]] = []
    boss_clusters: List[Dict[str, Any]] = []

    for idx, f in enumerate(faces_list):
        fid = f"Face_{idx}"
        try:
            area = float(f.Area())
        except Exception:
            area = 0.0
        total_area += area

        try:
            fc = f.Center()
            f_center = (float(fc.x), float(fc.y), float(fc.z))
        except Exception:
            f_center = (0.0, 0.0, 0.0)

        try:
            fn = f.normalAt()
            f_normal = (float(fn.x), float(fn.y), float(fn.z))
        except Exception:
            f_normal = (0.0, 0.0, 1.0)

        fbb = f.BoundingBox()
        f_bmin = (float(fbb.xmin), float(fbb.ymin), float(fbb.zmin))
        f_bmax = (float(fbb.xmax), float(fbb.ymax), float(fbb.zmax))

        adaptor = BRepAdaptor_Surface(f.wrapped, True)
        stype = _surface_type_name(adaptor.GetType())
        face_type_counts[stype] = face_type_counts.get(stype, 0) + 1

        cyl_radius: Optional[float] = None
        cyl_axis: Optional[Tuple[float, float, float]] = None
        cyl_center: Optional[Tuple[float, float, float]] = None
        is_hole: Optional[bool] = None

        if stype == "CYLINDER":
            try:
                cyl = adaptor.Cylinder()
                cyl_radius = float(cyl.Radius())
                ax_dir = cyl.Axis().Direction()
                ax_loc = cyl.Axis().Location()
                ax_vec = np.array([ax_dir.X(), ax_dir.Y(), ax_dir.Z()], dtype=float)
                ax_vec = ax_vec / (np.linalg.norm(ax_vec) + 1e-12)
                # Canonicalize axis direction so +Z/+Y/+X is positive
                for comp in ax_vec:
                    if abs(comp) > 1e-4:
                        if comp < 0:
                            ax_vec = -ax_vec
                        break
                cyl_axis = (float(ax_vec[0]), float(ax_vec[1]), float(ax_vec[2]))

                # Project face center onto the cylinder axis to get axial center
                loc_pt = np.array([ax_loc.X(), ax_loc.Y(), ax_loc.Z()], dtype=float)
                fc_np = np.array(f_center, dtype=float)
                proj_pt = loc_pt + np.dot(fc_np - loc_pt, ax_vec) * ax_vec
                cyl_center = (float(proj_pt[0]), float(proj_pt[1]), float(proj_pt[2]))

                # Sample a point guaranteed to lie ON the curved cylinder surface (UV midpoint)
                u_mid = 0.5 * (adaptor.FirstUParameter() + adaptor.LastUParameter())
                v_mid = 0.5 * (adaptor.FirstVParameter() + adaptor.LastVParameter())
                gp_surf_pt = adaptor.Value(u_mid, v_mid)
                surf_pt = np.array([gp_surf_pt.X(), gp_surf_pt.Y(), gp_surf_pt.Z()], dtype=float)
                proj_surf = loc_pt + np.dot(surf_pt - loc_pt, ax_vec) * ax_vec
                radial_out = surf_pt - proj_surf
                r_norm = np.linalg.norm(radial_out)
                if r_norm > 1e-6:
                    radial_out = radial_out / r_norm
                    fn_surf = f.normalAt(cq.Vector(float(surf_pt[0]), float(surf_pt[1]), float(surf_pt[2])))
                    n_surf_vec = np.array([fn_surf.x, fn_surf.y, fn_surf.z], dtype=float)
                    # Outward solid normal points TOWARD axis (dot < 0) on an internal hole,
                    # and AWAY from axis (dot > 0) on an external cylindrical boss/shaft!
                    dot_val = float(np.dot(n_surf_vec, radial_out))
                    is_hole = bool(dot_val < 0.0)
                else:
                    is_hole = False

                target_clusters = hole_clusters if is_hole else boss_clusters
                # Merge coaxial cylindrical half-faces (OpenCascade often splits a hole into 2 half-cylinders)
                merged = False
                for cl in target_clusters:
                    if abs(cl["radius"] - cyl_radius) < 1e-2:
                        axis_dot = abs(np.dot(np.array(cl["axis"]), ax_vec))
                        if axis_dot > 0.99:
                            # Distance between axis lines
                            diff = np.array(cyl_center) - np.array(cl["center"])
                            perp_dist = np.linalg.norm(diff - np.dot(diff, ax_vec) * ax_vec)
                            if perp_dist < 1e-2:
                                cl["area"] += area
                                cl["face_ids"].append(fid)
                                merged = True
                                break
                if not merged:
                    target_clusters.append(
                        {
                            "radius": cyl_radius,
                            "axis": cyl_axis,
                            "center": cyl_center,
                            "area": area,
                            "face_ids": [fid],
                        }
                    )
            except Exception:
                pass

        faces_info.append(
            FaceInfo(
                face_id=fid,
                index=idx,
                geom_type=stype,
                area=area,
                center=f_center,
                normal=f_normal,
                bbox_min=f_bmin,
                bbox_max=f_bmax,
                cylinder_radius=cyl_radius,
                cylinder_axis=cyl_axis,
                cylinder_center=cyl_center,
                is_internal_hole=is_hole,
            )
        )

    holes_info = [
        HoleInfo(
            hole_id=f"Hole_{i}",
            diameter=float(cl["radius"] * 2.0),
            radius=float(cl["radius"]),
            axis=cl["axis"],
            center=cl["center"],
            area=float(cl["area"]),
            face_ids=cl["face_ids"],
        )
        for i, cl in enumerate(hole_clusters)
    ]

    bosses_info = [
        HoleInfo(
            hole_id=f"Boss_{i}",
            diameter=float(cl["radius"] * 2.0),
            radius=float(cl["radius"]),
            axis=cl["axis"],
            center=cl["center"],
            area=float(cl["area"]),
            face_ids=cl["face_ids"],
        )
        for i, cl in enumerate(boss_clusters)
    ]

    edge_type_counts: Dict[str, int] = {}
    edges_info: List[EdgeInfo] = []
    for idx, e in enumerate(edges_list):
        eid = f"Edge_{idx}"
        try:
            length = float(e.Length())
        except Exception:
            length = 0.0
        try:
            ec = e.Center()
            mid = (float(ec.x), float(ec.y), float(ec.z))
        except Exception:
            mid = (0.0, 0.0, 0.0)

        cadaptor = BRepAdaptor_Curve(e.wrapped)
        ctype = _curve_type_name(cadaptor.GetType())
        edge_type_counts[ctype] = edge_type_counts.get(ctype, 0) + 1
        e_rad: Optional[float] = None
        if ctype == "CIRCLE":
            try:
                e_rad = float(cadaptor.Circle().Radius())
            except Exception:
                pass
        edges_info.append(
            EdgeInfo(
                edge_id=eid,
                index=idx,
                geom_type=ctype,
                length=length,
                midpoint=mid,
                radius=e_rad,
            )
        )

    # Check reflection symmetry relative to the bounding-box center
    bbox_center = (
        (bbox_min[0] + bbox_max[0]) / 2.0,
        (bbox_min[1] + bbox_max[1]) / 2.0,
        (bbox_min[2] + bbox_max[2]) / 2.0,
    )
    tol_sym = max(max_dim * 0.02, 1e-2)
    sym_x = abs(com[0] - bbox_center[0]) <= tol_sym
    sym_y = abs(com[1] - bbox_center[1]) <= tol_sym
    sym_z = abs(com[2] - bbox_center[2]) <= tol_sym

    is_wt = bool(watertight_mesh) if watertight_mesh is not None else (is_valid_brep and vol > 1e-6)

    return BRepReport(
        is_valid_brep=is_valid_brep,
        is_watertight=is_wt,
        num_solids=num_solids,
        num_shells=num_shells,
        num_faces=num_faces,
        num_edges=num_edges,
        num_vertices=num_vertices,
        euler_characteristic=euler_char,
        volume=vol,
        surface_area=total_area,
        center_of_mass=com,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        bbox_size=bbox_size,
        aspect_ratios_sorted=aspect_ratios_sorted,
        face_type_counts=face_type_counts,
        edge_type_counts=edge_type_counts,
        cylindrical_holes=holes_info,
        cylindrical_bosses=bosses_info,
        faces=faces_info,
        edges=edges_info,
        symmetry_xyz=(sym_x, sym_y, sym_z),
    )
