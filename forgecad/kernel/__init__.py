"""Hardened CadQuery & OpenCascade (OCP) B-Rep Kernel and Inspection Tools."""

from forgecad.kernel.safe_cq import (
    SafeCADHelper,
    ExecutionResult,
    execute_cad_script,
    install_safe_workplane_patches,
    safe_fillet,
    safe_chamfer,
)
from forgecad.kernel.inspector import (
    BRepReport,
    FaceInfo,
    EdgeInfo,
    HoleInfo,
    inspect_shape,
)
from forgecad.kernel.pose_normalizer import (
    CanonicalPoseConfig,
    canonicalize_shape,
    canonicalize_mesh,
    generate_octahedral_rotations,
    align_meshes_24_icp,
)

__all__ = [
    "SafeCADHelper",
    "ExecutionResult",
    "execute_cad_script",
    "install_safe_workplane_patches",
    "safe_fillet",
    "safe_chamfer",
    "BRepReport",
    "FaceInfo",
    "EdgeInfo",
    "HoleInfo",
    "inspect_shape",
    "CanonicalPoseConfig",
    "canonicalize_shape",
    "canonicalize_mesh",
    "generate_octahedral_rotations",
    "align_meshes_24_icp",
]
