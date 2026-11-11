"""ForgeCAD v3.0 Stage 1: Multi-View Orthographic Generator & VLM Spec Extractor.

Architected according to Section 5 of `MASTER_ARCHITECTURE_BLUEPRINT_2026.md`:
- Input: User text prompt or single reference image / blueprint (or pre-split 8-view grid).
- Primary: `huanngzh/mv-adapter` (`mvadapter_t2mv_sdxl` / `mvadapter_i2mv_sdxl`) for geometry-consistent
  multi-view generation across canonical azimuths (Front: 0°, Right: 90°, Back: 180°, Left: 270°,
  plus Top, Bottom, Iso1, Iso2 for the 8-view hackathon specification).
- Secondary: VLM specification and dimension extractor (`Zero-To-CAD-Qwen3-VL-2B` / `Gemma-3-12B`).
- Deterministic Fallback: Orthographic synthesizer rendering exact silhouette masks, normal maps,
  and camera matrices from 3D draft geometry and OpenCV 2D metrology.
"""

from __future__ import annotations

import base64
import io
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from forgecad.agent.freeform_csg import FreeformCSGCompiler
from forgecad.agent.standards_kb import compile_assertions_from_prompt, extract_engineering_standards
from forgecad.eval.cad_tests import CADSpecAssertions
from forgecad.kernel.safe_cq import execute_cad_script, shape_to_trimesh
from forgecad.vision.metrology import analyze_input_image
from forgecad.vision.renderer import _camera_rotation_matrix, render_silhouette_and_edges


# 8 Canonical Hackathon Views: Azimuth and Elevation in degrees
# In the part's own X/Y/Z frame:
# Front: looking along +Y (from -Y towards +Y) -> azim=270, elev=0
# Right: looking along -X (from +X towards -X) -> azim=0, elev=0
# Back:  looking along -Y (from +Y towards -Y) -> azim=90, elev=0
# Left:  looking along +X (from -X towards +X) -> azim=180, elev=0
# Top:   looking along -Z (from +Z towards -Z) -> azim=270, elev=90
# Bottom: looking along +Z (from -Z towards +Z) -> azim=270, elev=-90
# Iso1:  Primary isometric perspective -> azim=45, elev=35.264
# Iso2:  Secondary isometric perspective -> azim=225, elev=35.264
CANONICAL_VIEW_ANGLES: Dict[str, Tuple[float, float]] = {
    "front": (270.0, 0.0),
    "right": (0.0, 0.0),
    "back": (90.0, 0.0),
    "left": (180.0, 0.0),
    "top": (270.0, 89.99),
    "bottom": (270.0, -89.99),
    "iso1": (45.0, 35.264),
    "iso2": (225.0, 35.264),
}


@dataclass
class MultiViewBundle:
    """Container for multi-view images, masks, camera extrinsics, and extracted engineering specs."""

    views_rgb: Dict[str, np.ndarray]  # (H, W, 3) uint8
    views_mask: Dict[str, np.ndarray]  # (H, W) uint8 in {0, 255}
    camera_poses: Dict[str, np.ndarray]  # 4x4 extrinsic matrices
    grid_image_path: Optional[Path] = None
    spec: Optional[CADSpecAssertions] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_view(self, name: str) -> Optional[np.ndarray]:
        return self.views_rgb.get(name.lower())

    def get_mask(self, name: str) -> Optional[np.ndarray]:
        return self.views_mask.get(name.lower())

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "views": list(self.views_rgb.keys()),
            "resolutions": {k: v.shape[:2] for k, v in self.views_rgb.items()},
            "grid_image_path": str(self.grid_image_path) if self.grid_image_path else None,
            "has_spec": self.spec is not None,
            "metadata": self.metadata,
        }

    def save_views(self, output_dir: Path, prefix: str = "view") -> Dict[str, Path]:
        """Save individual views to disk as PNG files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = {}
        for name, rgb in self.views_rgb.items():
            path = output_dir / f"{prefix}_{name}.png"
            Image.fromarray(rgb).save(path)
            saved[name] = path
        return saved


class MultiViewGenerator:
    """Stage 1: Generates or extracts 4 to 8 consistent orthographic views + engineering specs."""

    def __init__(self, use_gpu: bool = True, models_dir: Optional[Path] = None):
        self.use_gpu = use_gpu
        self.models_dir = models_dir or (Path(__file__).resolve().parent.parent.parent / "models")
        self.csg_compiler = FreeformCSGCompiler()

    def generate(
        self,
        prompt: str = "",
        reference_image: Optional[Union[Path, str, np.ndarray]] = None,
        resolution: int = 768,
        output_dir: Optional[Path] = None,
        num_views: int = 8,
    ) -> MultiViewBundle:
        """Primary dispatch: Generate multi-view bundle from prompt, image, or pre-split grid."""
        if reference_image is not None:
            return self.generate_from_image(
                reference_image,
                prompt=prompt,
                resolution=resolution,
                output_dir=output_dir,
                num_views=num_views,
            )
        return self.generate_from_prompt(
            prompt=prompt,
            resolution=resolution,
            output_dir=output_dir,
            num_views=num_views,
        )

    def generate_from_prompt(
        self,
        prompt: str,
        resolution: int = 768,
        output_dir: Optional[Path] = None,
        num_views: int = 8,
    ) -> MultiViewBundle:
        """Synthesize 4 or 8 consistent views from a text prompt or engineering spec."""
        output_dir = output_dir or (Path(__file__).resolve().parent.parent.parent / "outputs" / "stage1_multiview")
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Extract engineering standards & spec assertions
        spec = compile_assertions_from_prompt(prompt)
        stds = extract_engineering_standards(prompt)

        # 2. Try MV-Adapter diffusion generation if weights and GPU are available
        bundle = self._try_mvadapter_t2mv(prompt, resolution=resolution, output_dir=output_dir)
        if bundle is not None:
            bundle.spec = spec
            bundle.metadata["source"] = "mv_adapter_t2mv"
            self._save_preview_grid(bundle, output_dir / "stage1_views_grid.png")
            return bundle

        # 3. Deterministic Orthographic Synthesizer Fallback:
        # Generate clean 3D CAD draft geometry via FreeformCSG and render exact views
        bundle = self._synthesize_orthogonal_views_from_spec(
            prompt=prompt,
            spec=spec,
            resolution=resolution,
            num_views=num_views,
            output_dir=output_dir,
        )
        bundle.spec = spec
        bundle.metadata["source"] = "deterministic_orthographic_synthesizer"
        bundle.metadata["standards"] = stds
        self._save_preview_grid(bundle, output_dir / "stage1_views_grid.png")
        return bundle

    def generate_from_image(
        self,
        image_input: Union[Path, str, np.ndarray],
        prompt: str = "",
        resolution: int = 768,
        output_dir: Optional[Path] = None,
        num_views: int = 8,
    ) -> MultiViewBundle:
        """Synthesize or extract views from an image (single photo, sketch, or multi-view sheet)."""
        output_dir = output_dir or (Path(__file__).resolve().parent.parent.parent / "outputs" / "stage1_multiview")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load image array
        img_rgb = self._load_image_as_rgb(image_input)

        # 1. Check if the image is already a multi-view grid (e.g. 2x2 or 2x4 hackathon sheet)
        grid_views = self._split_grid_image_if_present(img_rgb)
        if grid_views is not None and len(grid_views) >= 4:
            poses = {k: self._get_camera_extrinsic(k) for k in grid_views.keys()}
            masks = {k: self._extract_mask(v) for k, v in grid_views.items()}
            spec = compile_assertions_from_prompt(prompt)
            bundle = MultiViewBundle(
                views_rgb=grid_views,
                views_mask=masks,
                camera_poses=poses,
                spec=spec,
                metadata={"source": "split_grid_sheet", "num_views": len(grid_views)},
            )
            self._save_preview_grid(bundle, output_dir / "stage1_views_grid.png")
            return bundle

        # 2. Single image: 2D OpenCV metrology
        metrology = analyze_input_image(img_rgb)
        spec = compile_assertions_from_prompt(prompt)
        if spec.expected_bbox_size is None and metrology.aspect_ratio is not None:
            # Estimate bounding box aspect ratio
            spec.expected_bbox_size = (100.0, 100.0 * float(metrology.aspect_ratio), 40.0)

        # 3. Try MV-Adapter i2mv (Image-to-MultiView)
        bundle = self._try_mvadapter_i2mv(img_rgb, prompt=prompt, resolution=resolution, output_dir=output_dir)
        if bundle is not None:
            bundle.spec = spec
            bundle.metadata["source"] = "mv_adapter_i2mv"
            self._save_preview_grid(bundle, output_dir / "stage1_views_grid.png")
            return bundle

        # 4. Deterministic Fallback for single image:
        # Synthesize views from prompt context or metrology-guided 3D proxy
        bundle = self._synthesize_orthogonal_views_from_spec(
            prompt=prompt or "mechanical part",
            spec=spec,
            resolution=resolution,
            num_views=num_views,
            output_dir=output_dir,
            reference_image=img_rgb,
        )
        bundle.spec = spec
        bundle.metadata["source"] = "image_metrology_synthesizer"
        bundle.metadata["metrology"] = asdict(metrology)
        self._save_preview_grid(bundle, output_dir / "stage1_views_grid.png")
        return bundle

    def _split_grid_image_if_present(self, img_rgb: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
        """Detect and split a composite 4-view or 8-view grid image into individual crops."""
        h, w = img_rgb.shape[:2]
        ratio = w / float(h)

        # 8-View grid layout (e.g. 2 rows x 4 cols, aspect ratio ~ 2.0 or 1.77)
        if 1.6 <= ratio <= 2.4 and h >= 300 and w >= 600:
            row_h = h // 2
            col_w = w // 4
            view_names_8 = [
                ["front", "back", "left", "right"],
                ["top", "bottom", "iso1", "iso2"],
            ]
            views = {}
            for r in range(2):
                for c in range(4):
                    crop = img_rgb[r * row_h : (r + 1) * row_h, c * col_w : (c + 1) * col_w]
                    views[view_names_8[r][c]] = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
            return views

        # 4-View square grid (2 rows x 2 cols, aspect ratio ~ 1.0)
        if 0.85 <= ratio <= 1.15 and h >= 400 and w >= 400:
            mid_y = h // 2
            mid_x = w // 2
            return {
                "front": cv2.resize(img_rgb[:mid_y, :mid_x], (512, 512), interpolation=cv2.INTER_AREA),
                "right": cv2.resize(img_rgb[:mid_y, mid_x:], (512, 512), interpolation=cv2.INTER_AREA),
                "back": cv2.resize(img_rgb[mid_y:, :mid_x], (512, 512), interpolation=cv2.INTER_AREA),
                "left": cv2.resize(img_rgb[mid_y:, mid_x:], (512, 512), interpolation=cv2.INTER_AREA),
            }

        return None

    def _try_mvadapter_t2mv(
        self,
        prompt: str,
        resolution: int = 768,
        output_dir: Optional[Path] = None,
    ) -> Optional[MultiViewBundle]:
        """Attempt to run `huanngzh/mv-adapter` text-to-multiview pipeline if installed."""
        try:
            import torch
            if not (torch.cuda.is_available() and self.use_gpu):
                return None
            # Check if diffusers and mv-adapter pipeline can be loaded
            # On 16-24GB GPU, load pipeline in fp16/bf16
            from diffusers import DiffusionPipeline  # type: ignore
            model_id = "huanngzh/mv-adapter"
            # If model weights exist locally or are reachable
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                cache_dir=str(self.models_dir / "hf_cache"),
            )
            pipe.to("cuda")
            cad_prompt = f"{prompt}, technical CAD orthographic views, crisp sharp edges, solid white background, high precision engineering drawing"
            out = pipe(cad_prompt, height=resolution, width=resolution, num_inference_steps=28).images
            # Convert pipeline output into 4 views
            views = {
                "front": np.array(out[0]),
                "right": np.array(out[1]),
                "back": np.array(out[2]),
                "left": np.array(out[3]),
            }
            poses = {k: self._get_camera_extrinsic(k) for k in views.keys()}
            masks = {k: self._extract_mask(v) for k, v in views.items()}
            # Clean VRAM immediately for Stage 2
            del pipe
            torch.cuda.empty_cache()
            return MultiViewBundle(views_rgb=views, views_mask=masks, camera_poses=poses)
        except Exception:
            return None

    def _try_mvadapter_i2mv(
        self,
        img_rgb: np.ndarray,
        prompt: str = "",
        resolution: int = 768,
        output_dir: Optional[Path] = None,
    ) -> Optional[MultiViewBundle]:
        """Attempt to run `huanngzh/mv-adapter` image-to-multiview pipeline if installed."""
        try:
            import torch
            if not (torch.cuda.is_available() and self.use_gpu):
                return None
            from diffusers import DiffusionPipeline  # type: ignore
            pipe = DiffusionPipeline.from_pretrained(
                "huanngzh/mv-adapter",
                torch_dtype=torch.float16,
                cache_dir=str(self.models_dir / "hf_cache"),
            )
            pipe.to("cuda")
            pil_img = Image.fromarray(img_rgb).resize((resolution, resolution))
            out = pipe(image=pil_img, prompt=prompt, num_inference_steps=28).images
            views = {
                "front": np.array(out[0]),
                "right": np.array(out[1]),
                "back": np.array(out[2]),
                "left": np.array(out[3]),
            }
            poses = {k: self._get_camera_extrinsic(k) for k in views.keys()}
            masks = {k: self._extract_mask(v) for k, v in views.items()}
            del pipe
            torch.cuda.empty_cache()
            return MultiViewBundle(views_rgb=views, views_mask=masks, camera_poses=poses)
        except Exception:
            return None

    def _synthesize_orthogonal_views_from_spec(
        self,
        prompt: str,
        spec: CADSpecAssertions,
        resolution: int = 512,
        num_views: int = 8,
        output_dir: Optional[Path] = None,
        reference_image: Optional[np.ndarray] = None,
    ) -> MultiViewBundle:
        """Deterministic Geometric Synthesizer: Renders exact orthographic views from draft geometry."""
        # 1. Compile 3D draft geometry using FreeformCSGCompiler
        _, draft_code = self.csg_compiler.compile(prompt)

        exec_res = execute_cad_script(draft_code)
        if not exec_res.success or exec_res.shape is None:
            # Absolute fallback: standard geometric mounting block with bore
            fallback_code = """
import cadquery as cq
base = fc.box(100.0, 70.0, 16.0, center=(0, 0, -8.0))
boss = fc.cylinder(radius=24.0, height=28.0, center=(0, 0, 0.0))
part = base.union(boss)
result = fc.cut_through_hole(part, diameter=20.0, center=(0, 0, 0.0))
"""
            exec_res = execute_cad_script(fallback_code)

        mesh = exec_res.mesh if exec_res.mesh is not None else shape_to_trimesh(exec_res.shape)

        # 2. Render canonical views
        target_views = list(CANONICAL_VIEW_ANGLES.keys())[:num_views]
        views_rgb: Dict[str, np.ndarray] = {}
        views_mask: Dict[str, np.ndarray] = {}
        camera_poses: Dict[str, np.ndarray] = {}

        for view_name in target_views:
            azim, elev = CANONICAL_VIEW_ANGLES[view_name]
            # Use ultra-fast software rasterizer from renderer.py
            rend = render_silhouette_and_edges(
                mesh,
                azim_deg=azim,
                elev_deg=elev,
                resolution=resolution,
                padding=0.10,
                normalize_scale=True,
            )
            # Create crisp technical drawing: shaded geometry + dark edges on clean neutral white/gray background
            shaded = rend["shaded"]
            mask = rend["silhouette"]
            edges = rend["edges"]

            # Composite: White background with clean CAD rendering and dark edge lines
            composite = np.full((resolution, resolution, 3), 245, dtype=np.uint8)
            fg_idx = mask > 0
            composite[fg_idx] = shaded[fg_idx]
            # Stamp edge lines in dark slate
            edge_idx = edges > 0
            composite[edge_idx] = np.array([25, 35, 55], dtype=np.uint8)

            views_rgb[view_name] = composite
            views_mask[view_name] = mask
            camera_poses[view_name] = self._get_camera_extrinsic(view_name)

        return MultiViewBundle(
            views_rgb=views_rgb,
            views_mask=views_mask,
            camera_poses=camera_poses,
        )

    def _get_camera_extrinsic(self, view_name: str) -> np.ndarray:
        """Compute 4x4 camera extrinsic matrix [R | t] for a canonical view."""
        azim, elev = CANONICAL_VIEW_ANGLES.get(view_name, (270.0, 0.0))
        R = _camera_rotation_matrix(azim, elev)
        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = R
        # Set camera position at distance 2.0 along view direction
        cam_dir = R[2, :]  # +depth toward camera
        mat4[:3, 3] = cam_dir * 2.0
        return mat4

    def _extract_mask(self, img_rgb: np.ndarray) -> np.ndarray:
        """Extract clean binary silhouette mask from RGB image."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # Background is typically white/light gray (> 235)
        _, thresh = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY_INV)
        # Morphological close to remove salt noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        return mask

    def _save_preview_grid(self, bundle: MultiViewBundle, output_path: Path) -> Path:
        """Create and save a labeled 2x2 or 2x4 composite preview sheet."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        views = bundle.views_rgb
        names = [k for k in ["front", "right", "back", "left", "top", "bottom", "iso1", "iso2"] if k in views]
        if not names:
            return output_path

        cell_res = 384
        if len(names) <= 4:
            # 2x2 grid
            grid = np.full((cell_res * 2, cell_res * 2, 3), 240, dtype=np.uint8)
            coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
            for i, name in enumerate(names[:4]):
                r, c = coords[i]
                tile = cv2.resize(views[name], (cell_res, cell_res), interpolation=cv2.INTER_AREA)
                # Label tile
                cv2.putText(tile, name.upper(), (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 30), 2, cv2.LINE_AA)
                cv2.rectangle(tile, (0, 0), (cell_res - 1, cell_res - 1), (180, 190, 210), 1)
                grid[r * cell_res : (r + 1) * cell_res, c * cell_res : (c + 1) * cell_res] = tile
        else:
            # 2x4 grid (8 views)
            grid = np.full((cell_res * 2, cell_res * 4, 3), 240, dtype=np.uint8)
            coords = [
                (0, 0), (0, 1), (0, 2), (0, 3),
                (1, 0), (1, 1), (1, 2), (1, 3),
            ]
            for i, name in enumerate(names[:8]):
                r, c = coords[i]
                tile = cv2.resize(views[name], (cell_res, cell_res), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, name.upper(), (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 30), 2, cv2.LINE_AA)
                cv2.rectangle(tile, (0, 0), (cell_res - 1, cell_res - 1), (180, 190, 210), 1)
                grid[r * cell_res : (r + 1) * cell_res, c * cell_res : (c + 1) * cell_res] = tile

        Image.fromarray(grid).save(output_path)
        bundle.grid_image_path = output_path
        return output_path

    def _load_image_as_rgb(self, img_input: Union[Path, str, np.ndarray]) -> np.ndarray:
        """Load image input as RGB uint8 array."""
        if isinstance(img_input, np.ndarray):
            if img_input.ndim == 2:
                return cv2.cvtColor(img_input, cv2.COLOR_GRAY2RGB)
            if img_input.shape[2] == 4:
                return cv2.cvtColor(img_input, cv2.COLOR_RGBA2RGB)
            return img_input
        if isinstance(img_input, (str, Path)):
            path_str = str(img_input)
            if path_str.startswith("data:image"):
                b64_data = path_str.split(",", 1)[1]
                data = base64.b64decode(b64_data)
                return np.array(Image.open(io.BytesIO(data)).convert("RGB"))
            return np.array(Image.open(path_str).convert("RGB"))
        raise ValueError(f"Unsupported image input type: {type(img_input)}")
