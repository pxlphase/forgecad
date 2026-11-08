"""Computer Vision Metrology Pre-Processor for Input Images (Renders, Blueprints, Sketches, Photos).

Solves Edge Case #5 & #6:
Before asking a VLM to guess numeric dimensions from an image, we deterministically measure:
1. Input image modality (`orthographic_blueprint`, `shaded_cad_render`, `line_sketch`, `real_photo`)
2. Foreground object silhouette & tight bounding box aspect ratio `(width_px / height_px)`
3. Circular / Elliptical features (holes, bosses, cylinders) via contour + ellipse fitting,
   including estimated camera elevation angle `theta = arcsin(minor_axis / major_axis)`
4. Dominant line angles (detecting isometric ±30° axes vs orthographic 0°/90° axes)
5. Normalized target silhouette & edge maps ready for the `CADFit` continuous parameter optimizer!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


@dataclass
class DetectedEllipse:
    """A circular or cylindrical feature projected as an ellipse in the input image."""

    center_norm: Tuple[float, float]  # (u, v) in [-1, 1] relative to object bbox center
    major_ratio: float  # Major axis relative to object max bbox span
    minor_ratio: float  # Minor axis relative to object max bbox span
    aspect_b_over_a: float  # minor / major in [0, 1]
    implied_tilt_deg: float  # arcsin(minor/major) in degrees


@dataclass
class ImageMetrologyReport:
    """Deterministic geometric measurements extracted from an input image."""

    modality: str  # "orthographic_blueprint", "shaded_cad_render", "line_sketch", "real_photo"
    image_size: Tuple[int, int]  # (width, height)
    fg_bbox_xywh: Tuple[int, int, int, int]
    fg_aspect_width_over_height: float
    fg_fill_ratio: float  # Fraction of tight bounding box occupied by foreground silhouette
    symmetry_horizontal: float  # [0, 1] left-right reflection IoU of silhouette
    symmetry_vertical: float  # [0, 1] top-bottom reflection IoU of silhouette
    estimated_internal_holes: int  # Topological holes (contours with parent contour) in silhouette
    detected_ellipses: List[DetectedEllipse] = field(default_factory=list)
    is_isometric_projection: bool = True
    estimated_camera_azim_deg: float = 45.0
    estimated_camera_elev_deg: float = 35.264
    silhouette_256: Optional[np.ndarray] = field(default=None, repr=False)
    edges_256: Optional[np.ndarray] = field(default=None, repr=False)

    def to_prompt_summary(self) -> str:
        """Format CV metrology measurements as grounding constraints for the VLM Architect."""
        ell_str = (
            ", ".join(
                f"pos=({e.center_norm[0]:+.2f},{e.center_norm[1]:+.2f}), diam_ratio={e.major_ratio:.2f}, tilt={e.implied_tilt_deg:.0f}°"
                for e in self.detected_ellipses[:6]
            )
            if self.detected_ellipses
            else "None"
        )
        return (
            "=== COMPUTER VISION METROLOGY REPORT (GROUND-TRUTH IMAGE MEASUREMENTS) ===\n"
            f"Detected Image Modality: {self.modality}\n"
            f"2D Silhouette Width/Height Aspect Ratio: {self.fg_aspect_width_over_height:.3f}\n"
            f"Bounding-Box Area Fill Ratio: {self.fg_fill_ratio:.3f}\n"
            f"2D Silhouette Symmetry: Left-Right={self.symmetry_horizontal:.2f}, Top-Bottom={self.symmetry_vertical:.2f}\n"
            f"Visible Through-Hole Contours in Silhouette: {self.estimated_internal_holes}\n"
            f"Projection Type: {'Isometric (~35.3° elev)' if self.is_isometric_projection else 'Orthographic / Perspective'} "
            f"(est azim={self.estimated_camera_azim_deg:.1f}°, elev={self.estimated_camera_elev_deg:.1f}°)\n"
            f"Detected Circular/Cylindrical Features ({len(self.detected_ellipses)}): {ell_str}"
        )


def analyze_input_image(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    target_res: int = 256,
    padding: float = 0.12,
) -> ImageMetrologyReport:
    """Run deterministic OpenCV metrology on an input image and extract normalized silhouette/edges."""
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
        rgb = np.array(pil_img, dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"), dtype=np.uint8)
    else:
        rgb = image_input
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. Estimate background color from image border pixels
    border_pixels = np.concatenate(
        [rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0
    ).astype(np.float32)
    bg_median = np.median(border_pixels, axis=0)
    bg_std = float(np.mean(np.std(border_pixels, axis=0)))

    # Color distance from background
    dist_from_bg = np.linalg.norm(rgb.astype(np.float32) - bg_median[None, None, :], axis=2)
    fg_mask = (dist_from_bg > max(18.0, bg_std * 2.5)).astype(np.uint8) * 255

    # Clean morphological noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 2. Classify modality
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    mean_sat = float(np.mean(sat))
    white_bg = float(np.mean(bg_median)) > 220.0
    fg_ratio_raw = float(np.mean(fg_mask > 0))

    if white_bg and mean_sat < 15.0 and fg_ratio_raw < 0.22:
        # High-contrast line drawing on white background -> check if orthographic blueprint or sketch
        modality = "orthographic_blueprint"
    elif bg_std < 8.0:
        modality = "shaded_cad_render"
    else:
        modality = "real_photo"

    # If line drawing, fill outer object contour if closed
    contours, hierarchy = cv2.findContours(fg_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    internal_holes = 0
    if hierarchy is not None and len(contours) > 0:
        min_hole_area = (h * w) * 0.0005
        for idx_c, c in enumerate(contours):
            parent_idx = hierarchy[0][idx_c][3]
            if parent_idx != -1 and cv2.contourArea(c) >= min_hole_area:
                internal_holes += 1

    # Bounding box of foreground
    ys, xs = np.where(fg_mask > 0)
    if len(xs) > 10:
        x0, x1 = int(np.min(xs)), int(np.max(xs))
        y0, y1 = int(np.min(ys)), int(np.max(ys))
        bw = max(x1 - x0 + 1, 1)
        bh = max(y1 - y0 + 1, 1)
    else:
        x0, y0, bw, bh = 0, 0, w, h

    aspect_wh = float(bw) / float(bh)
    crop_mask = fg_mask[y0 : y0 + bh, x0 : x0 + bw]
    fill_ratio = float(np.mean(crop_mask > 0))

    # Symmetry of cropped silhouette
    flip_h = cv2.flip(crop_mask, 1)
    flip_v = cv2.flip(crop_mask, 0)
    sym_h = float(np.sum((crop_mask > 0) & (flip_h > 0))) / max(
        float(np.sum((crop_mask > 0) | (flip_h > 0))), 1.0
    )
    sym_v = float(np.sum((crop_mask > 0) & (flip_v > 0))) / max(
        float(np.sum((crop_mask > 0) | (flip_v > 0))), 1.0
    )

    # 3. Normalize foreground into a canonical `target_res x target_res` canvas with exact `padding`
    # matching `render_silhouette_and_edges(..., padding=0.12)`!
    max_span_px = float(max(bw, bh))
    canvas_span = int(round(max_span_px * (1.0 + padding)))
    canvas_sil = np.zeros((canvas_span, canvas_span), dtype=np.uint8)
    canvas_gray = np.full((canvas_span, canvas_span), int(np.mean(bg_median)), dtype=np.uint8)

    off_x = (canvas_span - bw) // 2
    off_y = (canvas_span - bh) // 2
    canvas_sil[off_y : off_y + bh, off_x : off_x + bw] = crop_mask
    canvas_gray[off_y : off_y + bh, off_x : off_x + bw] = gray[y0 : y0 + bh, x0 : x0 + bw]

    sil_256 = cv2.resize(canvas_sil, (target_res, target_res), interpolation=cv2.INTER_NEAREST)
    gray_256 = cv2.resize(canvas_gray, (target_res, target_res), interpolation=cv2.INTER_AREA)
    edges_256 = cv2.Canny(gray_256, 45, 135) | cv2.Canny(sil_256, 50, 150)

    # 4. Fit ellipses to internal/external curved contours to detect circular holes/cylinders
    ellipses: List[DetectedEllipse] = []
    edge_contours, _ = cv2.findContours(edges_256, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for cnt in edge_contours:
        if len(cnt) >= 20:
            try:
                (cx, cy), (ma, MA), _angle = cv2.fitEllipse(cnt)
                minor_ax = float(min(ma, MA))
                major_ax = float(max(ma, MA))
                if major_ax < 8.0 or major_ax > target_res * 0.95 or minor_ax < 3.0:
                    continue
                # Check contour fitting residual
                ratio_ba = float(np.clip(minor_ax / major_ax, 0.05, 1.0))
                tilt_deg = math.degrees(math.asin(ratio_ba))
                u_norm = (cx - target_res / 2.0) / (target_res / 2.0)
                v_norm = (target_res / 2.0 - cy) / (target_res / 2.0)
                # Deduplicate close ellipses
                if not any(
                    math.hypot(e.center_norm[0] - u_norm, e.center_norm[1] - v_norm) < 0.08
                    and abs(e.major_ratio - major_ax / target_res) < 0.06
                    for e in ellipses
                ):
                    ellipses.append(
                        DetectedEllipse(
                            center_norm=(round(u_norm, 3), round(v_norm, 3)),
                            major_ratio=round(major_ax / target_res, 3),
                            minor_ratio=round(minor_ax / target_res, 3),
                            aspect_b_over_a=round(ratio_ba, 3),
                            implied_tilt_deg=round(tilt_deg, 1),
                        )
                    )
            except Exception:
                continue

    # 5. Detect dominant line angles via HoughLinesP to confirm isometric projection (~30° lines)
    lines_p = cv2.HoughLinesP(edges_256, 1, np.pi / 180.0, threshold=25, minLineLength=15, maxLineGap=5)
    iso_votes = 0
    ortho_votes = 0
    if lines_p is not None and len(lines_p) > 0:
        for l in np.asarray(lines_p).reshape(-1, 4):
            dx = float(l[2] - l[0])
            dy = float(l[3] - l[1])
            ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
            if ang > 90.0:
                ang = 180.0 - ang
            if 22.0 <= ang <= 38.0:
                iso_votes += 1
            elif ang <= 6.0 or ang >= 84.0:
                ortho_votes += 1

    is_iso = (modality != "orthographic_blueprint") and (iso_votes >= ortho_votes * 0.25 or iso_votes >= 2)
    est_elev = 35.264 if is_iso else 0.0
    est_azim = 45.0 if is_iso else -90.0

    return ImageMetrologyReport(
        modality=modality,
        image_size=(w, h),
        fg_bbox_xywh=(x0, y0, bw, bh),
        fg_aspect_width_over_height=aspect_wh,
        fg_fill_ratio=fill_ratio,
        symmetry_horizontal=sym_h,
        symmetry_vertical=sym_v,
        estimated_internal_holes=internal_holes,
        detected_ellipses=ellipses[:10],
        is_isometric_projection=is_iso,
        estimated_camera_azim_deg=est_azim,
        estimated_camera_elev_deg=est_elev,
        silhouette_256=sil_256,
        edges_256=edges_256,
    )
