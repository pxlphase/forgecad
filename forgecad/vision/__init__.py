"""Multi-View Diagnostic Renderer, CV Metrology Pre-Processor, and Continuous Parameter Optimizer."""

from forgecad.vision.renderer import (
    render_diagnostic_sheet,
    render_silhouette_and_edges,
    render_visual_diff,
)
from forgecad.vision.metrology import (
    ImageMetrologyReport,
    analyze_input_image,
)
from forgecad.vision.param_optimizer import (
    OptimizationResult,
    optimize_parameters_to_image,
    optimize_parameters_to_mesh,
)

__all__ = [
    "render_diagnostic_sheet",
    "render_silhouette_and_edges",
    "render_visual_diff",
    "ImageMetrologyReport",
    "analyze_input_image",
    "OptimizationResult",
    "optimize_parameters_to_image",
    "optimize_parameters_to_mesh",
]
