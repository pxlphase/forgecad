"""Hidden-Target Geometric Similarity Scoring & CADTests B-Rep Verification Engine."""

from forgecad.eval.metrics import (
    SimilarityReport,
    compute_geometric_similarity,
    compute_volumetric_iou,
    compute_chamfer_and_fscore,
)
from forgecad.eval.cad_tests import (
    CADTestResult,
    CADTestSuiteResult,
    CADSpecAssertions,
    run_cad_tests,
)

__all__ = [
    "SimilarityReport",
    "compute_geometric_similarity",
    "compute_volumetric_iou",
    "compute_chamfer_and_fscore",
    "CADTestResult",
    "CADTestSuiteResult",
    "CADSpecAssertions",
    "run_cad_tests",
]
