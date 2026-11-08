"""Hidden-Target Benchmark Suite & HuggingFace Dataset/Model Bootstrapper."""

from forgecad.datasets.benchmark_suite import (
    BenchmarkTask,
    BenchmarkSummary,
    get_hidden_target_benchmark_tasks,
    run_hidden_target_benchmark,
)
from forgecad.datasets.hf_bootstrapper import (
    RECOMMENDED_DATASETS,
    RECOMMENDED_MODELS_RTX4060,
    RECOMMENDED_MODELS_SERVER_GPU,
    download_hf_dataset_sample,
)

__all__ = [
    "BenchmarkTask",
    "BenchmarkSummary",
    "get_hidden_target_benchmark_tasks",
    "run_hidden_target_benchmark",
    "RECOMMENDED_DATASETS",
    "RECOMMENDED_MODELS_RTX4060",
    "RECOMMENDED_MODELS_SERVER_GPU",
    "download_hf_dataset_sample",
]
