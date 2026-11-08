"""ForgeCAD Engineering Audit Report & Interactive Benchmark Dashboard Generator."""

from forgecad.reporting.report_engine import (
    generate_benchmark_html_dashboard,
    generate_part_audit_report,
)

__all__ = [
    "generate_part_audit_report",
    "generate_benchmark_html_dashboard",
]
