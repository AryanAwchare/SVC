"""Evaluation metrics and benchmarking harness for Singing Voice Conversion."""
from .metrics import (
    BenchmarkRecord,
    compute_f0_rmse_cents,
    compute_spectral_convergence,
    compute_bleed_leakage_ratio,
    compute_clipping_and_peak_db,
    evaluate_pair,
)
from .run_benchmark import export_scorecard_markdown

__all__ = [
    "BenchmarkRecord",
    "compute_f0_rmse_cents",
    "compute_spectral_convergence",
    "compute_bleed_leakage_ratio",
    "compute_clipping_and_peak_db",
    "evaluate_pair",
    "export_scorecard_markdown",
]
