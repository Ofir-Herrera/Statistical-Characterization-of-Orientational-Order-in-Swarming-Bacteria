"""
Pipeline orchestration module.

Provides high-level functions for running the complete analysis
pipeline on datasets.
"""
from bacteria_analysis.pipeline.runners import (
    compute_rdf_batch,
    run_pipeline, run_rdf_analysis
)

__all__ = [
    "compute_rdf_batch",
    "run_pipeline",
    "run_rdf_analysis",
]
