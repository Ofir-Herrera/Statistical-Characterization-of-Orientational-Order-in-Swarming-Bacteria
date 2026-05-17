"""
Bacteria Analysis
=================

A pipeline for analyzing swarming bacteria microscopy images.

This package provides tools for:
- Cell segmentation using Cellpose
- Feature extraction via regionprops
- Radial distribution function (RDF) analysis
- Visualization and diagnostics

Example Usage
-------------
>>> from bacteria_analysis.analysis import compute_rdf
>>> from bacteria_analysis.io import load_regionprops
>>>
>>> df = load_regionprops("path/to/props.csv")
>>> r, g, meta = compute_rdf(df, image_shape=(1024, 1344))

Modules
-------
- io: Input/output utilities
- segmentation: Cellpose wrapper
- features: Feature extraction (regionprops)
- analysis: RDF computations
- visualization: Plotting functions
- pipeline: Batch processing runners
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from bacteria_analysis.config import (
    PIXEL_SIZE_UM,
    RDF_DR,
    RDF_MAX_RADIUS,
)

__all__ = [
    "__version__",
    "PIXEL_SIZE_UM",
    "RDF_DR",
    "RDF_MAX_RADIUS",
]
