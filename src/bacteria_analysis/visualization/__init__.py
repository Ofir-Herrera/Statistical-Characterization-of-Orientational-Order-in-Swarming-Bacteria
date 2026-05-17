"""
Visualization functions for bacteria analysis.

This module provides publication-quality plotting functions for:
- RDF curves (single and grouped)
- Diagnostic visualizations for Body RDF and Nematic RDF
- Segmentation overlays
"""
from bacteria_analysis.visualization.rdf_plots import (
    plot_rdf,
    plot_rdf_with_error,
    plot_rdf_by_groups,
    plot_rdf_by_density,
    plot_bacteria_count_histogram,
    save_figure,
    COLORS,
    FIGURE_SIZE,
    DPI,
)

from bacteria_analysis.visualization.diagnostics import (
    plot_body_rdf_diagnostic,
    plot_nematic_rdf_diagnostic,
    plot_mask_overlay,
)

__all__ = [
    # RDF plotting
    "plot_rdf",
    "plot_rdf_with_error",
    "plot_rdf_by_groups",
    "plot_bacteria_count_histogram",
    "save_figure",
    "plot_rdf_by_density",
    # Diagnostics
    "plot_body_rdf_diagnostic",
    "plot_nematic_rdf_diagnostic",
    "plot_mask_overlay",
    # Constants
    "COLORS",
    "FIGURE_SIZE",
    "DPI",
]
