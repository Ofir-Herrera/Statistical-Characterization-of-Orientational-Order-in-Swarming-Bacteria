"""
Analysis modules for bacterial dynamics.

This package provides functions for computing various forms of the
radial distribution function (RDF) g(r):

- Basic RDF: Centroid-based, standard definition
- Nematic RDF: Orientation-weighted (alignment correlation)
- Body RDF: 3-point sampling for extended particles

All functions follow a consistent interface:
    r, g, meta = compute_xxx(df, image_shape, ...)

Entropy analysis (Sorkin et al. 2023):
    result = compute_entropy_single(df, image_shape)
    means, errors, meta = compute_entropy_batch(dfs, shapes)
"""
from bacteria_analysis.analysis.rdf import (
    compute_rdf,
    compute_rdf_batch,
    RDFResult,
)

from bacteria_analysis.analysis.rdf_nematic import (
    compute_nematic_rdf,
    compute_rdf_cosine_similarity,  # alias
)

from bacteria_analysis.analysis.rdf_body import (
    compute_body_rdf,
    compute_rdf_threepoint,  # alias
    build_body_points,
    BodyRDFMeta,
)

from bacteria_analysis.analysis.validation import (
    generate_synthetic_bacteria,
    run_null_model_validation,
    plot_synthetic_data,
    plot_validation_results,
    run_full_validation,
    SyntheticDataParams,
)

from bacteria_analysis.analysis.structure_factor import (
    compute_structure_factor,
    compute_structure_factor_batch,
    run_structure_factor_validation,
)

from bacteria_analysis.analysis.orientation_tensor import (
    compute_D2_matrix,
    compute_D2_batch,
)

from bacteria_analysis.analysis.entropy import (
    compute_entropy_single,
    compute_entropy_batch,
    compute_entropy_vs_density,
    EntropyResult,
)

__all__ = [
    # Basic RDF
    "compute_rdf",
    "compute_rdf_batch",
    "RDFResult",
    # Nematic RDF
    "compute_nematic_rdf",
    "compute_rdf_cosine_similarity",
    # Body RDF
    "compute_body_rdf",
    "compute_rdf_threepoint",
    "build_body_points",
    "BodyRDFMeta",
    # Structure factor
    "compute_structure_factor",
    "compute_structure_factor_batch",
    "run_structure_factor_validation",
    # Orientational correlation matrix
    "compute_D2_matrix",
    "compute_D2_batch",
    # Entropy
    "compute_entropy_single",
    "compute_entropy_batch",
    "compute_entropy_vs_density",
    "EntropyResult",
    # Validation
    "generate_synthetic_bacteria",
    "run_null_model_validation",
    "plot_synthetic_data",
    "plot_validation_results",
    "run_full_validation",
    "SyntheticDataParams",
]