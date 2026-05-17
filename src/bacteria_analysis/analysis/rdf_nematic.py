"""
Nematic (Orientation-Weighted) Radial Distribution Function.

This module computes an orientation-weighted RDF that quantifies
the alignment between neighboring bacteria as a function of distance.

Mathematical Definition
-----------------------
Each neighbor pair (i, j) is weighted by |cos(θᵢ - θⱼ)|, where θ is
the bacterium's orientation angle.

For normalization, since the average of |cos(θ)| for random orientations
is 2/π, we divide by ρ × (2/π) instead of ρ alone.

This ensures g(r) → 1.0 for a completely random (uncorrelated) system.

Interpretation
--------------
- g(r) > 1: Neighbors at distance r are MORE aligned than random
- g(r) = 1: Random alignment (no correlation)
- g(r) < 1: Neighbors at distance r are LESS aligned than random

References
----------
de Gennes & Prost, "The Physics of Liquid Crystals" (1993)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bacteria_analysis.config import RDF_MAX_RADIUS, RDF_DR, PIXEL_SIZE_UM


def compute_nematic_rdf(
    df: pd.DataFrame,
    image_shape: tuple[int, int],
    *,
    dr: float | None = None,
    r_max: float | None = None,
    pixel_size: float = PIXEL_SIZE_UM,
    edge_mode: str = "guard",
    r_min: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute the nematic (orientation-weighted) RDF.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns:
        - 'centroid-0' (y) and 'centroid-1' (x) in pixels
        - 'orientation' in radians
    image_shape : tuple[int, int]
        Image dimensions as (height, width) in pixels.
    dr : float, optional
        Radial bin width in pixels.
    r_max : float, optional
        Maximum radius in pixels.
    pixel_size : float, optional
        Conversion factor from pixels to μm.
    edge_mode : {"guard", "none"}
        Edge correction method.
    r_min : float, optional
        Minimum reliable radius in pixels.

    Returns
    -------
    r_um : np.ndarray
        Bin centers in microns.
    g : np.ndarray
        Nematic RDF values (normalized so random = 1.0).
    meta : dict
        Metadata including rho, rho_nematic, N, mode.

    Raises
    ------
    ValueError
        If required columns are missing or insufficient particles.

    Examples
    --------
    >>> r, g, meta = compute_nematic_rdf(df, (1024, 1344))
    >>> # g > 1 means particles are aligned
    >>> # g = 1 means random orientation
    >>> # g < 1 means particles avoid alignment
    """
    H, W = image_shape[:2]

    # Defaults from config
    if dr is None:
        dr = float(RDF_DR)
    if r_max is None:
        r_max = min(float(RDF_MAX_RADIUS), min(H, W) / 2.0)

    # Validate columns
    required = {"centroid-0", "centroid-1", "orientation"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required}")

    # Extract positions and orientations
    centers = np.column_stack([
        df["centroid-1"].to_numpy(dtype=float),  # x
        df["centroid-0"].to_numpy(dtype=float),  # y
    ])
    thetas = df["orientation"].to_numpy(dtype=float)
    
    # Unit vectors from orientations
    u_vecs = np.column_stack([np.cos(thetas), np.sin(thetas)])

    N = len(centers)
    if N < 2:
        raise ValueError("Need at least 2 particles.")

    # Density (with nematic normalization factor)
    area_px = float(H * W)
    rho_particle = N / area_px
    rho_nematic = rho_particle * (2.0 / np.pi)  # Expected alignment for random

    # Radial bins
    edges = np.arange(0.0, r_max + dr, dr, dtype=float)
    r_in = edges[:-1]
    r_out = edges[1:]
    r_mid = 0.5 * (r_in + r_out)

    # KD-tree for neighbor queries
    tree = cKDTree(centers)

    # Compute weighted RDF
    g_vals = np.full_like(r_mid, np.nan, dtype=float)
    n_eff = np.zeros_like(r_mid, dtype=int)
    x, y = centers[:, 0], centers[:, 1]

    for k, (rin, rout) in enumerate(zip(r_in, r_out)):
        # Edge correction
        if edge_mode == "guard":
            margin = rout
            valid_mask = (
                (x >= margin) & (x <= W - margin) &
                (y >= margin) & (y <= H - margin)
            )
        else:
            valid_mask = np.ones(N, dtype=bool)

        valid_indices = np.where(valid_mask)[0]
        n_centers = len(valid_indices)
        n_eff[k] = n_centers

        if n_centers == 0:
            continue

        # Query neighbors for all valid centers at once
        neighbors_list = tree.query_ball_point(centers[valid_indices], rout)
        weighted_sum = 0.0

        for i_local, idx_center in enumerate(valid_indices):
            neighbors = np.array(neighbors_list[i_local], dtype=int)
            
            # Remove self
            neighbors = neighbors[neighbors != idx_center]
            if len(neighbors) == 0:
                continue

            # Filter to shell [rin, rout)
            d_vec = centers[neighbors] - centers[idx_center]
            dists_sq = d_vec[:, 0]**2 + d_vec[:, 1]**2
            shell_mask = dists_sq >= rin**2
            valid_neighbors = neighbors[shell_mask]
            
            if len(valid_neighbors) == 0:
                continue

            # Compute alignment weights: |cos(θᵢ - θⱼ)| = |uᵢ · uⱼ|
            u_center = u_vecs[idx_center]
            u_neighbors = u_vecs[valid_neighbors]
            dot_products = u_neighbors @ u_center
            weights = np.abs(dot_products)

            weighted_sum += np.sum(weights)

        # Normalize
        mean_weighted = weighted_sum / n_centers
        dr_bin = rout - rin
        shell_area = np.pi * (dr_bin**2 + 2.0 * rin * dr_bin)

        if shell_area > 0:
            g_vals[k] = mean_weighted / (rho_nematic * shell_area)

    # Mask small-r bins
    if r_min is not None:
        g_vals = np.where(r_mid >= r_min, g_vals, np.nan)

    r_um = r_mid * pixel_size

    meta = {
        "rho": rho_particle,
        "rho_nematic": rho_nematic,
        "N": N,
        "mode": "nematic_cosine_similarity",
        "dr": dr,
        "r_max": r_max,
        "n_effective": n_eff,
    }

    return r_um, g_vals, meta


# Alias for backward compatibility
compute_rdf_cosine_similarity = compute_nematic_rdf
