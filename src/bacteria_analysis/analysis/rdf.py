"""
Basic Radial Distribution Function g(r) computation.

This module computes the centroid-based RDF for 2D point patterns
(bacterial centroids).

Mathematical Definition
-----------------------
    g(r) = n(r) / [ρ × A(r, Δr)]

where:
    n(r)   = mean number of neighbors per particle in [r, r+Δr)
    ρ      = global number density (N / area)
    A      = exact annulus area: π × ((r+Δr)² - r²)

References
----------
Hansen & McDonald, "Theory of Simple Liquids" (2013)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bacteria_analysis.config import RDF_MAX_RADIUS, RDF_DR, PIXEL_SIZE_UM


@dataclass(frozen=True)
class RDFResult:
    """
    Result container for RDF computation.
    
    Attributes
    ----------
    r : np.ndarray
        Bin centers in physical units (μm).
    g : np.ndarray
        RDF values g(r).
    rho : float
        Global number density (particles/px²).
    n_particles : int
        Number of particles used.
    dr : float
        Bin width (px).
    r_max : float
        Maximum radius (px).
    n_effective : np.ndarray
        Number of contributing particles per bin.
    """
    r: np.ndarray
    g: np.ndarray
    rho: float
    n_particles: int
    dr: float
    r_max: float
    n_effective: np.ndarray


def compute_rdf(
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
    Compute the radial distribution function g(r) for bacterial centroids.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'centroid-0' (y) and 'centroid-1' (x) in pixels.
    image_shape : tuple[int, int]
        Image dimensions as (height, width) in pixels.
    dr : float, optional
        Radial bin width in pixels. Default: RDF_DR from config.
    r_max : float, optional
        Maximum radius in pixels. Default: RDF_MAX_RADIUS from config.
    pixel_size : float, optional
        Conversion factor from pixels to μm. Default: PIXEL_SIZE_UM.
    edge_mode : {"guard", "none"}
        Edge correction method:
        - "guard": Exclude particles too close to image boundary
        - "none": No edge correction
    r_min : float, optional
        Minimum reliable radius in pixels. Bins below this are set to NaN.

    Returns
    -------
    r_um : np.ndarray
        Bin centers in microns.
    g : np.ndarray
        RDF values.
    meta : dict
        Metadata including rho, N, dr, r_max, etc.

    Raises
    ------
    ValueError
        If DataFrame is missing required columns or has fewer than 2 particles.

    Examples
    --------
    >>> from bacteria_analysis.io import load_regionprops
    >>> df = load_regionprops("props.csv")
    >>> r, g, meta = compute_rdf(df, image_shape=(1024, 1344))
    >>> print(f"Found {meta['N']} particles, density = {meta['rho']:.2e}")
    """
    H, W = image_shape[:2]

    # Use config defaults if not specified
    if dr is None:
        dr = float(RDF_DR)
    if r_max is None:
        r_max = min(float(RDF_MAX_RADIUS), min(H, W) / 2.0)

    # Validate input
    required = {"centroid-0", "centroid-1"}
    if not required.issubset(df.columns):
        raise ValueError(
            "DataFrame must contain 'centroid-0' (y) and 'centroid-1' (x) columns."
        )

    # Extract centroids as (x, y) for KD-tree
    centers = np.column_stack([
        df["centroid-1"].to_numpy(),  # x
        df["centroid-0"].to_numpy(),  # y
    ])
    N = len(centers)
    
    if N < 2:
        raise ValueError("Need at least 2 particles to compute RDF.")

    # Global density
    area_px = float(H) * float(W)
    rho = N / area_px

    # Radial bins
    edges = np.arange(0.0, r_max + dr, dr, dtype=float)
    if edges.size < 2:
        raise ValueError("Not enough bins: increase r_max or decrease dr.")

    r_in = edges[:-1]
    r_out = edges[1:]
    r_mid = 0.5 * (r_in + r_out)

    # Build KD-tree for neighbor queries
    tree = cKDTree(centers)

    def count_within(radius: float) -> np.ndarray:
        """Count neighbors within radius (excluding self)."""
        neighbors = tree.query_ball_point(centers, radius)
        return np.array([len(n) - 1 for n in neighbors], dtype=np.int32)

    # Count neighbors in each shell
    counts_in = np.zeros((N, len(r_in)), dtype=np.int32)
    counts_out = np.zeros((N, len(r_out)), dtype=np.int32)

    for k, rin in enumerate(r_in):
        if rin > 0:
            counts_in[:, k] = count_within(rin)
    for k, rout in enumerate(r_out):
        counts_out[:, k] = count_within(rout)

    shell_counts = counts_out - counts_in

    # Compute g(r) with optional edge correction
    x, y = centers[:, 0], centers[:, 1]
    g_vals = np.full_like(r_mid, np.nan, dtype=float)
    n_eff = np.zeros_like(r_mid, dtype=int)

    for k, (rin, rout) in enumerate(zip(r_in, r_out)):
        if edge_mode == "guard":
            margin = rout
            valid = (
                (x >= margin) & (x <= W - margin) &
                (y >= margin) & (y <= H - margin)
            )
        else:
            valid = np.ones(N, dtype=bool)

        n_ok = int(valid.sum())
        n_eff[k] = n_ok
        
        if n_ok == 0:
            continue

        mean_neighbors = shell_counts[valid, k].mean()

        # Exact annulus area
        dr_bin = rout - rin
        shell_area = np.pi * (dr_bin * dr_bin + 2.0 * rin * dr_bin)
        
        if shell_area > 0:
            g_vals[k] = mean_neighbors / (rho * shell_area)

    # Mask small-r bins if requested
    if r_min is not None:
        g_vals = np.where(r_mid >= r_min, g_vals, np.nan)

    # Convert to physical units
    r_um = r_mid * pixel_size

    meta = {
        "rho": rho,
        "area_px": area_px,
        "N": N,
        "dr": dr,
        "r_max": r_max,
        "edges": edges,
        "n_effective": n_eff,
        "r_min": r_min,
        "pixel_size": pixel_size,
    }

    return r_um, g_vals, meta


def compute_rdf_batch(
    dataframes: list[pd.DataFrame],
    image_shapes: list[tuple[int, int]],
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute RDF for multiple images and return mean ± std.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        Regionprops tables for each image.
    image_shapes : list of tuple
        Image shapes (H, W) for each image.
    **kwargs
        Additional arguments passed to compute_rdf.

    Returns
    -------
    r : np.ndarray
        Bin centers (μm).
    g_mean : np.ndarray
        Mean g(r).
    g_std : np.ndarray
        Standard deviation of g(r).
    meta : dict
        Aggregated metadata.
    """
    all_g = []
    r_ref = None

    for df, shape in zip(dataframes, image_shapes):
        try:
            r, g, _ = compute_rdf(df, shape, **kwargs)
            if r_ref is None:
                r_ref = r
            if len(g) == len(r_ref):
                all_g.append(g)
        except ValueError:
            continue

    if not all_g:
        raise ValueError("No valid RDF curves computed.")

    g_stack = np.vstack(all_g)
    g_mean = np.nanmean(g_stack, axis=0)
    g_std = np.nanstd(g_stack, axis=0, ddof=1)

    meta = {
        "n_images": len(all_g),
        "g_sem": g_std / np.sqrt(len(all_g)),
    }

    return r_ref, g_mean, g_std, meta
