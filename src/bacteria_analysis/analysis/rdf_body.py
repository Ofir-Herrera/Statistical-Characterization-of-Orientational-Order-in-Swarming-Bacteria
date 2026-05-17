"""
Body-Based (3-Point) Radial Distribution Function.

This module computes an RDF that accounts for the finite size and shape
of rod-shaped bacteria by sampling 3 points along each bacterium's body.

Method
------
For each bacterium, we sample 3 points along its major axis:
- Rear (1/6 of length from center)
- Center (centroid)
- Head (5/6 of length from center)

When counting neighbors in an annulus around bacterium i, each neighbor j
contributes a weight equal to (k/3) where k is the number of its body
points inside the annulus.

This approach:
1. Accounts for the extended shape of bacteria
2. Avoids overcounting/undercounting at short distances
3. Is more appropriate for rod-shaped particles than centroid-only RDF

References
----------
Frenkel & Smit, "Understanding Molecular Simulation" (2002)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bacteria_analysis.config import PIXEL_SIZE_UM


@dataclass(frozen=True)
class BodyRDFMeta:
    """Metadata from 3-point body RDF computation."""
    n_objects: int
    rho: float
    n_centers_used: np.ndarray
    edge_mode: str
    membership: str


def build_body_points(
    df: pd.DataFrame,
    fractions: tuple[float, ...] = (1/6, 1/2, 5/6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sample points along each bacterium's body.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: centroid-0, centroid-1, orientation, major_axis_length
    fractions : tuple of float
        Positions along the major axis (0.5 = center).

    Returns
    -------
    centroids_rc : np.ndarray
        Shape (N, 2) with (row, col) centroids.
    points_rc : np.ndarray
        Shape (N×len(fractions), 2) with all sample points.
    point_owner : np.ndarray
        Shape (N×len(fractions),) mapping each point to its bacterium index.
    """
    required = {"centroid-0", "centroid-1", "orientation", "major_axis_length"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    centroids_rc = np.column_stack([
        df["centroid-0"].to_numpy(dtype=float),  # row
        df["centroid-1"].to_numpy(dtype=float),  # col
    ])
    
    theta = df["orientation"].to_numpy(dtype=float)
    L = df["major_axis_length"].to_numpy(dtype=float)
    
    # Unit direction vectors in (row, col) space
    u_r = np.cos(theta)
    u_c = np.sin(theta)
    u_rc = np.column_stack([u_r, u_c])

    N = len(df)
    n_pts = len(fractions)
    
    points_rc = np.zeros((N * n_pts, 2), dtype=float)
    point_owner = np.zeros(N * n_pts, dtype=int)

    for i in range(N):
        for j, f in enumerate(fractions):
            # Offset from center: (f - 0.5) * L
            offset = (f - 0.5) * L[i]
            points_rc[i * n_pts + j] = centroids_rc[i] + offset * u_rc[i]
            point_owner[i * n_pts + j] = i

    return centroids_rc, points_rc, point_owner


def compute_body_rdf(
    df: pd.DataFrame,
    image_shape: tuple[int, int],
    *,
    r_max_um: float = 40.0,
    dr_um: float = 0.5,
    r_min_um: float | None = 3.5,
    edge_mode: Literal["guard", "none"] = "guard",
    membership: Literal["fraction", "any"] = "fraction",
    pixel_size: float = PIXEL_SIZE_UM,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Compute body-based RDF using 3 sample points per bacterium.

    Parameters
    ----------
    df : pd.DataFrame
        Regionprops table with centroid, orientation, major_axis_length.
    image_shape : tuple[int, int]
        Image dimensions (height, width) in pixels.
    r_max_um : float
        Maximum radius in microns.
    dr_um : float
        Bin width in microns.
    r_min_um : float, optional
        Minimum radius (bins below this are NaN).
    edge_mode : {"guard", "none"}
        Edge correction method.
    membership : {"fraction", "any"}
        How to count neighbors:
        - "fraction": weight = (# points in annulus) / 3
        - "any": weight = 1 if any point in annulus
    pixel_size : float
        Microns per pixel.

    Returns
    -------
    r_um : np.ndarray
        Bin centers in microns.
    g : np.ndarray
        Body RDF values.
    meta : dict
        Metadata dictionary.

    Examples
    --------
    >>> r, g, meta = compute_body_rdf(df, (1024, 1344), r_max_um=40, dr_um=0.5)
    """
    H, W = image_shape[:2]

    # Build 3 body points per bacterium
    centroids_rc, points_rc, point_owner = build_body_points(df)
    N = len(centroids_rc)
    
    if N < 2:
        raise ValueError("Need at least 2 bacteria for RDF.")

    # Convert to pixels
    r_max_px = r_max_um / pixel_size
    dr_px = dr_um / pixel_size
    r_min_px = None if r_min_um is None else r_min_um / pixel_size

    # Radial bins
    n_bins = int(np.floor(r_max_px / dr_px))
    edges = np.linspace(0.0, n_bins * dr_px, n_bins + 1)
    r_centers_px = 0.5 * (edges[:-1] + edges[1:])

    # Density
    area_px = float(H * W)
    rho = N / area_px

    # Build KD-tree on body points for fast queries
    tree = cKDTree(points_rc[:, ::-1])  # Convert (row,col) to (x,y)

    # Pre-group points by owner
    n_pts_per_bac = 3
    pts_by_owner = [
        points_rc[point_owner == j, ::-1]  # (x, y) format
        for j in range(N)
    ]

    # Centroid positions for guard-band calculation
    centroids_xy = centroids_rc[:, ::-1]  # (x, y)
    
    if edge_mode == "guard":
        # Distance from each centroid to nearest edge
        dist_to_edge = np.minimum.reduce([
            centroids_xy[:, 0],           # distance to left
            W - centroids_xy[:, 0],       # distance to right
            centroids_xy[:, 1],           # distance to top
            H - centroids_xy[:, 1],       # distance to bottom
        ])
    else:
        dist_to_edge = None

    g_vals = np.full(n_bins, np.nan, dtype=float)
    n_centers_used = np.zeros(n_bins, dtype=int)

    for k in range(n_bins):
        r_in = edges[k]
        r_out = edges[k + 1]

        # Determine valid centers for this bin
        if edge_mode == "guard" and dist_to_edge is not None:
            valid_centers = dist_to_edge >= r_out
        else:
            valid_centers = np.ones(N, dtype=bool)

        idx_centers = np.where(valid_centers)[0]
        n_centers_used[k] = len(idx_centers)
        
        if len(idx_centers) == 0:
            continue

        counts = np.zeros(len(idx_centers), dtype=float)

        for t, i in enumerate(idx_centers):
            center_xy = centroids_xy[i]
            
            # Find all body points in outer radius
            idx_out = tree.query_ball_point(center_xy, r_out)
            idx_in = tree.query_ball_point(center_xy, r_in) if r_in > 0 else []
            
            # Points in shell
            shell_idx = set(idx_out) - set(idx_in)
            
            if not shell_idx:
                continue

            # Map points to their owners, excluding self
            owners_in_shell = point_owner[list(shell_idx)]
            owners_in_shell = owners_in_shell[owners_in_shell != i]
            
            if len(owners_in_shell) == 0:
                continue

            if membership == "fraction":
                # Count how many points each neighbor has in shell
                unique_owners, point_counts = np.unique(owners_in_shell, return_counts=True)
                # Weight = points_in_shell / 3
                weights = point_counts / n_pts_per_bac
                counts[t] = np.sum(weights)
            else:  # "any"
                # Count unique neighbors
                counts[t] = len(np.unique(owners_in_shell))

        mean_neighbors = np.mean(counts)
        shell_area = np.pi * (r_out**2 - r_in**2)
        
        if shell_area > 0:
            g_vals[k] = mean_neighbors / (rho * shell_area)

    # Mask small-r bins
    if r_min_px is not None:
        g_vals[r_centers_px < r_min_px] = np.nan

    # Convert to microns
    r_um = r_centers_px * pixel_size

    meta = {
        "N": N,
        "rho": rho,
        "area_px": area_px,
        "dr_um": dr_um,
        "r_max_um": r_max_um,
        "r_min_um": r_min_um,
        "n_effective": n_centers_used,
        "edge_mode": edge_mode,
        "membership": membership,
    }

    return r_um, g_vals, meta


# Alias for backward compatibility
compute_rdf_threepoint = compute_body_rdf
