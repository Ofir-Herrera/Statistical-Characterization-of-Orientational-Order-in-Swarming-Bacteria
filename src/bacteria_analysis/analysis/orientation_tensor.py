"""
Orientational Correlation Matrix D²(q) for nematic particles.

For rod-shaped bacteria with nematic symmetry (head-tail invariance),
the orientation of particle j is described by the second-order tensor:

    d²_1(û) = √2 · cos(2θ)
    d²_2(û) = √2 · sin(2θ)

The √2 normalization ensures that for uniformly random orientations:

    ⟨d²_α d²_β⟩ = δ_αβ   →   D²_random = I₂

which is required for the entropy functional to yield zero for an
uncorrelated reference state.

The orientational correlation matrix at wavevector q is the 2×2 matrix:

    D²_αβ(q) = (1/N) Re[ f̃_α(q) · f̃*_β(q) ]

where:
    f̃_α(q) = Σ_j d²_α(û_j) exp(i q · r_j)

Interpretation
--------------
- D²(q) = I:   Random orientations (no orientational correlations at scale 2π/q)
- det D²(q) > 1: Orientational ordering at scale 2π/q
- det D²(q) < 1: Orientational anti-correlations

References
----------
Sorkin, B., Be'er, A., Diamant, H., & Ariel, G. (2023).
Detecting and characterizing phase transitions in active matter using entropy.
Soft Matter, 19, 5118–5126.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bacteria_analysis.config import PIXEL_SIZE_UM


# =============================================================================
# Internal helpers
# =============================================================================

def _build_q_grid(Lx: float, Ly: float, q_max: float) -> np.ndarray:
    """
    Build all q-vectors commensurate with the box, excluding q = 0.

    Parameters
    ----------
    Lx, Ly : float
        Box dimensions in pixels.
    q_max : float
        Maximum wavenumber in 1/pixels.

    Returns
    -------
    q_vecs : np.ndarray
        Shape (M, 2) array of (qx, qy) vectors.
    """
    dqx = 2.0 * np.pi / Lx
    dqy = 2.0 * np.pi / Ly

    nx_max = int(q_max / dqx) + 1
    ny_max = int(q_max / dqy) + 1

    nx = np.arange(-nx_max, nx_max + 1)
    ny = np.arange(-ny_max, ny_max + 1)
    NX, NY = np.meshgrid(nx, ny, indexing="ij")

    qx = NX.ravel() * dqx
    qy = NY.ravel() * dqy
    q_mag = np.hypot(qx, qy)

    mask = (q_mag > 0) & (q_mag <= q_max)
    return np.column_stack([qx[mask], qy[mask]])


def _nematic_amplitudes(
    positions: np.ndarray,
    orientations: np.ndarray,
    q_vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute orientation Fourier amplitudes f̃_α(q) for all q-vectors.

    Uses the normalized second-order nematic tensor:
        d²_1(û) = √2 cos(2θ),   d²_2(û) = √2 sin(2θ)

    The √2 factor ensures D²(q) → I for uncorrelated orientations.

    Parameters
    ----------
    positions : np.ndarray
        Shape (N, 2), particle positions (x, y) in pixels.
    orientations : np.ndarray
        Shape (N,), orientation angles in radians.
    q_vecs : np.ndarray
        Shape (M, 2), q-vectors in 1/pixels.

    Returns
    -------
    f1_q : np.ndarray
        Shape (M,), complex amplitudes for cos(2θ) component.
    f2_q : np.ndarray
        Shape (M,), complex amplitudes for sin(2θ) component.
    """
    # phase[m, j] = q_m · r_j  →  shape (M, N)
    phase = q_vecs @ positions.T
    exp_iqr = np.exp(1j * phase)  # (M, N)

    # Normalized nematic tensor components
    d1 = np.sqrt(2.0) * np.cos(2.0 * orientations)  # (N,)
    d2 = np.sqrt(2.0) * np.sin(2.0 * orientations)  # (N,)

    # f̃_α(q) = Σ_j d²_α(û_j) exp(i q · r_j)
    f1_q = (exp_iqr * d1).sum(axis=1)  # (M,)
    f2_q = (exp_iqr * d2).sum(axis=1)  # (M,)

    return f1_q, f2_q


# =============================================================================
# Public API
# =============================================================================

def compute_D2_matrix(
    df: pd.DataFrame,
    image_shape: tuple[int, int],
    *,
    q_max_um: float = 1.0,
    n_q_bins: int = 40,
    pixel_size: float = PIXEL_SIZE_UM,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute the radially averaged orientational correlation matrix D²(q).

    For each radial q-bin, D²(q) is averaged over all q-vectors with
    similar magnitude, yielding a 2×2 matrix per bin.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain:
        - 'centroid-0' (y) and 'centroid-1' (x) in pixels
        - 'orientation' in radians
    image_shape : tuple[int, int]
        Image dimensions (height, width) in pixels.
    q_max_um : float
        Maximum wavenumber in 1/μm.
    n_q_bins : int
        Number of radial bins for averaging.
    pixel_size : float
        Microns per pixel.
    eps : float
        Small value to clip near-zero diagonal entries.

    Returns
    -------
    q_um : np.ndarray
        Shape (n_q_bins,), wavenumber bin centers in 1/μm.
    D2_binned : np.ndarray
        Shape (n_q_bins, 2, 2), averaged D²(q) matrices.
    meta : dict
        Metadata including N, n_q_vectors, q_max_um, etc.

    Raises
    ------
    ValueError
        If required columns are missing or fewer than 2 particles.

    Examples
    --------
    >>> q, D2, meta = compute_D2_matrix(df, (1024, 1024))
    >>> # D2[k] is a 2×2 matrix for wavenumber q[k]
    >>> # D2 ≈ I means random orientations at that scale
    >>> # det(D2) > 1 means orientational ordering
    """
    required = {"centroid-0", "centroid-1", "orientation"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required}")

    H, W = image_shape[:2]
    N = len(df)
    if N < 2:
        raise ValueError("Need at least 2 particles.")

    positions = np.column_stack([
        df["centroid-1"].to_numpy(dtype=float),  # x
        df["centroid-0"].to_numpy(dtype=float),  # y
    ])
    orientations = df["orientation"].to_numpy(dtype=float)

    # Build q-grid in pixel units
    q_max_px = q_max_um * pixel_size
    q_vecs = _build_q_grid(float(W), float(H), q_max_px)
    q_mag = np.hypot(q_vecs[:, 0], q_vecs[:, 1])
    M = len(q_vecs)

    if M == 0:
        raise ValueError("No valid q-vectors found. Increase q_max_um.")

    # Compute amplitudes
    f1_q, f2_q = _nematic_amplitudes(positions, orientations, q_vecs)

    # D²_αβ(q) = Re[ f̃_α(q) f̃*_β(q) ] / N
    D2_11 = np.real(f1_q * f1_q.conj()) / N   # |f1|² / N
    D2_22 = np.real(f2_q * f2_q.conj()) / N   # |f2|² / N
    D2_12 = np.real(f1_q * f2_q.conj()) / N   # Re[f1 f2*] / N

    # Clip diagonal to avoid numerical issues
    D2_11 = np.clip(D2_11, eps, None)
    D2_22 = np.clip(D2_22, eps, None)

    # Radial binning
    q_edges = np.linspace(0.0, q_max_px, n_q_bins + 1)
    q_centers_px = 0.5 * (q_edges[:-1] + q_edges[1:])
    q_um = q_centers_px / pixel_size

    D2_binned = np.zeros((n_q_bins, 2, 2))
    n_modes = np.zeros(n_q_bins, dtype=int)

    for k in range(n_q_bins):
        mask = (q_mag >= q_edges[k]) & (q_mag < q_edges[k + 1])
        n_modes[k] = mask.sum()
        if n_modes[k] > 0:
            D2_binned[k, 0, 0] = np.mean(D2_11[mask])
            D2_binned[k, 1, 1] = np.mean(D2_22[mask])
            D2_binned[k, 0, 1] = np.mean(D2_12[mask])
            D2_binned[k, 1, 0] = D2_binned[k, 0, 1]  # symmetric
        else:
            D2_binned[k] = np.nan

    meta = {
        "N": N,
        "n_q_vectors": M,
        "n_modes": n_modes,
        "q_max_um": q_max_um,
        "n_q_bins": n_q_bins,
        "pixel_size": pixel_size,
        "image_shape": image_shape,
    }

    return q_um, D2_binned, meta


def compute_D2_batch(
    dataframes: list[pd.DataFrame],
    image_shapes: list[tuple[int, int]],
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute D²(q) for multiple images and return mean ± std.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
    image_shapes : list of tuple
    **kwargs
        Passed to compute_D2_matrix.

    Returns
    -------
    q_um : np.ndarray
        Wavenumber bin centers (1/μm).
    D2_mean : np.ndarray
        Shape (n_q_bins, 2, 2), mean D²(q).
    D2_std : np.ndarray
        Shape (n_q_bins, 2, 2), std of D²(q).
    meta : dict
    """
    all_D2 = []
    q_ref = None

    for df, shape in zip(dataframes, image_shapes):
        try:
            q, D2, _ = compute_D2_matrix(df, shape, **kwargs)
            if q_ref is None:
                q_ref = q
            if D2.shape[0] == len(q_ref):
                all_D2.append(D2)
        except ValueError:
            continue

    if not all_D2:
        raise ValueError("No valid D²(q) computed.")

    D2_stack = np.stack(all_D2, axis=0)  # (n_images, n_bins, 2, 2)
    D2_mean = np.nanmean(D2_stack, axis=0)
    D2_std = np.nanstd(D2_stack, axis=0, ddof=1)

    meta = {
        "n_images": len(all_D2),
        "D2_sem": D2_std / np.sqrt(len(all_D2)),
    }

    return q_ref, D2_mean, D2_std, meta