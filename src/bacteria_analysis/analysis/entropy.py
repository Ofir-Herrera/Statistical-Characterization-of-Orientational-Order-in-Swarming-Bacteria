"""
Entropy Estimation for Active Matter Systems.

This module computes the excess entropy from spatial and orientational
correlation functions, following Sorkin et al. (2023).

The total excess entropy is decomposed into three contributions:

    h_cross = h_ex[M] - h_ex[S] - h_ex[D²]

where:
    h_ex[S]   -- positional contribution (from S(q))
    h_ex[D²]  -- orientational contribution (from D²(q))
    h_cross   -- cross-coupling between positions and orientations

Mathematical Definitions
------------------------
Positional entropy (scalar per q):
    h_ex[S] = (1 / 2N) Σ_{q≠0} [ ln S(q) + 1 - S(q) ]

Orientational entropy (2×2 matrix per q):
    h_ex[D²] = (1 / 2N) Σ_{q≠0} [ ln det D²(q) + 2 - tr D²(q) ]

Cross-correlation entropy (via 3×3 mixed matrix M):
    h_ex[M] = (1 / 2N) Σ_{q≠0} [ ln det M(q) + 3 - tr M(q) ]
    h_cross  = h_ex[M] - h_ex[S] - h_ex[D²]

where the 3×3 matrix M(q) is:
    M(q) = (1/N) [[|ρ|²,        Re[ρ* f̃₁], Re[ρ* f̃₂]],
                   [Re[ρ* f̃₁], |f̃₁|²,      Re[f̃₁ f̃₂*]],
                   [Re[ρ* f̃₂], Re[f̃₁ f̃₂*], |f̃₂|²     ]]

Reference State
---------------
Each functional yields zero for the uncorrelated reference state:
    S(q) = 1       →  ln(1) + 1 - 1 = 0
    D²(q) = I₂     →  ln(1) + 2 - 2 = 0
    M(q)  = I₃     →  ln(1) + 3 - 3 = 0

Physical Interpretation
-----------------------
More negative entropy = more ordered / structured system.
The decomposition separates:
  - h_ex[S]:  ordering in POSITIONS (clustering, excluded volume)
  - h_ex[D²]: ordering in ORIENTATIONS (nematic alignment)
  - h_cross:  coupling between position and orientation order

References
----------
Sorkin, B., Be'er, A., Diamant, H., & Ariel, G. (2023).
Detecting and characterizing phase transitions in active matter using entropy.
Soft Matter, 19, 5118–5126.

Sorkin, B., Ricouvier, J., Diamant, H., & Ariel, G. (2023).
Resolving entropy contributions in nonequilibrium transitions.
Physical Review E, 107, 014138.
"""
from __future__ import annotations

from typing import Any
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bacteria_analysis.config import PIXEL_SIZE_UM
from .orientation_tensor import _build_q_grid, _nematic_amplitudes


# =============================================================================
# Result container
# =============================================================================

@dataclass
class EntropyResult:
    """
    Entropy decomposition for a single image or ensemble.

    Attributes
    ----------
    h_ex_S : float
        Positional excess entropy from S(q).
    h_ex_D2 : float
        Orientational excess entropy from D²(q).
    h_ex_M : float
        Total excess entropy from the mixed matrix M(q).
    h_cross : float
        Cross-correlation entropy: h_ex_M - h_ex_S - h_ex_D2.
    N : int
        Number of particles used.
    n_q_vectors : int
        Number of q-vectors summed over.
    """
    h_ex_S: float
    h_ex_D2: float
    h_ex_M: float
    h_cross: float
    N: int
    n_q_vectors: int


# =============================================================================
# Internal entropy functionals
# =============================================================================

def _h_scalar(S: np.ndarray, N: int) -> float:
    """
    Positional entropy: (1/2N) Σ_q [ ln S(q) + 1 - S(q) ].

    Parameters
    ----------
    S : np.ndarray
        Shape (M,), S(q) values for all q-vectors. Must be > 0.
    N : int
        Number of particles.

    Returns
    -------
    float
        h_ex[S] ≤ 0.
    """
    valid = S > 0
    terms = np.where(valid, np.log(np.where(valid, S, 1.0)) + 1.0 - S, 0.0)
    return float(terms.sum()) / (2.0 * N)


def _h_matrix_2x2(D2: np.ndarray, N: int) -> float:
    """
    Orientational entropy: (1/2N) Σ_q [ ln det D²(q) + 2 - tr D²(q) ].

    Parameters
    ----------
    D2 : np.ndarray
        Shape (M, 2, 2), D²(q) matrices.
    N : int
        Number of particles.

    Returns
    -------
    float
        h_ex[D²] ≤ 0.
    """
    det = D2[:, 0, 0] * D2[:, 1, 1] - D2[:, 0, 1] * D2[:, 1, 0]
    tr = D2[:, 0, 0] + D2[:, 1, 1]
    valid = det > 0
    terms = np.where(valid, np.log(np.where(valid, det, 1.0)) + 2.0 - tr, 0.0)
    return float(terms.sum()) / (2.0 * N)


def _h_matrix_3x3(M: np.ndarray, N: int) -> float:
    """
    Total entropy from 3×3 mixed matrix: (1/2N) Σ_q [ ln det M(q) + 3 - tr M(q) ].

    Parameters
    ----------
    M : np.ndarray
        Shape (M, 3, 3), mixed correlation matrices.
    N : int
        Number of particles.

    Returns
    -------
    float
        h_ex[M] ≤ 0.
    """
    det = np.linalg.det(M)          # (M,)
    tr = np.trace(M, axis1=1, axis2=2)  # (M,)
    valid = det > 0
    terms = np.where(valid, np.log(np.where(valid, det, 1.0)) + 3.0 - tr, 0.0)
    return float(terms.sum()) / (2.0 * N)


# =============================================================================
# Core single-image computation
# =============================================================================

def compute_entropy_single(
    df: pd.DataFrame,
    image_shape: tuple[int, int],
    *,
    q_max_um: float = 1.0,
    pixel_size: float = PIXEL_SIZE_UM,
    eps: float = 1e-10,
) -> EntropyResult:
    """
    Compute the full entropy decomposition for a single image.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain:
        - 'centroid-0' (y) and 'centroid-1' (x) in pixels
        - 'orientation' in radians
    image_shape : tuple[int, int]
        Image dimensions (height, width) in pixels.
    q_max_um : float
        Maximum wavenumber in 1/μm. Controls the length-scale cutoff.
        Larger q_max captures finer structure but increases computation.
    pixel_size : float
        Microns per pixel.
    eps : float
        Numerical floor for S(q) and D²(q) diagonal entries.

    Returns
    -------
    EntropyResult
        Dataclass with h_ex_S, h_ex_D2, h_ex_M, h_cross, N, n_q_vectors.

    Raises
    ------
    ValueError
        If required columns are missing or fewer than 2 particles.

    Examples
    --------
    >>> result = compute_entropy_single(df, (1024, 1024))
    >>> print(f"h_ex[S]  = {result.h_ex_S:.4f}")
    >>> print(f"h_ex[D²] = {result.h_ex_D2:.4f}")
    >>> print(f"h_cross  = {result.h_cross:.4f}")
    """
    required = {"centroid-0", "centroid-1", "orientation"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required}")

    H, W = image_shape[:2]
    N = len(df)
    if N < 2:
        raise ValueError("Need at least 2 particles.")

    # Extract positions (x, y) and orientations
    positions = np.column_stack([
        df["centroid-1"].to_numpy(dtype=float),  # x
        df["centroid-0"].to_numpy(dtype=float),  # y
    ])
    orientations = df["orientation"].to_numpy(dtype=float)

    # Build q-grid in pixel units (sum over all q-vectors, not radially averaged)
    q_max_px = q_max_um * pixel_size
    q_vecs = _build_q_grid(float(W), float(H), q_max_px)
    M_q = len(q_vecs)

    if M_q == 0:
        raise ValueError("No valid q-vectors. Increase q_max_um.")

    # -------------------------------------------------------------------------
    # Fourier amplitudes (vectorized over all q-vectors at once)
    # phase[m, j] = q_m · r_j  →  shape (M_q, N)
    # -------------------------------------------------------------------------
    phase = q_vecs @ positions.T          # (M_q, N)
    exp_iqr = np.exp(1j * phase)          # (M_q, N)

    # Density amplitude: ρ(q) = Σ_j exp(i q·r_j)
    rho_q = exp_iqr.sum(axis=1)           # (M_q,)

    # Nematic tensor amplitudes: f̃_α(q) = Σ_j d²_α exp(i q·r_j)
    d1 = np.sqrt(2.0) * np.cos(2.0 * orientations)  # (N,)
    d2 = np.sqrt(2.0) * np.sin(2.0 * orientations)  # (N,)
    f1_q = (exp_iqr * d1).sum(axis=1)    # (M_q,)
    f2_q = (exp_iqr * d2).sum(axis=1)    # (M_q,)

    # -------------------------------------------------------------------------
    # S(q) = |ρ(q)|² / N
    # -------------------------------------------------------------------------
    S_q = (np.abs(rho_q) ** 2 / N).clip(eps)

    # -------------------------------------------------------------------------
    # D²(q) -- 2×2 symmetric matrix per q-vector
    # D²_αβ(q) = Re[ f̃_α(q) · f̃*_β(q) ] / N
    # -------------------------------------------------------------------------
    D2_q = np.zeros((M_q, 2, 2), dtype=float)
    D2_q[:, 0, 0] = np.clip(np.real(f1_q * f1_q.conj()) / N, eps, None)
    D2_q[:, 1, 1] = np.clip(np.real(f2_q * f2_q.conj()) / N, eps, None)
    D2_q[:, 0, 1] = np.real(f1_q * f2_q.conj()) / N
    D2_q[:, 1, 0] = D2_q[:, 0, 1]   # symmetric

    # -------------------------------------------------------------------------
    # M(q) -- 3×3 mixed matrix per q-vector
    # Block structure: [[S, C^T], [C, D²]]
    # where C = cross-correlations between density and orientation
    # -------------------------------------------------------------------------
    M_q_mat = np.zeros((M_q, 3, 3), dtype=float)

    # Positional block (1×1)
    M_q_mat[:, 0, 0] = S_q

    # Orientational block (2×2) = D²
    M_q_mat[:, 1:, 1:] = D2_q

    # Cross-correlation block
    M_q_mat[:, 0, 1] = np.real(rho_q.conj() * f1_q) / N
    M_q_mat[:, 0, 2] = np.real(rho_q.conj() * f2_q) / N
    M_q_mat[:, 1, 0] = M_q_mat[:, 0, 1]   # symmetric
    M_q_mat[:, 2, 0] = M_q_mat[:, 0, 2]   # symmetric

    # -------------------------------------------------------------------------
    # Entropy functionals
    # -------------------------------------------------------------------------
    h_S  = _h_scalar(S_q, N)
    h_D2 = _h_matrix_2x2(D2_q, N)
    h_M  = _h_matrix_3x3(M_q_mat, N)
    h_cross = h_M - h_S - h_D2

    return EntropyResult(
        h_ex_S=h_S,
        h_ex_D2=h_D2,
        h_ex_M=h_M,
        h_cross=h_cross,
        N=N,
        n_q_vectors=M_q,
    )


# =============================================================================
# Batch computation
# =============================================================================

def compute_entropy_batch(
    dataframes: list[pd.DataFrame],
    image_shapes: list[tuple[int, int]],
    **kwargs,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """
    Compute entropy decomposition for multiple images.

    Computes h_ex[S], h_ex[D²], h_cross per image, then returns
    mean ± standard error across images.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
    image_shapes : list of tuple
    **kwargs
        Passed to compute_entropy_single (e.g., q_max_um, pixel_size).

    Returns
    -------
    means : dict
        Mean values of h_ex_S, h_ex_D2, h_ex_M, h_cross.
    errors : dict
        Standard error (SE) of each quantity.
    meta : dict
        n_images, individual results list, etc.

    Examples
    --------
    >>> means, errors, meta = compute_entropy_batch(dfs, shapes, q_max_um=1.0)
    >>> print(f"h_ex[S]  = {means['h_ex_S']:.4f} ± {errors['h_ex_S']:.4f}")
    >>> print(f"h_ex[D²] = {means['h_ex_D2']:.4f} ± {errors['h_ex_D2']:.4f}")
    >>> print(f"h_cross  = {means['h_cross']:.4f} ± {errors['h_cross']:.4f}")
    """
    results: list[EntropyResult] = []

    for i, (df, shape) in enumerate(zip(dataframes, image_shapes)):
        try:
            res = compute_entropy_single(df, shape, **kwargs)
            results.append(res)
        except (ValueError, np.linalg.LinAlgError):
            continue

    if not results:
        raise ValueError("No valid entropy results computed.")

    keys = ["h_ex_S", "h_ex_D2", "h_ex_M", "h_cross"]
    arrays = {k: np.array([getattr(r, k) for r in results]) for k in keys}

    n = len(results)
    means = {k: float(arrays[k].mean()) for k in keys}
    errors = {k: float(arrays[k].std(ddof=1) / np.sqrt(n)) for k in keys}

    meta = {
        "n_images": n,
        "individual_results": results,
        "all_values": arrays,
    }

    return means, errors, meta


# =============================================================================
# Density scan  (main analysis function)
# =============================================================================

def compute_entropy_vs_density(
    dataframes: list[pd.DataFrame],
    image_shapes: list[tuple[int, int]],
    *,
    density_bins: int = 3,
    q_max_um: float = 1.0,
    pixel_size: float = PIXEL_SIZE_UM,
) -> dict[str, Any]:
    """
    Compute entropy decomposition as a function of bacterial density.

    Stratifies images into density groups (by bacteria count) and
    computes mean entropy for each group. Used to detect phase transitions.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
    image_shapes : list of tuple
    density_bins : int
        Number of density groups (default: 3 → Low / Mid / High).
    q_max_um : float
        Maximum wavenumber in 1/μm.
    pixel_size : float
        Microns per pixel.

    Returns
    -------
    dict with keys:
        'density_groups'  : list of str labels (e.g., ['Low', 'Mid', 'High'])
        'mean_N'          : mean bacteria count per group
        'h_ex_S'          : dict with 'mean' and 'se' arrays (length = density_bins)
        'h_ex_D2'         : dict with 'mean' and 'se' arrays
        'h_cross'         : dict with 'mean' and 'se' arrays

    Examples
    --------
    >>> result = compute_entropy_vs_density(dfs, shapes, density_bins=3)
    >>> for label, h in zip(result['density_groups'], result['h_ex_S']['mean']):
    ...     print(f"{label}: h_ex[S] = {h:.4f}")
    """
    # Get bacteria counts for stratification
    counts = np.array([len(df) for df in dataframes])
    bin_edges = np.percentile(
        counts,
        np.linspace(0, 100, density_bins + 1)
    )
    bin_edges[0] -= 1  # include minimum

    labels = ["Low", "Mid", "High"] if density_bins == 3 else [
        f"Bin{i+1}" for i in range(density_bins)
    ]

    output: dict[str, Any] = {
        "density_groups": labels,
        "mean_N": [],
        "h_ex_S": {"mean": [], "se": []},
        "h_ex_D2": {"mean": [], "se": []},
        "h_cross": {"mean": [], "se": []},
    }

    for i in range(density_bins):
        mask = (counts > bin_edges[i]) & (counts <= bin_edges[i + 1])
        idx = np.where(mask)[0]

        if len(idx) == 0:
            for key in ["h_ex_S", "h_ex_D2", "h_cross"]:
                output[key]["mean"].append(np.nan)
                output[key]["se"].append(np.nan)
            output["mean_N"].append(np.nan)
            continue

        sub_dfs = [dataframes[j] for j in idx]
        sub_shapes = [image_shapes[j] for j in idx]

        means, errors, _ = compute_entropy_batch(
            sub_dfs, sub_shapes,
            q_max_um=q_max_um,
            pixel_size=pixel_size,
        )

        output["mean_N"].append(float(counts[idx].mean()))
        for key in ["h_ex_S", "h_ex_D2", "h_cross"]:
            output[key]["mean"].append(means[key])
            output[key]["se"].append(errors[key])

    # Convert lists to arrays
    output["mean_N"] = np.array(output["mean_N"])
    for key in ["h_ex_S", "h_ex_D2", "h_cross"]:
        output[key]["mean"] = np.array(output[key]["mean"])
        output[key]["se"] = np.array(output[key]["se"])

    return output