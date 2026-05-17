"""
Structure Factor S(q) computation.

This module computes the static structure factor for 2D point patterns
(bacterial centroids) following Sorkin et al. (PRE 2023).

Mathematical Definition
-----------------------
    S(q) = (1/N) |Σ_j exp(i q · r_j)|²

For a Poisson process (random uncorrelated positions), S(q) = 1 for all q ≠ 0.

References
----------
Sorkin, B., Ricouvier, J., Diamant, H., & Ariel, G. (2023).
Resolving entropy contributions in nonequilibrium transitions.
Physical Review E, 107, 014138.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from bacteria_analysis.config import PIXEL_SIZE_UM


@dataclass
class StructureFactorResult:
    """
    Result container for Structure Factor computation.

    Attributes
    ----------
    q : np.ndarray
        Wavenumber magnitudes |q| in units of 1/μm.
    S : np.ndarray
        Radially averaged structure factor S(q).
    S_std : np.ndarray
        Standard deviation from radial averaging.
    n_modes : np.ndarray
        Number of q-modes contributing to each bin.
    """
    q: np.ndarray
    S: np.ndarray
    S_std: np.ndarray
    n_modes: np.ndarray


def compute_structure_factor_2d(
        positions: np.ndarray,
        box_size: tuple[float, float],
        q_max: float | None = None,
        n_q_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the 2D structure factor S(q) from particle positions.

    Uses the formula from Sorkin et al. (PRE 2023):
        S(q) = (1/N) |Σ_j exp(i q · r_j)|²

    Parameters
    ----------
    positions : np.ndarray
        Particle positions as (N, 2) array in pixels.
    box_size : tuple[float, float]
        Box dimensions (Lx, Ly) in pixels.
    q_max : float, optional
        Maximum wavenumber. Default: π / 5 (in 1/px units).
    n_q_bins : int
        Number of radial bins for averaging.

    Returns
    -------
    q_bins : np.ndarray
        Wavenumber bin centers.
    S_q : np.ndarray
        Radially averaged S(q).
    S_std : np.ndarray
        Standard deviation in each bin.
    n_modes : np.ndarray
        Number of q-modes per bin.
    """
    N = len(positions)
    Lx, Ly = box_size

    if N < 2:
        raise ValueError("Need at least 2 particles to compute S(q).")

    # Fundamental wavenumbers (smallest q allowed by box size)
    dqx = 2.0 * np.pi / Lx
    dqy = 2.0 * np.pi / Ly

    if q_max is None:
        # Default: sample up to reasonable wavenumber
        q_max = np.pi / 5.0  # corresponds to wavelength of 10 pixels

    # Generate q-vectors on a grid
    # Use integer multiples of the fundamental wavenumbers
    nx_max = int(q_max / dqx) + 1
    ny_max = int(q_max / dqy) + 1

    # Create all q-vectors
    qx_list = []
    qy_list = []

    for nx in range(-nx_max, nx_max + 1):
        for ny in range(-ny_max, ny_max + 1):
            if nx == 0 and ny == 0:
                continue  # Skip q = 0

            qx = nx * dqx
            qy = ny * dqy
            q_mag = np.sqrt(qx ** 2 + qy ** 2)

            if q_mag <= q_max:
                qx_list.append(qx)
                qy_list.append(qy)

    qx_arr = np.array(qx_list)
    qy_arr = np.array(qy_list)
    q_mag_arr = np.sqrt(qx_arr ** 2 + qy_arr ** 2)

    if len(q_mag_arr) == 0:
        raise ValueError("No valid q-vectors. Increase q_max or check box_size.")

    # Compute S(q) for each q-vector using the formula:
    # S(q) = (1/N) |Σ_j exp(i q · r_j)|²

    x = positions[:, 0]
    y = positions[:, 1]

    S_vals = np.zeros(len(qx_arr))

    for i in range(len(qx_arr)):
        qx = qx_arr[i]
        qy = qy_arr[i]

        # Phase factor: q · r_j = qx * x_j + qy * y_j
        phase = qx * x + qy * y

        # Complex sum: ρ(q) = Σ_j exp(i q · r_j)
        rho_q = np.sum(np.exp(1j * phase))

        # S(q) = |ρ(q)|² / N
        S_vals[i] = np.abs(rho_q) ** 2 / N

    # Radial binning (average over all q with same |q|)
    q_edges = np.linspace(0, q_max, n_q_bins + 1)
    q_centers = 0.5 * (q_edges[:-1] + q_edges[1:])

    S_binned = np.zeros(n_q_bins)
    S_std = np.zeros(n_q_bins)
    n_modes = np.zeros(n_q_bins, dtype=int)

    for i in range(n_q_bins):
        mask = (q_mag_arr >= q_edges[i]) & (q_mag_arr < q_edges[i + 1])
        n_modes[i] = mask.sum()

        if n_modes[i] > 0:
            S_binned[i] = np.mean(S_vals[mask])
            S_std[i] = np.std(S_vals[mask], ddof=1) if n_modes[i] > 1 else 0.0
        else:
            S_binned[i] = np.nan
            S_std[i] = np.nan

    return q_centers, S_binned, S_std, n_modes


def compute_structure_factor(
        df: pd.DataFrame,
        image_shape: tuple[int, int],
        *,
        q_max_um: float | None = None,
        n_q_bins: int = 10,
        pixel_size: float = PIXEL_SIZE_UM,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute the structure factor S(q) for bacterial centroids.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'centroid-0' (y) and 'centroid-1' (x) in pixels.
    image_shape : tuple[int, int]
        Image dimensions as (height, width) in pixels.
    q_max_um : float, optional
        Maximum wavenumber in 1/μm. Default: 1.0 (wavelength = 2π μm).
    n_q_bins : int
        Number of radial bins.
    pixel_size : float
        Conversion factor from pixels to μm.

    Returns
    -------
    q_um : np.ndarray
        Wavenumber bin centers in 1/μm.
    S_q : np.ndarray
        Structure factor values.
    meta : dict
        Metadata including n_particles, S_std, n_modes, etc.
    """
    H, W = image_shape[:2]

    # Validate input
    required = {"centroid-0", "centroid-1"}
    if not required.issubset(df.columns):
        raise ValueError(
            "DataFrame must contain 'centroid-0' (y) and 'centroid-1' (x) columns."
        )

    # Extract centroids as (x, y)
    positions = np.column_stack([
        df["centroid-1"].to_numpy(),  # x
        df["centroid-0"].to_numpy(),  # y
    ])
    N = len(positions)

    if N < 2:
        raise ValueError("Need at least 2 particles to compute S(q).")

    # Default q_max
    if q_max_um is None:
        q_max_um = 1.0  # 1/μm, corresponds to wavelength of 2π μm ≈ 6.3 μm

    # Convert q_max from 1/μm to 1/px
    q_max_px = q_max_um * pixel_size

    # Compute S(q) in pixel units
    q_px, S_q, S_std, n_modes = compute_structure_factor_2d(
        positions, (W, H), q_max=q_max_px, n_q_bins=n_q_bins
    )

    # Convert q from 1/px to 1/μm
    q_um = q_px / pixel_size

    meta = {
        "n_particles": N,
        "S_std": S_std,
        "n_modes": n_modes,
        "q_max_um": q_max_um,
        "n_q_bins": n_q_bins,
        "pixel_size": pixel_size,
        "image_shape": image_shape,
    }

    return q_um, S_q, meta


def compute_structure_factor_batch(
        dataframes: list[pd.DataFrame],
        image_shapes: list[tuple[int, int]],
        **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute S(q) for multiple images and return mean ± std.

    Parameters
    ----------
    dataframes : list of pd.DataFrame
        Regionprops tables for each image.
    image_shapes : list of tuple
        Image shapes (H, W) for each image.
    **kwargs
        Additional arguments passed to compute_structure_factor.

    Returns
    -------
    q : np.ndarray
        Wavenumber bin centers (1/μm).
    S_mean : np.ndarray
        Mean S(q).
    S_std : np.ndarray
        Standard deviation of S(q).
    meta : dict
        Aggregated metadata.
    """
    all_S = []
    q_ref = None

    for df, shape in zip(dataframes, image_shapes):
        try:
            q, S, _ = compute_structure_factor(df, shape, **kwargs)
            if q_ref is None:
                q_ref = q
            if len(S) == len(q_ref):
                all_S.append(S)
        except ValueError:
            continue

    if not all_S:
        raise ValueError("No valid S(q) curves computed.")

    S_stack = np.vstack(all_S)
    S_mean = np.nanmean(S_stack, axis=0)
    S_std = np.nanstd(S_stack, axis=0, ddof=1)

    meta = {
        "n_images": len(all_S),
        "S_sem": S_std / np.sqrt(len(all_S)),
    }

    return q_ref, S_mean, S_std, meta


# =============================================================================
# Validation Functions (similar to validation.py)
# =============================================================================

def generate_poisson_positions(
        n_particles: int,
        image_size: tuple[int, int],
        seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate random (Poisson) particle positions as DataFrame.

    Parameters
    ----------
    n_particles : int
        Number of particles.
    image_size : tuple[int, int]
        Image dimensions (H, W) in pixels.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with centroid-0 and centroid-1 columns.
    """
    rng = np.random.default_rng(seed)
    H, W = image_size

    rows = rng.uniform(0, H, n_particles)
    cols = rng.uniform(0, W, n_particles)

    return pd.DataFrame({
        "centroid-0": rows,
        "centroid-1": cols,
    })


def run_structure_factor_validation(
        *,
        n_images: int = 100,
        n_particles: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        q_max_um: float = 1.0,
        n_q_bins: int = 40,
        pixel_size: float = PIXEL_SIZE_UM,
        verbose: bool = True,
) -> dict:
    """
    Validate S(q) on synthetic Poisson data.

    For uniformly random positions, S(q) should ≈ 1.0 for all q ≠ 0.

    Parameters
    ----------
    n_images : int
        Number of synthetic images.
    n_particles : int
        Particles per image.
    image_size : tuple
        Image dimensions (H, W) in pixels.
    q_max_um : float
        Maximum wavenumber in 1/μm.
    n_q_bins : int
        Number of q bins.
    pixel_size : float
        Microns per pixel.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Results containing q, S_mean, S_std, S_all, etc.
    """
    if verbose:
        print(f"S(q) Validation on Poisson Data")
        print(f"  Images: {n_images}, Particles/image: {n_particles}")
        print(f"  Image size: {image_size}")
        print(f"  q_max: {q_max_um} 1/μm")
        print()

    all_S = []
    q_ref = None

    for i in range(n_images):
        df = generate_poisson_positions(
            n_particles=n_particles,
            image_size=image_size,
            seed=i * 1000,
        )

        try:
            q, S, _ = compute_structure_factor(
                df, image_size,
                q_max_um=q_max_um,
                n_q_bins=n_q_bins,
                pixel_size=pixel_size,
            )

            if q_ref is None:
                q_ref = q

            if len(S) == len(q_ref):
                all_S.append(S)

        except Exception as e:
            if verbose and i == 0:
                print(f"  Warning: {e}")

        if verbose and (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{n_images} images...")

    if not all_S:
        raise ValueError("No valid S(q) curves computed.")

    S_stack = np.vstack(all_S)
    S_mean = np.nanmean(S_stack, axis=0)
    S_std = np.nanstd(S_stack, axis=0, ddof=1)
    S_se = S_std / np.sqrt(len(all_S))

    if verbose:
        # Check convergence to 1.0
        mean_S = np.nanmean(S_mean)
        print(f"\n  Mean S(q) = {mean_S:.4f} (expected: 1.0)")
        print()

    return {
        "q_um": q_ref,
        "S_mean": S_mean,
        "S_std": S_std,
        "S_se": S_se,
        "S_all": S_stack,
        "n_images": len(all_S),
        "params": {
            "n_images": n_images,
            "n_particles": n_particles,
            "image_size": image_size,
            "q_max_um": q_max_um,
        }
    }


def plot_structure_factor_validation(
        results: dict,
        *,
        title: str | None = None,
        figsize: tuple[float, float] = (10, 6),
        save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot S(q) validation results.

    Parameters
    ----------
    results : dict
        Output from run_structure_factor_validation().
    title : str, optional
        Custom title.
    figsize : tuple
        Figure size.
    save_path : str or Path, optional
        If provided, save figure.

    Returns
    -------
    plt.Figure
    """
    q = results["q_um"]
    S_mean = results["S_mean"]
    S_se = results["S_se"]
    params = results["params"]

    fig, ax = plt.subplots(figsize=figsize)

    # Plot S(q) with error band
    ax.plot(q, S_mean, color="#2563eb", linewidth=2, label="S(q) - Poisson data")
    ax.fill_between(q, S_mean - S_se, S_mean + S_se, color="#2563eb", alpha=0.3)

    # Reference line at 1.0
    ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=2,
               label="Random expectation (S=1)")

    ax.set_xlabel("q [1/μm]", fontsize=12)
    ax.set_ylabel("S(q)", fontsize=12)

    if title is None:
        title = (
            f"Structure Factor Validation: Poisson Data\n"
            f"N={params['n_particles']} particles × {params['n_images']} images"
        )
    ax.set_title(title, fontsize=13)

    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.5, 1.5)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_structure_factor_comparison(
        q_poisson: np.ndarray,
        S_poisson: np.ndarray,
        S_poisson_se: np.ndarray,
        q_exp: np.ndarray,
        S_exp: np.ndarray,
        S_exp_se: np.ndarray,
        *,
        exp_label: str = "Experimental",
        title: str | None = None,
        figsize: tuple[float, float] = (10, 6),
        save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot S(q) comparison between Poisson and experimental data.

    Parameters
    ----------
    q_poisson, S_poisson, S_poisson_se : np.ndarray
        Poisson (random) data results.
    q_exp, S_exp, S_exp_se : np.ndarray
        Experimental data results.
    exp_label : str
        Label for experimental data.
    title : str, optional
        Custom title.
    figsize : tuple
        Figure size.
    save_path : str or Path, optional
        If provided, save figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Poisson data
    ax.plot(q_poisson, S_poisson, color="#16a34a", linewidth=2, label="Poisson (random)")
    ax.fill_between(q_poisson, S_poisson - S_poisson_se, S_poisson + S_poisson_se,
                    color="#16a34a", alpha=0.2)

    # Experimental data
    ax.plot(q_exp, S_exp, color="#2563eb", linewidth=2, label=exp_label)
    ax.fill_between(q_exp, S_exp - S_exp_se, S_exp + S_exp_se,
                    color="#2563eb", alpha=0.2)

    # Reference line
    ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.5,
               label="S = 1 (no correlations)", alpha=0.7)

    ax.set_xlabel("q [1/μm]", fontsize=12)
    ax.set_ylabel("S(q)", fontsize=12)

    if title is None:
        title = "Structure Factor S(q): Poisson vs Experimental"
    ax.set_title(title, fontsize=13)

    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return fig