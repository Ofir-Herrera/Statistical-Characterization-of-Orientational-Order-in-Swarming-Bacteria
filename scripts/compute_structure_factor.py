# #!/usr/bin/env python
# """
# Compute Structure Factor S(q) for synthetic (Poisson) and experimental data.
#
# This script validates S(q) on random data (should give S(q) ≈ 1) and then
# computes S(q) for experimental bacterial data.
#
# Creates:
# 1. S(q) validation plot for Poisson data
# 2. S(q) comparison plot: Poisson vs Experimental
# 3. CSV with numerical results
#
# Usage:
#     # Run on a specific dataset:
#     python scripts/compute_structure_factor.py --set_name ccw4
#
#     # With custom parameters:
#     python scripts/compute_structure_factor.py --set_name ccw4 --q_max_um 1.5 --n_images_validation 200
#
#     # Validation only (no experimental data):
#     python scripts/compute_structure_factor.py --validate_only
# """
# from __future__ import annotations
#
# import argparse
# from pathlib import Path
# import sys
# from typing import List, Dict
#
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
#
# # Add src to path
# ROOT = Path(__file__).resolve().parents[1]
# SRC = ROOT / "src"
# if str(SRC) not in sys.path:
#     sys.path.insert(0, str(SRC))
#
# from bacteria_analysis.config import DATA_DIR, PIXEL_SIZE_UM
# from bacteria_analysis.io import load_regionprops, get_image_shape, list_regionprops_files
#
# # Import from structure_factor module (will be in src/bacteria_analysis/analysis/)
# # For now, import from local file
# sys.path.insert(0, str(ROOT / "scripts"))
#
#
# # =============================================================================
# # Structure Factor Functions (copied from structure_factor.py for standalone use)
# # =============================================================================
#
# def compute_structure_factor_2d(
#         positions: np.ndarray,
#         box_size: tuple[float, float],
#         q_max: float | None = None,
#         n_q_bins: int = 100,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#     """
#     Compute the 2D structure factor S(q) from particle positions.
#
#     Uses the formula from Sorkin et al. (PRE 2023):
#         S(q) = (1/N) |Σ_j exp(i q · r_j)|²
#     """
#     N = len(positions)
#     Lx, Ly = box_size
#
#     if N < 2:
#         raise ValueError("Need at least 2 particles to compute S(q).")
#
#     # Fundamental wavenumbers
#     dqx = 2.0 * np.pi / Lx
#     dqy = 2.0 * np.pi / Ly
#
#     if q_max is None:
#         q_max = np.pi / 5.0
#
#     # Generate q-vectors on a grid
#     nx_max = int(q_max / dqx) + 1
#     ny_max = int(q_max / dqy) + 1
#
#     qx_list = []
#     qy_list = []
#
#     for nx in range(-nx_max, nx_max + 1):
#         for ny in range(-ny_max, ny_max + 1):
#             if nx == 0 and ny == 0:
#                 continue
#
#             qx = nx * dqx
#             qy = ny * dqy
#             q_mag = np.sqrt(qx ** 2 + qy ** 2)
#
#             if q_mag <= q_max:
#                 qx_list.append(qx)
#                 qy_list.append(qy)
#
#     qx_arr = np.array(qx_list)
#     qy_arr = np.array(qy_list)
#     q_mag_arr = np.sqrt(qx_arr ** 2 + qy_arr ** 2)
#
#     if len(q_mag_arr) == 0:
#         raise ValueError("No valid q-vectors.")
#
#     # Compute S(q)
#     x = positions[:, 0]
#     y = positions[:, 1]
#
#     S_vals = np.zeros(len(qx_arr))
#
#     for i in range(len(qx_arr)):
#         phase = qx_arr[i] * x + qy_arr[i] * y
#         rho_q = np.sum(np.exp(1j * phase))
#         S_vals[i] = np.abs(rho_q) ** 2 / N
#
#     # Radial binning
#     q_edges = np.linspace(0, q_max, n_q_bins + 1)
#     q_centers = 0.5 * (q_edges[:-1] + q_edges[1:])
#
#     S_binned = np.zeros(n_q_bins)
#     S_std = np.zeros(n_q_bins)
#     n_modes = np.zeros(n_q_bins, dtype=int)
#
#     for i in range(n_q_bins):
#         mask = (q_mag_arr >= q_edges[i]) & (q_mag_arr < q_edges[i + 1])
#         n_modes[i] = mask.sum()
#
#         if n_modes[i] > 0:
#             S_binned[i] = np.mean(S_vals[mask])
#             S_std[i] = np.std(S_vals[mask], ddof=1) if n_modes[i] > 1 else 0.0
#         else:
#             S_binned[i] = np.nan
#             S_std[i] = np.nan
#
#     return q_centers, S_binned, S_std, n_modes
#
#
# def compute_structure_factor(
#         df: pd.DataFrame,
#         image_shape: tuple[int, int],
#         *,
#         q_max_um: float = 1.0,
#         n_q_bins: int = 100,
#         pixel_size: float = PIXEL_SIZE_UM,
# ) -> tuple[np.ndarray, np.ndarray, dict]:
#     """Compute S(q) for bacterial centroids."""
#     H, W = image_shape[:2]
#
#     positions = np.column_stack([
#         df["centroid-1"].to_numpy(),
#         df["centroid-0"].to_numpy(),
#     ])
#     N = len(positions)
#
#     if N < 2:
#         raise ValueError("Need at least 2 particles.")
#
#     q_max_px = q_max_um * pixel_size
#
#     q_px, S_q, S_std, n_modes = compute_structure_factor_2d(
#         positions, (W, H), q_max=q_max_px, n_q_bins=n_q_bins
#     )
#
#     q_um = q_px / pixel_size
#
#     meta = {"n_particles": N, "S_std": S_std, "n_modes": n_modes}
#     return q_um, S_q, meta
#
#
# def generate_poisson_positions(n_particles: int, image_size: tuple[int, int], seed: int = None) -> pd.DataFrame:
#     """Generate random particle positions."""
#     rng = np.random.default_rng(seed)
#     H, W = image_size
#     return pd.DataFrame({
#         "centroid-0": rng.uniform(0, H, n_particles),
#         "centroid-1": rng.uniform(0, W, n_particles),
#     })
#
#
# # =============================================================================
# # Plotting
# # =============================================================================
#
# FIGURE_SIZE = (10, 6)
# DPI = 150
#
#
# # def plot_structure_factor_comparison(
# #         results_poisson: dict,
# #         results_exp: dict | None,
# #         set_name: str,
# #         save_path: Path,
# # ) -> None:
# #     """Plot S(q) comparison between Poisson and experimental data."""
# #     fig, ax = plt.subplots(figsize=FIGURE_SIZE)
# #
# #     # Poisson data
# #     q_p = results_poisson["q_um"]
# #     S_p = results_poisson["S_mean"]
# #     S_p_se = results_poisson["S_se"]
# #     n_p = results_poisson["n_images"]
# #
# #     ax.plot(q_p, S_p, color="#16a34a", linewidth=2, label=f"Poisson (n={n_p})")
# #     ax.fill_between(q_p, S_p - S_p_se, S_p + S_p_se, color="#16a34a", alpha=0.2)
# #
# #     # Experimental data
# #     if results_exp is not None:
# #         q_e = results_exp["q_um"]
# #         S_e = results_exp["S_mean"]
# #         S_e_se = results_exp["S_se"]
# #         n_e = results_exp["n_images"]
# #
# #         ax.plot(q_e, S_e, color="#2563eb", linewidth=2, label=f"Experimental (n={n_e})")
# #         ax.fill_between(q_e, S_e - S_e_se, S_e + S_e_se, color="#2563eb", alpha=0.2)
# #
# #     # Reference line
# #     ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.5,
# #                label="S = 1 (no correlations)")
# #
# #     ax.set_xlabel("q [1/μm]", fontsize=12)
# #     ax.set_ylabel("S(q)", fontsize=12)
# #     ax.set_title(f"Structure Factor S(q)\nDataset: {set_name}", fontsize=13)
# #     ax.legend(loc="best", fontsize=10)
# #     ax.grid(True, alpha=0.3)
# #
# #     fig.tight_layout()
# #     fig.savefig(save_path, dpi=DPI)
# #     plt.close(fig)
# #     print(f"  Saved: {save_path.name}")
#
#
# # =============================================================================
# # Main
# # =============================================================================
#
# def plot_structure_factor_comparison(
#         results_poisson: dict,
#         results_exp: dict | None,
#         set_name: str,
#         save_path: Path,
# ) -> None:
#     """Plot S(q) comparison between Poisson and experimental data."""
#     fig, ax = plt.subplots(figsize=FIGURE_SIZE)
#
#     # Poisson data
#     q_p = results_poisson["q_um"]
#     S_p = results_poisson["S_mean"]
#     S_p_se = results_poisson["S_se"]
#     n_p = results_poisson["n_images"]
#
#     # --- שינוי כאן: מסננים את ערכי ה-NaN מהפואסון ---
#     valid_p = ~np.isnan(S_p)
#
#     ax.plot(q_p[valid_p], S_p[valid_p], color="#16a34a", linewidth=2, label=f"Poisson (n={n_p})")
#     ax.fill_between(q_p[valid_p],
#                     (S_p - S_p_se)[valid_p],
#                     (S_p + S_p_se)[valid_p],
#                     color="#16a34a", alpha=0.2)
#
#     # Experimental data
#     if results_exp is not None:
#         q_e = results_exp["q_um"]
#         S_e = results_exp["S_mean"]
#         S_e_se = results_exp["S_se"]
#         n_e = results_exp["n_images"]
#
#         # --- שינוי כאן: מסננים את ערכי ה-NaN מהניסוי ---
#         valid_e = ~np.isnan(S_e)
#
#         ax.plot(q_e[valid_e], S_e[valid_e], color="#2563eb", linewidth=2, label=f"Experimental (n={n_e})")
#         ax.fill_between(q_e[valid_e],
#                         (S_e - S_e_se)[valid_e],
#                         (S_e + S_e_se)[valid_e],
#                         color="#2563eb", alpha=0.2)
#
#     # Reference line
#     ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.5,
#                label="S = 1 (no correlations)")
#
#     ax.set_xlabel("q [1/μm]", fontsize=12)
#     ax.set_ylabel("S(q)", fontsize=12)
#     ax.set_title(f"Structure Factor S(q)\nDataset: {set_name}", fontsize=13)
#     ax.legend(loc="best", fontsize=10)
#     ax.grid(True, alpha=0.3)
#
#     fig.tight_layout()
#     fig.savefig(save_path, dpi=DPI)
#     plt.close(fig)
#     print(f"  Saved: {save_path.name}")
#
# def run_poisson_validation(
#         n_images: int,
#         n_particles: int,
#         image_size: tuple[int, int],
#         q_max_um: float,
#         n_q_bins: int,
#         verbose: bool = True,
# ) -> dict:
#     """Run S(q) validation on Poisson data."""
#     if verbose:
#         print(f"Running Poisson validation...")
#         print(f"  Images: {n_images}, Particles/image: {n_particles}")
#
#     all_S = []
#     q_ref = None
#
#     for i in range(n_images):
#         df = generate_poisson_positions(n_particles, image_size, seed=i * 1000)
#
#         try:
#             q, S, _ = compute_structure_factor(
#                 df, image_size,
#                 q_max_um=q_max_um,
#                 n_q_bins=n_q_bins,
#             )
#
#             if q_ref is None:
#                 q_ref = q
#
#             if len(S) == len(q_ref):
#                 all_S.append(S)
#         except Exception:
#             continue
#
#         if verbose and (i + 1) % 50 == 0:
#             print(f"    Processed {i + 1}/{n_images}...")
#
#     S_stack = np.vstack(all_S)
#     S_mean = np.nanmean(S_stack, axis=0)
#     S_std = np.nanstd(S_stack, axis=0, ddof=1)
#     S_se = S_std / np.sqrt(len(all_S))
#
#     if verbose:
#         mean_S = np.nanmean(S_mean)
#         print(f"  Mean S(q) = {mean_S:.4f} (expected: 1.0)")
#
#     return {
#         "q_um": q_ref,
#         "S_mean": S_mean,
#         "S_std": S_std,
#         "S_se": S_se,
#         "n_images": len(all_S),
#     }
#
#
# def run_experimental(
#         set_name: str,
#         q_max_um: float,
#         n_q_bins: int,
#         max_images: int | None = None,
#         verbose: bool = True,
# ) -> dict:
#     """Compute S(q) for experimental data."""
#     raw_dir = DATA_DIR / "raw" / set_name
#     props_dir = DATA_DIR / "features" / set_name
#
#     if not props_dir.exists():
#         raise FileNotFoundError(f"Features directory not found: {props_dir}")
#
#     props_files = list(list_regionprops_files(props_dir))
#     if max_images:
#         props_files = props_files[:max_images]
#
#     if verbose:
#         print(f"Computing S(q) for experimental data: {set_name}")
#         print(f"  Found {len(props_files)} images")
#
#     all_S = []
#     q_ref = None
#
#     for i, csv_path in enumerate(props_files):
#         stem = csv_path.stem.replace("_props", "")
#
#         # Find raw image for shape
#         raw_path = None
#         for ext in [".tif", ".tiff", ".png"]:
#             candidate = raw_dir / f"{stem}{ext}"
#             if candidate.exists():
#                 raw_path = candidate
#                 break
#
#         if raw_path is None:
#             continue
#
#         try:
#             df = load_regionprops(csv_path)
#             if len(df) < 10:
#                 continue
#
#             shape = get_image_shape(raw_path)
#
#             q, S, _ = compute_structure_factor(
#                 df, shape,
#                 q_max_um=q_max_um,
#                 n_q_bins=n_q_bins,
#             )
#
#             if q_ref is None:
#                 q_ref = q
#
#             if len(S) == len(q_ref):
#                 all_S.append(S)
#
#         except Exception:
#             continue
#
#         if verbose and (i + 1) % 100 == 0:
#             print(f"    Processed {i + 1}/{len(props_files)}...")
#
#     if not all_S:
#         raise ValueError("No valid S(q) curves computed.")
#
#     S_stack = np.vstack(all_S)
#     S_mean = np.nanmean(S_stack, axis=0)
#     S_std = np.nanstd(S_stack, axis=0, ddof=1)
#     S_se = S_std / np.sqrt(len(all_S))
#
#     if verbose:
#         mean_S = np.nanmean(S_mean)
#         print(f"  Mean S(q) = {mean_S:.4f}")
#         print(f"  Valid images: {len(all_S)}")
#
#     return {
#         "q_um": q_ref,
#         "S_mean": S_mean,
#         "S_std": S_std,
#         "S_se": S_se,
#         "n_images": len(all_S),
#     }
#
#
# def main():
#     parser = argparse.ArgumentParser(description="Compute Structure Factor S(q)")
#
#     parser.add_argument("--set_name", type=str, default=None,
#                         help="Dataset name (folder under data/raw/)")
#     parser.add_argument("--q_max_um", type=float, default=1.0,
#                         help="Maximum wavenumber [1/μm] (default: 1.0)")
#     parser.add_argument("--n_q_bins", type=int, default=40,
#                         help="Number of q bins (default: 40)")
#     parser.add_argument("--n_images_validation", type=int, default=100,
#                         help="Number of synthetic images for validation (default: 100)")
#     parser.add_argument("--n_particles_validation", type=int, default=200,
#                         help="Particles per synthetic image (default: 200)")
#     parser.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024],
#                         help="Synthetic image size [H W] (default: 1024 1024)")
#     parser.add_argument("--output_dir", type=Path, default=None,
#                         help="Output directory")
#     parser.add_argument("--max_images", type=int, default=None,
#                         help="Limit experimental images (for testing)")
#     parser.add_argument("--validate_only", action="store_true",
#                         help="Run validation only, no experimental data")
#
#     args = parser.parse_args()
#
#     # Output directory
#     if args.output_dir:
#         output_dir = args.output_dir
#     elif args.set_name:
#         output_dir = DATA_DIR / "structure_factor" / args.set_name
#     else:
#         output_dir = DATA_DIR / "structure_factor" / "validation"
#
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     print("=" * 60)
#     print("Structure Factor S(q) Analysis")
#     print("=" * 60)
#     print(f"q_max: {args.q_max_um} 1/μm")
#     print(f"Output: {output_dir}")
#     print()
#
#     # ==========================================================================
#     # Step 1: Poisson Validation
#     # ==========================================================================
#     print("Step 1: Poisson Validation")
#     print("-" * 40)
#
#     results_poisson = run_poisson_validation(
#         n_images=args.n_images_validation,
#         n_particles=args.n_particles_validation,
#         image_size=tuple(args.image_size),
#         q_max_um=args.q_max_um,
#         n_q_bins=args.n_q_bins,
#         verbose=True,
#     )
#     print()
#
#     # ==========================================================================
#     # Step 2: Experimental Data (if requested)
#     # ==========================================================================
#     results_exp = None
#
#     if not args.validate_only and args.set_name:
#         print("Step 2: Experimental Data")
#         print("-" * 40)
#
#         try:
#             results_exp = run_experimental(
#                 set_name=args.set_name,
#                 q_max_um=args.q_max_um,
#                 n_q_bins=args.n_q_bins,
#                 max_images=args.max_images,
#                 verbose=True,
#             )
#         except FileNotFoundError as e:
#             print(f"  Warning: {e}")
#             print("  Skipping experimental data.")
#         print()
#
#     # ==========================================================================
#     # Step 3: Save Results
#     # ==========================================================================
#     print("Step 3: Saving Results")
#     print("-" * 40)
#
#     # Plot
#     set_label = args.set_name if args.set_name else "Validation"
#     plot_structure_factor_comparison(
#         results_poisson,
#         results_exp,
#         set_label,
#         output_dir / "structure_factor_comparison.png",
#     )
#
#     # CSV - Poisson
#     csv_poisson = pd.DataFrame({
#         "q_um": results_poisson["q_um"],
#         "S_mean": results_poisson["S_mean"],
#         "S_std": results_poisson["S_std"],
#         "S_se": results_poisson["S_se"],
#     })
#     csv_poisson.to_csv(output_dir / "structure_factor_poisson.csv", index=False)
#     print(f"  Saved: structure_factor_poisson.csv")
#
#     # CSV - Experimental
#     if results_exp is not None:
#         csv_exp = pd.DataFrame({
#             "q_um": results_exp["q_um"],
#             "S_mean": results_exp["S_mean"],
#             "S_std": results_exp["S_std"],
#             "S_se": results_exp["S_se"],
#         })
#         csv_exp.to_csv(output_dir / "structure_factor_experimental.csv", index=False)
#         print(f"  Saved: structure_factor_experimental.csv")
#
#     print()
#     print("=" * 60)
#     print(f"Done! Results saved to: {output_dir}")
#     print("=" * 60)
#
#
# if __name__ == "__main__":
#     main()

# !/usr/bin/env python
"""
Compute Structure Factor S(q) for synthetic and experimental data.

This script validates S(q) on:
1. Poisson (random) data → S(q) ≈ 1
2. Clustered data → S(q) > 1 at low q
3. Repulsive (excluded volume) data → S(q) < 1 at high q
4. Experimental bacterial data

Usage:
    # Full validation with all synthetic patterns:
    python scripts/compute_structure_factor.py --validate_only

    # Run on experimental dataset:
    python scripts/compute_structure_factor.py --set_name ccw4

    # Custom parameters:
    python scripts/compute_structure_factor.py --set_name ccw4 --q_max_um 1.5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bacteria_analysis.config import DATA_DIR, PIXEL_SIZE_UM
from bacteria_analysis.io import load_regionprops, get_image_shape, list_regionprops_files


# =============================================================================
# FONT SETTINGS - שנה כאן את הגדלים!
# =============================================================================

FONT_SETTINGS = {
    'font.size': 20,           # ברירת מחדל לכל הטקסט
    'axes.titlesize': 30,      # כותרת הגרף
    'axes.labelsize': 30,      # תוויות הצירים (x, y labels)
    'xtick.labelsize': 14,     # מספרים על ציר x
    'ytick.labelsize': 14,     # מספרים על ציר y
    'legend.fontsize': 14,     # גודל טקסט ב-legend (קטן יותר כי יש יותר טקסט)
    'figure.titlesize': 30,    # כותרת ראשית (suptitle)
}

plt.rcParams.update(FONT_SETTINGS)


# =============================================================================
# Plotting Style
# =============================================================================

FIGURE_SIZE = (10, 7)
DPI = 150

COLORS = {
    "poisson": "#16a34a",      # Green
    "clustered": "#dc2626",    # Red
    "repulsive": "#7c3aed",    # Purple
    "lattice": "#f97316",      # Orange
    "experimental": "#2563eb", # Blue
}


# =============================================================================
# Structure Factor Core Functions
# =============================================================================

def compute_structure_factor_2d(
        positions: np.ndarray,
        box_size: tuple[float, float],
        q_max: float | None = None,
        n_q_bins: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the 2D structure factor S(q) from particle positions.

    Uses the formula from Sorkin et al. (PRE 2023):
        S(q) = (1/N) |Σ_j exp(i q · r_j)|²
    """
    N = len(positions)
    Lx, Ly = box_size

    if N < 2:
        raise ValueError("Need at least 2 particles to compute S(q).")

    # Fundamental wavenumbers (quantization from finite box)
    dqx = 2.0 * np.pi / Lx
    dqy = 2.0 * np.pi / Ly

    if q_max is None:
        q_max = np.pi / 5.0

    # Generate q-vectors on a discrete grid
    nx_max = int(q_max / dqx) + 1
    ny_max = int(q_max / dqy) + 1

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
        raise ValueError("No valid q-vectors.")

    # Compute S(q) for each q-vector
    x = positions[:, 0]
    y = positions[:, 1]

    S_vals = np.zeros(len(qx_arr))

    for i in range(len(qx_arr)):
        # Phase: φ_j = q · r_j
        phase = qx_arr[i] * x + qy_arr[i] * y
        # Complex sum: ρ(q) = Σ_j exp(iφ_j)
        rho_q = np.sum(np.exp(1j * phase))
        # Structure factor: S(q) = |ρ(q)|² / N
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
        q_max_um: float = 1.0,
        n_q_bins: int = 100,
        pixel_size: float = PIXEL_SIZE_UM,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute S(q) for bacterial centroids."""
    H, W = image_shape[:2]

    positions = np.column_stack([
        df["centroid-1"].to_numpy(),
        df["centroid-0"].to_numpy(),
    ])
    N = len(positions)

    if N < 2:
        raise ValueError("Need at least 2 particles.")

    q_max_px = q_max_um * pixel_size

    q_px, S_q, S_std, n_modes = compute_structure_factor_2d(
        positions, (W, H), q_max=q_max_px, n_q_bins=n_q_bins
    )

    q_um = q_px / pixel_size

    meta = {"n_particles": N, "S_std": S_std, "n_modes": n_modes}
    return q_um, S_q, meta


# =============================================================================
# Synthetic Data Generators
# =============================================================================

def generate_poisson_positions(
        n_particles: int,
        image_size: tuple[int, int],
        seed: int = None
) -> pd.DataFrame:
    """
    Generate RANDOM (Poisson) particle positions.

    Expected result: S(q) ≈ 1 for all q

    Physics: No correlations between particles.
    """
    rng = np.random.default_rng(seed)
    H, W = image_size
    return pd.DataFrame({
        "centroid-0": rng.uniform(0, H, n_particles),
        "centroid-1": rng.uniform(0, W, n_particles),
    })


def generate_clustered_positions(
        n_particles: int,
        image_size: tuple[int, int],
        n_clusters: int = 10,
        cluster_std: float = 30.0,
        seed: int = None
) -> pd.DataFrame:
    """
    Generate CLUSTERED particle positions.

    Expected result: S(q) > 1 at low q (large scales)

    Physics: Particles tend to be found near each other in groups.
    """
    rng = np.random.default_rng(seed)
    H, W = image_size

    # Step 1: Generate random cluster centers
    cluster_centers_x = rng.uniform(cluster_std, W - cluster_std, n_clusters)
    cluster_centers_y = rng.uniform(cluster_std, H - cluster_std, n_clusters)

    # Step 2: Assign each particle to a random cluster
    cluster_assignments = rng.integers(0, n_clusters, n_particles)

    # Step 3: Place particles around their cluster center
    particles_x = np.zeros(n_particles)
    particles_y = np.zeros(n_particles)

    for i in range(n_particles):
        cluster_idx = cluster_assignments[i]

        # Gaussian offset from cluster center
        particles_x[i] = cluster_centers_x[cluster_idx] + rng.normal(0, cluster_std)
        particles_y[i] = cluster_centers_y[cluster_idx] + rng.normal(0, cluster_std)

    # Wrap particles to stay inside image (periodic boundary)
    particles_x = np.mod(particles_x, W)
    particles_y = np.mod(particles_y, H)

    return pd.DataFrame({
        "centroid-0": particles_y,
        "centroid-1": particles_x,
    })


def generate_repulsive_positions(
        n_particles: int,
        image_size: tuple[int, int],
        min_distance: float = 20.0,
        max_attempts: int = 1000,
        seed: int = None
) -> pd.DataFrame:
    """
    Generate REPULSIVE (excluded volume) particle positions.

    Expected result: S(q) < 1 at high q (small scales)

    Physics: Particles cannot overlap - there's a minimum distance between them.
    """
    rng = np.random.default_rng(seed)
    H, W = image_size

    particles_x = []
    particles_y = []

    for i in range(n_particles):
        placed = False

        for attempt in range(max_attempts):
            # Try random position
            new_x = rng.uniform(0, W)
            new_y = rng.uniform(0, H)

            # Check distance to all existing particles
            if len(particles_x) == 0:
                placed = True
                break

            distances = np.sqrt(
                (np.array(particles_x) - new_x) ** 2 +
                (np.array(particles_y) - new_y) ** 2
            )

            if np.all(distances >= min_distance):
                placed = True
                break

        # Add particle (even if not perfectly placed after max_attempts)
        particles_x.append(new_x)
        particles_y.append(new_y)

    return pd.DataFrame({
        "centroid-0": np.array(particles_y),
        "centroid-1": np.array(particles_x),
    })


def generate_regular_lattice_positions(
        n_particles: int,
        image_size: tuple[int, int],
        noise_std: float = 5.0,
        seed: int = None
) -> pd.DataFrame:
    """
    Generate particles on a REGULAR LATTICE with small noise.

    Expected result: S(q) has peaks at specific q values (lattice spacing)

    Physics: Like atoms in a crystal - periodic arrangement.
    """
    rng = np.random.default_rng(seed)
    H, W = image_size

    # Calculate grid dimensions
    aspect_ratio = W / H
    n_rows = int(np.sqrt(n_particles / aspect_ratio))
    n_cols = int(n_particles / n_rows)

    # Grid spacing
    dx = W / (n_cols + 1)
    dy = H / (n_rows + 1)

    particles_x = []
    particles_y = []

    for i in range(n_rows):
        for j in range(n_cols):
            # Base position on grid
            x = (j + 1) * dx
            y = (i + 1) * dy

            # Add noise
            x += rng.normal(0, noise_std)
            y += rng.normal(0, noise_std)

            # Keep inside image
            x = np.clip(x, 0, W)
            y = np.clip(y, 0, H)

            particles_x.append(x)
            particles_y.append(y)

    return pd.DataFrame({
        "centroid-0": np.array(particles_y),
        "centroid-1": np.array(particles_x),
    })


# =============================================================================
# Validation Functions
# =============================================================================

def run_synthetic_validation(
        generator_func,
        generator_name: str,
        n_images: int,
        n_particles: int,
        image_size: tuple[int, int],
        q_max_um: float,
        n_q_bins: int,
        verbose: bool = True,
        **generator_kwargs
) -> dict:
    """Run S(q) validation on synthetic data from any generator."""
    if verbose:
        print(f"  Running {generator_name} validation...")
        print(f"    Images: {n_images}, Particles/image: {n_particles}")

    all_S = []
    q_ref = None

    for i in range(n_images):
        df = generator_func(
            n_particles=n_particles,
            image_size=image_size,
            seed=i * 1000,
            **generator_kwargs
        )

        try:
            q, S, _ = compute_structure_factor(
                df, image_size,
                q_max_um=q_max_um,
                n_q_bins=n_q_bins,
            )

            if q_ref is None:
                q_ref = q

            if len(S) == len(q_ref):
                all_S.append(S)
        except Exception:
            continue

        if verbose and (i + 1) % 50 == 0:
            print(f"      Processed {i + 1}/{n_images}...")

    S_stack = np.vstack(all_S)
    S_mean = np.nanmean(S_stack, axis=0)
    S_std = np.nanstd(S_stack, axis=0, ddof=1)
    S_se = S_std / np.sqrt(len(all_S))

    if verbose:
        # Report statistics
        valid_mask = ~np.isnan(S_mean)
        mean_S = np.nanmean(S_mean)
        min_S = np.nanmin(S_mean[valid_mask]) if valid_mask.any() else np.nan
        max_S = np.nanmax(S_mean[valid_mask]) if valid_mask.any() else np.nan
        print(f"    Mean S(q) = {mean_S:.3f}, Range: [{min_S:.3f}, {max_S:.3f}]")

    return {
        "q_um": q_ref,
        "S_mean": S_mean,
        "S_std": S_std,
        "S_se": S_se,
        "n_images": len(all_S),
        "name": generator_name,
    }


def run_all_synthetic_validations(
        n_images: int = 100,
        n_particles: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        q_max_um: float = 1.0,
        n_q_bins: int = 40,
        verbose: bool = True,
) -> dict:
    """Run validation on all synthetic data types."""

    results = {}

    # 1. Poisson (random)
    results["poisson"] = run_synthetic_validation(
        generate_poisson_positions,
        "Poisson (Random)",
        n_images, n_particles, image_size, q_max_um, n_q_bins, verbose
    )

    # 2. Clustered
    results["clustered"] = run_synthetic_validation(
        generate_clustered_positions,
        "Clustered",
        n_images, n_particles, image_size, q_max_um, n_q_bins, verbose,
        n_clusters=8, cluster_std=40.0
    )

    # 3. Repulsive
    results["repulsive"] = run_synthetic_validation(
        generate_repulsive_positions,
        "Repulsive (Excluded Volume)",
        n_images, n_particles, image_size, q_max_um, n_q_bins, verbose,
        min_distance=25.0
    )

    # 4. Regular lattice (optional - shows peaks)
    results["lattice"] = run_synthetic_validation(
        generate_regular_lattice_positions,
        "Regular Lattice",
        n_images, n_particles, image_size, q_max_um, n_q_bins, verbose,
        noise_std=5.0
    )

    return results


# =============================================================================
# Experimental Data
# =============================================================================

def run_experimental(
        set_name: str,
        q_max_um: float,
        n_q_bins: int,
        max_images: int | None = None,
        verbose: bool = True,
) -> dict:
    """Compute S(q) for experimental data."""
    raw_dir = DATA_DIR / "raw" / set_name
    props_dir = DATA_DIR / "features" / set_name

    if not props_dir.exists():
        raise FileNotFoundError(f"Features directory not found: {props_dir}")

    props_files = list(list_regionprops_files(props_dir))
    if max_images:
        props_files = props_files[:max_images]

    if verbose:
        print(f"Computing S(q) for experimental data: {set_name}")
        print(f"  Found {len(props_files)} images")

    all_S = []
    q_ref = None

    for i, csv_path in enumerate(props_files):
        stem = csv_path.stem.replace("_props", "")

        raw_path = None
        for ext in [".tif", ".tiff", ".png"]:
            candidate = raw_dir / f"{stem}{ext}"
            if candidate.exists():
                raw_path = candidate
                break

        if raw_path is None:
            continue

        try:
            df = load_regionprops(csv_path)
            if len(df) < 10:
                continue

            shape = get_image_shape(raw_path)

            q, S, _ = compute_structure_factor(
                df, shape,
                q_max_um=q_max_um,
                n_q_bins=n_q_bins,
            )

            if q_ref is None:
                q_ref = q

            if len(S) == len(q_ref):
                all_S.append(S)

        except Exception:
            continue

        if verbose and (i + 1) % 100 == 0:
            print(f"    Processed {i + 1}/{len(props_files)}...")

    if not all_S:
        raise ValueError("No valid S(q) curves computed.")

    S_stack = np.vstack(all_S)
    S_mean = np.nanmean(S_stack, axis=0)
    S_std = np.nanstd(S_stack, axis=0, ddof=1)
    S_se = S_std / np.sqrt(len(all_S))

    if verbose:
        mean_S = np.nanmean(S_mean)
        print(f"  Mean S(q) = {mean_S:.4f}")
        print(f"  Valid images: {len(all_S)}")

    return {
        "q_um": q_ref,
        "S_mean": S_mean,
        "S_std": S_std,
        "S_se": S_se,
        "n_images": len(all_S),
        "name": f"Experimental ({set_name})",
    }


# =============================================================================
# Helper Functions
# =============================================================================

def get_se_range_str(S_se: np.ndarray) -> str:
    """Get SE range as a formatted string."""
    valid_se = S_se[~np.isnan(S_se)]
    if len(valid_se) == 0:
        return "SE: N/A"
    min_se = np.min(valid_se)
    max_se = np.max(valid_se)
    return f"SE: [{min_se:.3f}, {max_se:.3f}]"


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_synthetic_comparison(
        results: dict,
        save_path: Path,
        title: str = "Structure Factor S(q): Synthetic Data Validation"
) -> None:
    """Plot S(q) comparison for all synthetic data types."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    for key, res in results.items():
        q = res["q_um"]
        S = res["S_mean"]
        S_se = res["S_se"]
        n = res["n_images"]
        name = res["name"]
        color = COLORS.get(key, "#666666")

        # Filter NaN
        valid = ~np.isnan(S)

        # Create label with SE range
        se_range = get_se_range_str(S_se)
        label = f"{name} (n={n}, {se_range})"

        ax.plot(q[valid], S[valid], color=color, linewidth=2.5, label=label)
        ax.fill_between(q[valid], (S - S_se)[valid], (S + S_se)[valid],
                        color=color, alpha=0.2)

    # Reference line
    ax.axhline(1.0, color="#000000", linestyle="--", linewidth=2,
               label="S = 1 (random)", alpha=0.5)

    ax.set_xlabel(r"$q$ [1/μm]")
    ax.set_ylabel(r"$S(q)$")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_with_experimental(
        synthetic_results: dict,
        experimental_results: dict | None,
        save_path: Path,
        title: str = "Structure Factor S(q): Validation and Experimental"
) -> None:
    """Plot synthetic validation + experimental data."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    # Plot Poisson as reference
    if "poisson" in synthetic_results:
        res = synthetic_results["poisson"]
        q, S, S_se = res["q_um"], res["S_mean"], res["S_se"]
        valid = ~np.isnan(S)

        se_range = get_se_range_str(S_se)
        label = f"Poisson (n={res['n_images']}, {se_range})"

        ax.plot(q[valid], S[valid], color=COLORS["poisson"], linewidth=2.5, label=label)
        ax.fill_between(q[valid], (S - S_se)[valid], (S + S_se)[valid],
                        color=COLORS["poisson"], alpha=0.2)

    # Plot experimental
    if experimental_results is not None:
        q = experimental_results["q_um"]
        S = experimental_results["S_mean"]
        S_se = experimental_results["S_se"]
        n = experimental_results["n_images"]
        valid = ~np.isnan(S)

        se_range = get_se_range_str(S_se)
        label = f"Experimental (n={n}, {se_range})"

        ax.plot(q[valid], S[valid], color=COLORS["experimental"], linewidth=2.5, label=label)
        ax.fill_between(q[valid], (S - S_se)[valid], (S + S_se)[valid],
                        color=COLORS["experimental"], alpha=0.2)

    # Reference line
    ax.axhline(1.0, color="#dc2626", linestyle="--", linewidth=2,
               label="S = 1 (no correlations)", alpha=0.7)

    ax.set_xlabel(r"$q$ [1/μm]")
    ax.set_ylabel(r"$S(q)$")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path.name}")


def plot_synthetic_examples(
        image_size: tuple[int, int] = (512, 512),
        n_particles: int = 150,
        save_path: Path = None,
) -> None:
    """Plot visual examples of the different synthetic data types."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    generators = [
        (generate_poisson_positions, "Poisson (Random)\nExpected: S(q) ≈ 1", {}),
        (generate_clustered_positions, "Clustered\nExpected: S(q) > 1 at low q",
         {"n_clusters": 6, "cluster_std": 30}),
        (generate_repulsive_positions, "Repulsive (Excluded Volume)\nExpected: S(q) < 1 at high q",
         {"min_distance": 25}),
        (generate_regular_lattice_positions, "Regular Lattice\nExpected: S(q) peaks",
         {"noise_std": 3}),
    ]

    for ax, (gen_func, title, kwargs) in zip(axes.flat, generators):
        df = gen_func(n_particles=n_particles, image_size=image_size, seed=42, **kwargs)

        ax.scatter(df["centroid-1"], df["centroid-0"], s=25, alpha=0.7, c="blue")
        ax.set_xlim(0, image_size[1])
        ax.set_ylim(image_size[0], 0)  # Invert y
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")

    fig.suptitle(f"Synthetic Data Examples (N={n_particles} particles)", fontweight='bold')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {save_path.name}")

    return fig


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Compute Structure Factor S(q)")

    parser.add_argument("--set_name", type=str, default=None,
                        help="Dataset name (folder under data/raw/)")
    parser.add_argument("--q_max_um", type=float, default=1.0,
                        help="Maximum wavenumber [1/μm] (default: 1.0)")
    parser.add_argument("--n_q_bins", type=int, default=40,
                        help="Number of q bins (default: 40)")
    parser.add_argument("--n_images_validation", type=int, default=100,
                        help="Number of synthetic images for validation (default: 100)")
    parser.add_argument("--n_particles_validation", type=int, default=200,
                        help="Particles per synthetic image (default: 200)")
    parser.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024],
                        help="Synthetic image size [H W] (default: 1024 1024)")
    parser.add_argument("--output_dir", type=Path, default=None,
                        help="Output directory")
    parser.add_argument("--max_images", type=int, default=None,
                        help="Limit experimental images (for testing)")
    parser.add_argument("--validate_only", action="store_true",
                        help="Run validation only, no experimental data")

    args = parser.parse_args()

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    elif args.set_name:
        output_dir = DATA_DIR / "structure_factor" / args.set_name
    else:
        output_dir = DATA_DIR / "structure_factor" / "validation"

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Structure Factor S(q) Analysis")
    print("=" * 60)
    print(f"q_max: {args.q_max_um} 1/μm")
    print(f"Output: {output_dir}")
    print()

    # ==========================================================================
    # Step 1: Visual Examples of Synthetic Data
    # ==========================================================================
    print("Step 1: Creating Synthetic Data Examples")
    print("-" * 40)

    plot_synthetic_examples(
        image_size=(512, 512),
        n_particles=150,
        save_path=output_dir / "synthetic_data_examples.png"
    )
    print()

    # ==========================================================================
    # Step 2: Full Synthetic Validation
    # ==========================================================================
    print("Step 2: Synthetic Data Validation")
    print("-" * 40)

    synthetic_results = run_all_synthetic_validations(
        n_images=args.n_images_validation,
        n_particles=args.n_particles_validation,
        image_size=tuple(args.image_size),
        q_max_um=args.q_max_um,
        n_q_bins=args.n_q_bins,
        verbose=True,
    )

    # Plot synthetic comparison
    plot_synthetic_comparison(
        synthetic_results,
        output_dir / "structure_factor_synthetic_validation.png",
        title="Structure Factor S(q): Synthetic Data Validation"
    )
    print()

    # ==========================================================================
    # Step 3: Experimental Data (if requested)
    # ==========================================================================
    experimental_results = None

    if not args.validate_only and args.set_name:
        print("Step 3: Experimental Data")
        print("-" * 40)

        try:
            experimental_results = run_experimental(
                set_name=args.set_name,
                q_max_um=args.q_max_um,
                n_q_bins=args.n_q_bins,
                max_images=args.max_images,
                verbose=True,
            )
        except FileNotFoundError as e:
            print(f"  Warning: {e}")
            print("  Skipping experimental data.")
        print()

    # ==========================================================================
    # Step 4: Combined Plot
    # ==========================================================================
    print("Step 4: Saving Results")
    print("-" * 40)

    # Plot with experimental
    set_label = args.set_name if args.set_name else "Validation"
    plot_with_experimental(
        synthetic_results,
        experimental_results,
        output_dir / "structure_factor_comparison.png",
        title=f"Structure Factor S(q)\nDataset: {set_label}"
    )

    # Save CSVs
    for key, res in synthetic_results.items():
        csv_data = pd.DataFrame({
            "q_um": res["q_um"],
            "S_mean": res["S_mean"],
            "S_std": res["S_std"],
            "S_se": res["S_se"],
        })
        csv_path = output_dir / f"structure_factor_{key}.csv"
        csv_data.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path.name}")

    if experimental_results is not None:
        csv_exp = pd.DataFrame({
            "q_um": experimental_results["q_um"],
            "S_mean": experimental_results["S_mean"],
            "S_std": experimental_results["S_std"],
            "S_se": experimental_results["S_se"],
        })
        csv_exp.to_csv(output_dir / "structure_factor_experimental.csv", index=False)
        print(f"  Saved: structure_factor_experimental.csv")

    print()
    print("=" * 60)
    print(f"Done! Results saved to: {output_dir}")
    print("=" * 60)

    # Print summary
    print()
    print("SUMMARY - Expected vs Actual Results:")
    print("-" * 40)
    for key, res in synthetic_results.items():
        valid_mask = ~np.isnan(res["S_mean"])
        if valid_mask.any():
            mean_S = np.nanmean(res["S_mean"])
            min_S = np.nanmin(res["S_mean"][valid_mask])
            max_S = np.nanmax(res["S_mean"][valid_mask])
            se_range = get_se_range_str(res["S_se"])
            print(f"  {res['name']:30s}: mean={mean_S:.3f}, range=[{min_S:.3f}, {max_S:.3f}], {se_range}")


if __name__ == "__main__":
    main()