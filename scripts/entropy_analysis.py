"""
main_entropy_analysis.py
========================
Main execution script for entropy-based phase transition analysis
of swarming bacteria, following Sorkin et al. (2023).

Pipeline
--------
1. Load experimental CSV files (regionprops) from dataset folders
2. Filter frames with too few bacteria
3. Stratify frames into fine density bins by bacteria count N
4. Compute mean ± SE of h_ex[S], h_ex[D²], h_cross, h_total per bin
5. Generate publication-quality plots
6. Save plots (PNG) and numerical results (CSV)

Usage
-----
# Single dataset:
python main_entropy_analysis.py --datasets ccw4

# Multiple datasets (aspect ratio comparison):
python main_entropy_analysis.py --datasets ccw4 02.09.24 mutant_B

# Custom paths and parameters:
python main_entropy_analysis.py \\
    --datasets ccw4 02.09.24 \\
    --data_root data/features \\
    --output_dir results/entropy \\
    --density_bins 15 \\
    --q_max_um 1.0 \\
    --min_bacteria 50

Directory Structure Expected
----------------------------
data/
  features/
    ccw4/
      frame_0001.csv
      frame_0002.csv
      ...
    02.09.24/
      frame_0001.csv
      ...

Output
------
results/entropy/
  entropy_vs_density_ccw4.csv
  entropy_vs_density_02.09.24.csv
  entropy_comparison.png
  entropy_ccw4.png
  ...
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tqdm import tqdm

from bacteria_analysis.config import PIXEL_SIZE_UM
from bacteria_analysis.analysis.entropy import compute_entropy_single

# =============================================================================
# Plot style — publication quality
# =============================================================================

STYLE = {
    "font.family": "serif",
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2.0,
    "errorbar.capsize": 3,
}

# Entropy component colors and labels
ENTROPY_COMPONENTS = {
    "h_total":  {"color": "#1a1a2e", "label": r"Total  $h_\mathrm{ex}[M]$",  "ls": "-"},
    "h_ex_S":   {"color": "#2563eb", "label": r"Positional  $h_\mathrm{ex}[S]$",  "ls": "--"},
    "h_ex_D2":  {"color": "#dc2626", "label": r"Orientational  $h_\mathrm{ex}[\mathcal{D}^2]$", "ls": "-."},
    "h_cross":  {"color": "#16a34a", "label": r"Cross  $h_\mathrm{cross}$", "ls": ":"},
}

# One color per dataset (for multi-dataset comparison)
DATASET_COLORS = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706",
    "#7c3aed", "#db2777", "#0891b2", "#65a30d",
]


# =============================================================================
# Data loading
# =============================================================================

def load_dataset(
    folder: Path,
    *,
    min_bacteria: int = 50,
    image_shape: tuple[int, int] = (1024, 1024),
    pixel_size: float = PIXEL_SIZE_UM,
    verbose: bool = True,
) -> tuple[list[pd.DataFrame], list[tuple[int, int]], np.ndarray]:
    """
    Load all CSV frames from a dataset folder.

    Parameters
    ----------
    folder : Path
        Directory containing per-frame CSV files.
    min_bacteria : int
        Discard frames with fewer than this many bacteria.
    image_shape : tuple[int, int]
        (height, width) in pixels — assumed uniform across frames.
    pixel_size : float
        Microns per pixel.
    verbose : bool
        Print loading summary.

    Returns
    -------
    dataframes : list of pd.DataFrame
    shapes : list of tuple
    counts : np.ndarray
        Bacteria count per frame (after filtering).
    """
    required = {"centroid-0", "centroid-1", "orientation"}
    csv_files = sorted(folder.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {folder}")

    dataframes, shapes, counts = [], [], []

    for path in tqdm(csv_files, desc=f"  Loading {folder.name}", disable=not verbose):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        # Check required columns
        if not required.issubset(df.columns):
            continue

        df = df.dropna(subset=list(required))

        if len(df) < min_bacteria:
            continue

        dataframes.append(df)
        shapes.append(image_shape)
        counts.append(len(df))

    counts = np.array(counts, dtype=int)

    if verbose:
        print(
            f"  ✓ {folder.name}: {len(dataframes)} frames loaded "
            f"(N: {counts.min()}–{counts.max()}, median={int(np.median(counts))})"
        )

    return dataframes, shapes, counts


# =============================================================================
# Density-stratified entropy computation
# =============================================================================

def compute_entropy_vs_density_binned(
    dataframes: list[pd.DataFrame],
    shapes: list[tuple[int, int]],
    counts: np.ndarray,
    *,
    density_bins: int = 15,
    q_max_um: float = 1.0,
    pixel_size: float = PIXEL_SIZE_UM,
    min_frames_per_bin: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Stratify frames into density bins and compute entropy per bin.

    Returns
    -------
    pd.DataFrame with columns:
        bin_label, mean_N, rho_um2, n_frames,
        h_total_mean, h_total_se,
        h_ex_S_mean,  h_ex_S_se,
        h_ex_D2_mean, h_ex_D2_se,
        h_cross_mean, h_cross_se

    rho_um2 = mean N / image area in μm² — use this as the x-axis
    so datasets with different N but the same physical density are comparable.
    """
    H, W = shapes[0]
    area_um2 = (H * pixel_size) * (W * pixel_size)   # image area in μm²

    # Build equal-quantile bin edges based on bacteria counts
    percentiles = np.linspace(0, 100, density_bins + 1)
    bin_edges = np.percentile(counts, percentiles)
    bin_edges = np.unique(bin_edges)
    n_actual_bins = len(bin_edges) - 1

    rows = []

    for k in range(n_actual_bins):
        lo, hi = bin_edges[k], bin_edges[k + 1]

        if k == n_actual_bins - 1:
            mask = (counts >= lo) & (counts <= hi)
        else:
            mask = (counts >= lo) & (counts < hi)

        idx = np.where(mask)[0]

        if len(idx) < min_frames_per_bin:
            if verbose:
                print(f"  bin {k+1:2d} [{lo:.0f}–{hi:.0f}]: "
                      f"skipped ({len(idx)} frames < {min_frames_per_bin})")
            continue

        h_S_vals, h_D2_vals, h_M_vals, h_cross_vals = [], [], [], []

        for i in idx:
            try:
                res = compute_entropy_single(
                    dataframes[i], shapes[i],
                    q_max_um=q_max_um,
                    pixel_size=pixel_size,
                )
                h_S_vals.append(res.h_ex_S)
                h_D2_vals.append(res.h_ex_D2)
                h_M_vals.append(res.h_ex_M)
                h_cross_vals.append(res.h_cross)
            except Exception:
                continue

        if len(h_S_vals) < min_frames_per_bin:
            continue

        n = len(h_S_vals)
        se = lambda v: float(np.std(v, ddof=1) / np.sqrt(n))  # noqa: E731

        mean_N = float(counts[idx].mean())
        rho    = mean_N / area_um2   # bacteria / μm²

        rows.append({
            "bin_label":     f"{lo:.0f}–{hi:.0f}",
            "mean_N":        mean_N,
            "rho_um2":       rho,
            "n_frames":      n,
            "h_total_mean":  float(np.mean(h_M_vals)),
            "h_total_se":    se(h_M_vals),
            "h_ex_S_mean":   float(np.mean(h_S_vals)),
            "h_ex_S_se":     se(h_S_vals),
            "h_ex_D2_mean":  float(np.mean(h_D2_vals)),
            "h_ex_D2_se":    se(h_D2_vals),
            "h_cross_mean":  float(np.mean(h_cross_vals)),
            "h_cross_se":    se(h_cross_vals),
        })

        if verbose:
            print(
                f"  bin {k+1:2d} [{lo:.0f}–{hi:.0f}]  "
                f"ρ={rho:.4f} bact/μm²  N={n} frames  "
                f"h_total={rows[-1]['h_total_mean']:.4f} ± {rows[-1]['h_total_se']:.4f}"
            )

    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================

def _plot_single_dataset(
    results: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
    *,
    components: list[str] | None = None,
) -> None:
    """
    Plot all entropy components vs. physical density ρ for one dataset.
    Saves to: output_dir/entropy_{dataset_name}.png
    """
    if components is None:
        components = ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]

    x    = results["rho_um2"].to_numpy()
    x_N  = results["mean_N"].to_numpy()

    with plt.rc_context(STYLE):
        n_panels = len(components)
        fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), sharey=False)
        if n_panels == 1:
            axes = [axes]

        fig.suptitle(
            f"Excess Entropy vs. Bacterial Density\n"
            f"Dataset: {dataset_name}  |  bins={len(results)}",
            y=1.02,
        )

        for ax, comp in zip(axes, components):
            cfg = ENTROPY_COMPONENTS[comp]
            y  = results[f"{comp}_mean"].to_numpy()
            ye = results[f"{comp}_se"].to_numpy()

            ax.plot(x, y, color=cfg["color"], ls=cfg["ls"], label=cfg["label"])
            ax.fill_between(x, y - ye, y + ye, color=cfg["color"], alpha=0.15)

            # Secondary x-axis showing mean N
            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks(x[::max(1, len(x)//5)])
            ax2.set_xticklabels([f"{n:.0f}" for n in x_N[::max(1, len(x)//5)]], fontsize=9)
            ax2.set_xlabel("Mean $N$", fontsize=9)

            ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)
            ax.set_xlabel(r"Density $\rho$ [bact/μm²]")
            ax.set_ylabel("Excess entropy")
            ax.set_title(cfg["label"])
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

        fig.tight_layout()
        out = output_dir / f"entropy_{dataset_name}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


def plot_combined_components(
    results: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
) -> None:
    """
    Plot all four entropy components on a single axes (the 'golden graph').
    X-axis: physical density ρ [bact/μm²] with secondary N axis on top.
    Saves to: output_dir/entropy_combined_{dataset_name}.png
    """
    x   = results["rho_um2"].to_numpy()
    x_N = results["mean_N"].to_numpy()

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 6))

        for comp, cfg in ENTROPY_COMPONENTS.items():
            y  = results[f"{comp}_mean"].to_numpy()
            ye = results[f"{comp}_se"].to_numpy()
            ax.plot(x, y, color=cfg["color"], ls=cfg["ls"],
                    lw=2.2, label=cfg["label"])
            ax.fill_between(x, y - ye, y + ye, color=cfg["color"], alpha=0.12)

        ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.5, label="Reference ($h=0$)")

        # Secondary x-axis showing mean N
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        tick_idx = np.linspace(0, len(x) - 1, min(6, len(x)), dtype=int)
        ax2.set_xticks(x[tick_idx])
        ax2.set_xticklabels([f"{n:.0f}" for n in x_N[tick_idx]], fontsize=10)
        ax2.set_xlabel("Mean $N$ (bacteria per frame)", fontsize=10)

        ax.set_xlabel(r"Surface density $\rho$ [bact/μm²]", fontsize=14)
        ax.set_ylabel("Excess entropy", fontsize=14)
        ax.set_title(f"Entropy Decomposition vs. Density\n{dataset_name}", fontsize=15)
        ax.legend(loc="best", framealpha=0.9)
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        fig.tight_layout()

        out = output_dir / f"entropy_combined_{dataset_name}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


def plot_aspect_ratio_comparison(
    all_results: dict[str, pd.DataFrame],
    output_dir: Path,
    *,
    component: str = "h_total",
) -> None:
    """
    Compare entropy vs. physical density ρ across multiple datasets.
    Both datasets now share the same x-axis (bact/μm²) for direct comparison.
    """
    cfg = ENTROPY_COMPONENTS[component]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, (name, results) in enumerate(all_results.items()):
            color = DATASET_COLORS[i % len(DATASET_COLORS)]
            x  = results["rho_um2"].to_numpy()
            y  = results[f"{component}_mean"].to_numpy()
            ye = results[f"{component}_se"].to_numpy()

            ax.plot(x, y, color=color, lw=2.2, marker="o",
                    markersize=4, label=name)
            ax.fill_between(x, y - ye, y + ye, color=color, alpha=0.12)

        ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)
        ax.set_xlabel(r"Surface density $\rho$ [bact/μm²]", fontsize=14)
        ax.set_ylabel(cfg["label"], fontsize=14)
        ax.set_title(
            f"Phase Transition Comparison — {cfg['label']}\n"
            f"Different density regimes",
            fontsize=15,
        )
        ax.legend(loc="best", framealpha=0.9, title="Dataset")
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        fig.tight_layout()

        out = output_dir / f"comparison_{component}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


def plot_all_comparisons(
    all_results: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """
    2×2 grid: one panel per entropy component, all datasets overlaid.
    X-axis: physical density ρ [bact/μm²] — same scale for all datasets.
    """
    components = ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()

        for ax, comp in zip(axes, components):
            cfg = ENTROPY_COMPONENTS[comp]

            for i, (name, results) in enumerate(all_results.items()):
                color = DATASET_COLORS[i % len(DATASET_COLORS)]
                x  = results["rho_um2"].to_numpy()
                y  = results[f"{comp}_mean"].to_numpy()
                ye = results[f"{comp}_se"].to_numpy()

                ax.plot(x, y, color=color, lw=2, marker="o",
                        markersize=3, label=name)
                ax.fill_between(x, y - ye, y + ye, color=color, alpha=0.1)

            ax.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)
            ax.set_xlabel(r"$\rho$ [bact/μm²]")
            ax.set_ylabel("Excess entropy")
            ax.set_title(cfg["label"])
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

        axes[0].legend(loc="best", fontsize=9, framealpha=0.9, title="Dataset")

        fig.suptitle(
            r"Entropy Decomposition — Density Comparison ($\rho$ = bact/μm²)",
            fontsize=16, y=1.01,
        )
        fig.tight_layout()

        out = output_dir / "comparison_all_components.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


# =============================================================================
# Main
# =============================================================================

def run_analysis(
    datasets: list[str],
    *,
    data_root: Path = Path("data/features"),
    output_dir: Path = Path("results/entropy"),
    density_bins: int = 15,
    q_max_um: float = 1.0,
    min_bacteria: int = 50,
    min_frames_per_bin: int = 5,
    image_shape: tuple[int, int] = (1024, 1024),
    pixel_size: float = PIXEL_SIZE_UM,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Run the full entropy analysis pipeline on one or more datasets.

    Parameters
    ----------
    datasets : list of str
        Folder names inside data_root (e.g., ['ccw4', '02.09.24']).
    data_root : Path
        Root directory containing dataset folders.
    output_dir : Path
        Directory where plots and CSVs will be saved.
    density_bins : int
        Number of density bins (10–20 recommended).
    q_max_um : float
        Maximum wavenumber for entropy sum (1/μm).
    min_bacteria : int
        Minimum bacteria per frame to include.
    min_frames_per_bin : int
        Minimum frames required in a bin to compute entropy.
    image_shape : tuple
        (height, width) of images in pixels.
    pixel_size : float
        Microns per pixel.
    verbose : bool
        Print progress.

    Returns
    -------
    dict mapping dataset_name → results DataFrame
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, pd.DataFrame] = {}

    for name in datasets:
        folder = data_root / name
        if not folder.exists():
            warnings.warn(f"Folder not found: {folder} — skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"  Dataset: {name}")
        print(f"{'='*60}")

        # ── 1. Load data ──────────────────────────────────────────────────
        try:
            dataframes, shapes, counts = load_dataset(
                folder,
                min_bacteria=min_bacteria,
                image_shape=image_shape,
                pixel_size=pixel_size,
                verbose=verbose,
            )
        except FileNotFoundError as e:
            warnings.warn(str(e))
            continue

        if len(dataframes) == 0:
            warnings.warn(f"No valid frames loaded for {name}.")
            continue

        # ── 2. Entropy vs. density ────────────────────────────────────────
        print(f"\n  Computing entropy across {density_bins} density bins...")
        results = compute_entropy_vs_density_binned(
            dataframes, shapes, counts,
            density_bins=density_bins,
            q_max_um=q_max_um,
            pixel_size=pixel_size,
            min_frames_per_bin=min_frames_per_bin,
            verbose=verbose,
        )

        if results.empty:
            warnings.warn(f"No entropy results computed for {name}.")
            continue

        all_results[name] = results

        # ── 3. Save CSV ───────────────────────────────────────────────────
        csv_path = output_dir / f"entropy_vs_density_{name}.csv"
        results.to_csv(csv_path, index=False, float_format="%.6f")
        print(f"\n  → saved: {csv_path}")

        # ── 4. Per-dataset plots ──────────────────────────────────────────
        print(f"\n  Generating plots for {name}...")
        _plot_single_dataset(results, name, output_dir)
        plot_combined_components(results, name, output_dir)

    # ── 5. Multi-dataset comparison plots ────────────────────────────────
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("  Generating multi-dataset comparison plots...")
        print(f"{'='*60}")

        for comp in ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]:
            plot_aspect_ratio_comparison(all_results, output_dir, component=comp)

        plot_all_comparisons(all_results, output_dir)

    print(f"\n✓ Analysis complete. Results saved to: {output_dir}")
    return all_results


# =============================================================================
# CLI entry point
# =============================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entropy-based phase transition analysis for swarming bacteria.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datasets", nargs="+", required=True,
        help="Dataset folder names inside data_root (e.g., ccw4 02.09.24)",
    )
    parser.add_argument(
        "--data_root", type=Path, default=Path("data/features"),
        help="Root directory containing dataset folders",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("results/entropy"),
        help="Output directory for plots and CSVs",
    )
    parser.add_argument(
        "--density_bins", type=int, default=15,
        help="Number of density bins",
    )
    parser.add_argument(
        "--q_max_um", type=float, default=1.0,
        help="Maximum wavenumber for entropy sum (1/μm)",
    )
    parser.add_argument(
        "--min_bacteria", type=int, default=50,
        help="Minimum bacteria per frame",
    )
    parser.add_argument(
        "--min_frames_per_bin", type=int, default=5,
        help="Minimum frames required per density bin",
    )
    parser.add_argument(
        "--image_height", type=int, default=1024,
    )
    parser.add_argument(
        "--image_width", type=int, default=1024,
    )
    parser.add_argument(
        "--pixel_size", type=float, default=PIXEL_SIZE_UM,
        help="Microns per pixel",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    run_analysis(
        datasets=args.datasets,
        data_root=args.data_root,
        output_dir=args.output_dir,
        density_bins=args.density_bins,
        q_max_um=args.q_max_um,
        min_bacteria=args.min_bacteria,
        min_frames_per_bin=args.min_frames_per_bin,
        image_shape=(args.image_height, args.image_width),
        pixel_size=args.pixel_size,
        verbose=True,
    )