"""
Validation and synthetic data generation for RDF analysis.

This module provides tools to validate RDF implementations using
synthetic data with different spatial patterns:
- Poisson (random): g(r) ≈ 1.0
- Clustered: g(r) > 1.0 at small r
- Repulsive: g(r) < 1.0 at small r

Main functions:
- generate_synthetic_bacteria: Create random (Poisson) bacteria data
- generate_clustered_bacteria: Create clustered bacteria data
- generate_repulsive_bacteria: Create repulsive (excluded volume) bacteria data
- run_full_validation: Run complete validation with all data types
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from bacteria_analysis.config import PIXEL_SIZE_UM


# =============================================================================
# FONT SETTINGS - שנה כאן את הגדלים!
# =============================================================================

FONT_SETTINGS = {
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
}

plt.rcParams.update(FONT_SETTINGS)

# Colors for different data types
COLORS = {
    "poisson": "#2563eb",    # Blue
    "clustered": "#dc2626",  # Red
    "repulsive": "#16a34a",  # Green
}

LABELS = {
    "poisson": "Poisson (Random)",
    "clustered": "Clustered",
    "repulsive": "Repulsive",
}


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class SyntheticDataParams:
    """Parameters for synthetic bacteria generation."""
    n_bacteria: int = 200
    image_size: tuple[int, int] = (1024, 1024)
    length_mean: float = 80.0  # pixels
    length_std: float = 10.0  # pixels
    width_mean: float = 20.0  # pixels
    width_std: float = 3.0  # pixels
    seed: int | None = None


# =============================================================================
# Synthetic Data Generators
# =============================================================================

def generate_synthetic_bacteria(
        params: SyntheticDataParams | None = None,
        *,
        n_bacteria: int | None = None,
        image_size: tuple[int, int] | None = None,
        seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic bacteria with RANDOM (Poisson) positions and orientations.

    Expected RDF result: g(r) ≈ 1.0 for all r
    """
    if params is None:
        params = SyntheticDataParams()

    if n_bacteria is not None:
        params.n_bacteria = n_bacteria
    if image_size is not None:
        params.image_size = image_size
    if seed is not None:
        params.seed = seed

    rng = np.random.RandomState(params.seed)

    H, W = params.image_size

    rows = rng.uniform(0, H, params.n_bacteria)
    cols = rng.uniform(0, W, params.n_bacteria)
    orientations = rng.uniform(-np.pi / 2, np.pi / 2, params.n_bacteria)

    lengths = rng.normal(params.length_mean, params.length_std, params.n_bacteria)
    lengths = np.clip(lengths, params.length_mean * 0.5, params.length_mean * 1.5)

    widths = rng.normal(params.width_mean, params.width_std, params.n_bacteria)
    widths = np.clip(widths, params.width_mean * 0.5, params.width_mean * 1.5)

    return pd.DataFrame({
        "centroid-0": rows,
        "centroid-1": cols,
        "orientation": orientations,
        "major_axis_length": lengths,
        "minor_axis_length": widths,
    })


def generate_clustered_bacteria(
        *,
        n_bacteria: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        n_clusters: int = 8,
        cluster_std: float = 50.0,
        length_mean: float = 80.0,
        length_std: float = 10.0,
        width_mean: float = 20.0,
        width_std: float = 3.0,
        seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic bacteria with CLUSTERED positions.

    Expected RDF result: g(r) > 1.0 at small r (clustering signal)
    """
    rng = np.random.RandomState(seed)
    H, W = image_size

    margin = cluster_std
    cluster_centers_row = rng.uniform(margin, H - margin, n_clusters)
    cluster_centers_col = rng.uniform(margin, W - margin, n_clusters)

    cluster_assignments = rng.randint(0, n_clusters, n_bacteria)

    rows = np.zeros(n_bacteria)
    cols = np.zeros(n_bacteria)

    for i in range(n_bacteria):
        cluster_idx = cluster_assignments[i]
        rows[i] = cluster_centers_row[cluster_idx] + rng.normal(0, cluster_std)
        cols[i] = cluster_centers_col[cluster_idx] + rng.normal(0, cluster_std)

    rows = np.mod(rows, H)
    cols = np.mod(cols, W)

    orientations = rng.uniform(-np.pi / 2, np.pi / 2, n_bacteria)

    lengths = rng.normal(length_mean, length_std, n_bacteria)
    lengths = np.clip(lengths, length_mean * 0.5, length_mean * 1.5)

    widths = rng.normal(width_mean, width_std, n_bacteria)
    widths = np.clip(widths, width_mean * 0.5, width_mean * 1.5)

    return pd.DataFrame({
        "centroid-0": rows,
        "centroid-1": cols,
        "orientation": orientations,
        "major_axis_length": lengths,
        "minor_axis_length": widths,
    })


def generate_repulsive_bacteria(
        *,
        n_bacteria: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        min_distance: float = 40.0,
        max_attempts: int = 500,
        length_mean: float = 80.0,
        length_std: float = 10.0,
        width_mean: float = 20.0,
        width_std: float = 3.0,
        seed: int | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic bacteria with REPULSIVE (excluded volume) positions.

    Expected RDF result: g(r) < 1.0 at small r (anti-clustering)

    Algorithm: Sequential random addition with rejection
    """
    rng = np.random.RandomState(seed)
    H, W = image_size

    rows = []
    cols = []

    for i in range(n_bacteria):
        placed = False

        for attempt in range(max_attempts):
            new_row = rng.uniform(0, H)
            new_col = rng.uniform(0, W)

            if len(rows) == 0:
                placed = True
                break

            distances = np.sqrt(
                (np.array(rows) - new_row) ** 2 +
                (np.array(cols) - new_col) ** 2
            )

            if np.all(distances >= min_distance):
                placed = True
                break

        rows.append(new_row)
        cols.append(new_col)

    rows = np.array(rows)
    cols = np.array(cols)

    orientations = rng.uniform(-np.pi / 2, np.pi / 2, n_bacteria)

    lengths = rng.normal(length_mean, length_std, n_bacteria)
    lengths = np.clip(lengths, length_mean * 0.5, length_mean * 1.5)

    widths = rng.normal(width_mean, width_std, n_bacteria)
    widths = np.clip(widths, width_mean * 0.5, width_mean * 1.5)

    return pd.DataFrame({
        "centroid-0": rows,
        "centroid-1": cols,
        "orientation": orientations,
        "major_axis_length": lengths,
        "minor_axis_length": widths,
    })


# =============================================================================
# Validation Functions
# =============================================================================

def run_null_model_validation(
        *,
        n_images: int = 100,
        n_bacteria: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        r_max_um: float = 30.0,
        dr_um: float = 0.5,
        r_min_um: float = 5,
        rdf_types: list[str] = ["basic", "nematic", "body"],
        pixel_size: float = PIXEL_SIZE_UM,
        data_type: Literal["poisson", "clustered", "repulsive"] = "poisson",
        n_clusters: int = 8,
        cluster_std: float = 50.0,
        min_distance: float = 40.0,
        verbose: bool = True,
) -> dict:
    """
    Run validation on synthetic data of a specific type.
    """
    from bacteria_analysis.analysis import compute_rdf, compute_nematic_rdf, compute_body_rdf

    if verbose:
        print(f"Validation: {data_type.upper()} data")
        print(f"  Images: {n_images}, Bacteria/image: {n_bacteria}")
        if data_type == "clustered":
            print(f"  Clusters: {n_clusters}, Spread: {cluster_std}px")
        elif data_type == "repulsive":
            print(f"  Min distance: {min_distance}px")
        print()

    dr_px = dr_um / pixel_size
    r_max_px = r_max_um / pixel_size
    r_min_px = r_min_um / pixel_size

    results = {
        "data_type": data_type,
        "params": {
            "n_images": n_images,
            "n_bacteria": n_bacteria,
            "image_size": image_size,
            "r_max_um": r_max_um,
            "dr_um": dr_um,
            "r_min_um": r_min_um,
        }
    }

    rdf_data = {rdf_type: [] for rdf_type in rdf_types}
    r_ref = None

    for i in range(n_images):
        if data_type == "poisson":
            df = generate_synthetic_bacteria(
                n_bacteria=n_bacteria,
                image_size=image_size,
                seed=i * 1000,
            )
        elif data_type == "clustered":
            df = generate_clustered_bacteria(
                n_bacteria=n_bacteria,
                image_size=image_size,
                n_clusters=n_clusters,
                cluster_std=cluster_std,
                seed=i * 1000,
            )
        else:  # repulsive
            df = generate_repulsive_bacteria(
                n_bacteria=n_bacteria,
                image_size=image_size,
                min_distance=min_distance,
                seed=i * 1000,
            )

        for rdf_type in rdf_types:
            try:
                if rdf_type == "basic":
                    r, g, _ = compute_rdf(
                        df, image_size,
                        dr=dr_px, r_max=r_max_px, r_min=r_min_px,
                        pixel_size=pixel_size, edge_mode="guard",
                    )
                elif rdf_type == "nematic":
                    r, g, _ = compute_nematic_rdf(
                        df, image_size,
                        dr=dr_px, r_max=r_max_px, r_min=r_min_px,
                        pixel_size=pixel_size, edge_mode="guard",
                    )
                elif rdf_type == "body":
                    r, g, _ = compute_body_rdf(
                        df, image_size,
                        r_max_um=r_max_um, dr_um=dr_um, r_min_um=r_min_um,
                        edge_mode="guard", membership="fraction",
                    )

                if r_ref is None:
                    r_ref = r

                if len(g) == len(r_ref):
                    rdf_data[rdf_type].append(g)

            except Exception as e:
                if verbose and i == 0:
                    print(f"  Warning ({rdf_type}): {e}")

        if verbose and (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{n_images} images...")

    results["r_um"] = r_ref

    for rdf_type in rdf_types:
        if rdf_data[rdf_type]:
            g_stack = np.vstack(rdf_data[rdf_type])
            g_mean = np.nanmean(g_stack, axis=0)
            g_std = np.nanstd(g_stack, axis=0, ddof=1)
            g_se = g_std / np.sqrt(g_stack.shape[0])

            results[rdf_type] = {
                "g_all": g_stack,
                "g_mean": g_mean,
                "g_std": g_std,
                "g_se": g_se,
                "n_valid": g_stack.shape[0],
            }

            if verbose:
                mean_start = np.mean(g_mean[:5]) if len(g_mean) >= 5 else g_mean[0]
                mid_idx = len(g_mean) // 2
                mean_mid = np.mean(g_mean[mid_idx:])
                print(f"  {rdf_type}: g(r_min)={mean_start:.3f}, g(r_far)={mean_mid:.3f}")

    if verbose:
        print()

    return results


# =============================================================================
# Plotting Functions
# =============================================================================

def get_se_range_str(g_se: np.ndarray) -> str:
    """Get SE range as formatted string."""
    valid_se = g_se[~np.isnan(g_se)]
    if len(valid_se) == 0:
        return "SE: N/A"
    return f"SE: [{np.min(valid_se):.3f}, {np.max(valid_se):.3f}]"


def plot_synthetic_data(
        df: pd.DataFrame,
        *,
        title: str = "Synthetic Bacteria",
        figsize: tuple[float, float] = (14, 6),
        save_path: str | Path | None = None,
        show_ids: bool = True,
        n_labels: int = 20,
) -> plt.Figure:
    """
    Visualize synthetic bacteria data with two views:
    Left: Orientation vectors (arrows)
    Right: 3-point body model (colored dots)

    EXACT SAME STYLE as original plot.
    """
    from bacteria_analysis.analysis.rdf_body import build_body_points

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    N = len(df)

    # ==========================================================================
    # Left panel: Orientation Vectors (Purple Arrows)
    # ==========================================================================
    ax1.set_facecolor('#f8f8f8')

    for idx in range(N):
        row = df.iloc[idx]
        cx, cy = row["centroid-1"], row["centroid-0"]
        theta = row["orientation"]
        length = row["major_axis_length"] / 2

        dx = length * np.cos(theta)
        dy = length * np.sin(theta)

        arrow = FancyArrowPatch(
            (cx - dx, cy - dy),
            (cx + dx, cy + dy),
            arrowstyle='-|>',
            mutation_scale=8,
            color='#7c3aed',
            linewidth=1.5,
            alpha=0.7,
        )
        ax1.add_patch(arrow)

    # Labels
    if show_ids and N > 0:
        label_indices = np.linspace(0, N - 1, min(n_labels, N), dtype=int)
        for idx in label_indices:
            ax1.annotate(
                str(idx),
                (df.iloc[idx]["centroid-1"], df.iloc[idx]["centroid-0"]),
                fontsize=8, ha='center', va='bottom',
                color='#333333',
            )

    ax1.set_xlim(0, df["centroid-1"].max() * 1.05)
    ax1.set_ylim(df["centroid-0"].max() * 1.05, 0)  # Invert y
    ax1.set_aspect('equal')
    ax1.set_title("View A: Orientation Vectors\n(Purple Arrows)", fontsize=12)
    ax1.set_xlabel("x (pixels)")
    ax1.set_ylabel("y (pixels)")

    # ==========================================================================
    # Right panel: 3-Point Body Model
    # ==========================================================================
    ax2.set_facecolor('#f8f8f8')

    centroids_rc, points_rc, point_owner = build_body_points(df)

    # Colors for each point position (exactly as in original)
    colors = ['#e74c3c', '#27ae60', '#3498db']  # Red, Green, Blue
    labels = ['Rear (1/6)', 'Center (1/2)', 'Head (5/6)']

    # Plot lines connecting points
    for i in range(N):
        mask = point_owner == i
        pts = points_rc[mask]
        if len(pts) == 3:
            ax2.plot(pts[:, 1], pts[:, 0],
                     color='#666666', linewidth=0.8, alpha=0.5, zorder=1)

    # Plot points by position
    for pos in range(3):
        mask = np.arange(len(points_rc)) % 3 == pos
        pts = points_rc[mask]
        ax2.scatter(
            pts[:, 1], pts[:, 0],
            c=colors[pos], s=25, alpha=0.8,
            label=labels[pos], zorder=2,
            edgecolors='white', linewidths=0.3,
        )

    # Labels
    if show_ids and N > 0:
        label_indices = np.linspace(0, N - 1, min(n_labels, N), dtype=int)
        for idx in label_indices:
            ax2.annotate(
                str(idx),
                (centroids_rc[idx, 1], centroids_rc[idx, 0]),
                fontsize=8, ha='center', va='bottom',
                color='#333333',
            )

    ax2.set_xlim(0, df["centroid-1"].max() * 1.05)
    ax2.set_ylim(df["centroid-0"].max() * 1.05, 0)  # Invert y
    ax2.set_aspect('equal')
    ax2.set_title("View B: 3-Point Body Model\n(Geometry from build_body_points)", fontsize=12)
    ax2.set_xlabel("x (pixels)")
    ax2.set_ylabel("y (pixels)")
    ax2.legend(loc='upper right', fontsize=9)

    fig.suptitle(f"{title} | N={N}", fontsize=14, fontweight='bold')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_all_synthetic_data_types(
        df_poisson: pd.DataFrame,
        df_clustered: pd.DataFrame,
        df_repulsive: pd.DataFrame,
        *,
        figsize: tuple[float, float] = (16, 18),
        save_path: str | Path | None = None,
        show_ids: bool = True,
        n_labels: int = 15,
) -> plt.Figure:
    """
    Plot all three data types with orientation vectors and 3-point body model.

    EXACT SAME STYLE as original plot, with 3 rows for different data types:
    - Row 1: Poisson (random)
    - Row 2: Clustered
    - Row 3: Repulsive
    """
    from bacteria_analysis.analysis.rdf_body import build_body_points

    fig, axes = plt.subplots(3, 2, figsize=figsize)

    data_types = [
        ("Poisson (Random)", df_poisson, "Expected: g(r) ≈ 1"),
        ("Clustered", df_clustered, "Expected: g(r) > 1 at small r"),
        ("Repulsive (Excluded Volume)", df_repulsive, "Expected: g(r) < 1 at small r"),
    ]

    for row_idx, (name, df, expected) in enumerate(data_types):
        ax1 = axes[row_idx, 0]  # Orientation vectors
        ax2 = axes[row_idx, 1]  # 3-point body model

        N = len(df)

        # ==================================================================
        # Left panel: Orientation Vectors (Purple Arrows) - EXACT STYLE
        # ==================================================================
        ax1.set_facecolor('#f8f8f8')

        for idx in range(N):
            row = df.iloc[idx]
            cx, cy = row["centroid-1"], row["centroid-0"]
            theta = row["orientation"]
            length = row["major_axis_length"] / 2

            dx = length * np.cos(theta)
            dy = length * np.sin(theta)

            arrow = FancyArrowPatch(
                (cx - dx, cy - dy),
                (cx + dx, cy + dy),
                arrowstyle='-|>',
                mutation_scale=8,
                color='#7c3aed',
                linewidth=1.5,
                alpha=0.7,
            )
            ax1.add_patch(arrow)

        # Labels
        if show_ids and N > 0:
            label_indices = np.linspace(0, N - 1, min(n_labels, N), dtype=int)
            for idx in label_indices:
                ax1.annotate(
                    str(idx),
                    (df.iloc[idx]["centroid-1"], df.iloc[idx]["centroid-0"]),
                    fontsize=8, ha='center', va='bottom',
                    color='#333333',
                )

        ax1.set_xlim(0, df["centroid-1"].max() * 1.05)
        ax1.set_ylim(df["centroid-0"].max() * 1.05, 0)  # Invert y
        ax1.set_aspect('equal')
        ax1.set_title(f"{name}: Orientation Vectors\n(Purple Arrows) | {expected}", fontsize=11)
        ax1.set_xlabel("x (pixels)")
        ax1.set_ylabel("y (pixels)")

        # ==================================================================
        # Right panel: 3-Point Body Model - EXACT STYLE
        # ==================================================================
        ax2.set_facecolor('#f8f8f8')

        centroids_rc, points_rc, point_owner = build_body_points(df)

        # Colors exactly as in original
        point_colors = ['#e74c3c', '#27ae60', '#3498db']
        point_labels = ['Rear (1/6)', 'Center (1/2)', 'Head (5/6)']

        # Plot lines connecting points
        for i in range(N):
            mask = point_owner == i
            pts = points_rc[mask]
            if len(pts) == 3:
                ax2.plot(pts[:, 1], pts[:, 0],
                         color='#666666', linewidth=0.8, alpha=0.5, zorder=1)

        # Plot points by position
        for pos in range(3):
            mask = np.arange(len(points_rc)) % 3 == pos
            pts = points_rc[mask]
            # Only add legend on first row
            label = point_labels[pos] if row_idx == 0 else None
            ax2.scatter(
                pts[:, 1], pts[:, 0],
                c=point_colors[pos], s=25, alpha=0.8,
                label=label, zorder=2,
                edgecolors='white', linewidths=0.3,
            )

        # Labels
        if show_ids and N > 0:
            label_indices = np.linspace(0, N - 1, min(n_labels, N), dtype=int)
            for idx in label_indices:
                ax2.annotate(
                    str(idx),
                    (centroids_rc[idx, 1], centroids_rc[idx, 0]),
                    fontsize=8, ha='center', va='bottom',
                    color='#333333',
                )

        ax2.set_xlim(0, df["centroid-1"].max() * 1.05)
        ax2.set_ylim(df["centroid-0"].max() * 1.05, 0)  # Invert y
        ax2.set_aspect('equal')
        ax2.set_title(f"{name}: 3-Point Body Model\n(Geometry from build_body_points) | N={N}", fontsize=11)
        ax2.set_xlabel("x (pixels)")
        ax2.set_ylabel("y (pixels)")

        if row_idx == 0:
            ax2.legend(loc='upper right', fontsize=9)

    fig.suptitle("Synthetic Data: Poisson vs Clustered vs Repulsive",
                 fontsize=16, fontweight='bold')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_validation_results(
        results: dict,
        *,
        title: str | None = None,
        figsize: tuple[float, float] = (12, 7),
        save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot validation results for a single data type with SE in legend."""
    r_um = results["r_um"]
    params = results["params"]

    fig, ax = plt.subplots(figsize=figsize)

    rdf_colors = {
        "basic": "#2563eb",
        "nematic": "#7c3aed",
        "body": "#16a34a",
    }

    rdf_labels = {
        "basic": "Basic (Centroid) RDF",
        "nematic": "Nematic (Orientation) RDF",
        "body": "Body (3-Point) RDF",
    }

    for rdf_type in ["basic", "nematic", "body"]:
        if rdf_type not in results:
            continue

        data = results[rdf_type]
        g_mean = data["g_mean"]
        g_se = data["g_se"]
        n_valid = data["n_valid"]
        color = rdf_colors[rdf_type]

        # SE range in legend
        se_range = get_se_range_str(g_se)
        label = f"{rdf_labels[rdf_type]} (n={n_valid}, {se_range})"

        ax.plot(r_um, g_mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(r_um, g_mean - g_se, g_mean + g_se,
                        color=color, alpha=0.2)

    ax.axhline(1.0, color='#dc2626', linestyle='--', linewidth=2,
               label='Random expectation (1.0)', zorder=0)

    ax.set_xlabel(r'$r$ [μm]')
    ax.set_ylabel(r'$g(r)$')

    if title is None:
        data_type = results.get("data_type", "poisson").upper()
        title = (
            f"RDF Validation: {data_type} Data\n"
            f"N={params['n_bacteria']} bacteria × {params['n_images']} images"
        )
    ax.set_title(title)

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_all_data_types_comparison(
        results_poisson: dict,
        results_clustered: dict,
        results_repulsive: dict,
        *,
        rdf_type: str = "basic",
        figsize: tuple[float, float] = (12, 7),
        save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot comparison of RDF between all three data types with SE in legend.
    """
    fig, ax = plt.subplots(figsize=figsize)

    r_um = results_poisson["r_um"]

    all_results = [
        ("poisson", results_poisson),
        ("clustered", results_clustered),
        ("repulsive", results_repulsive),
    ]

    for data_type, results in all_results:
        if rdf_type not in results:
            continue

        data = results[rdf_type]
        g_mean = data["g_mean"]
        g_se = data["g_se"]
        n = data["n_valid"]
        color = COLORS[data_type]

        # SE range in legend
        se_range = get_se_range_str(g_se)
        label = f"{LABELS[data_type]} (n={n}, {se_range})"

        ax.plot(r_um, g_mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(r_um, g_mean - g_se, g_mean + g_se,
                        color=color, alpha=0.2)

    ax.axhline(1.0, color='#666666', linestyle='--', linewidth=2,
               label='g(r) = 1 (random)', zorder=0)

    ax.set_xlabel(r'$r$ [μm]')
    ax.set_ylabel(r'$g(r)$')

    rdf_labels = {
        "basic": "Basic (Centroid)",
        "nematic": "Nematic (Orientation)",
        "body": "Body (3-Point)",
    }

    params = results_poisson["params"]
    ax.set_title(
        f"{rdf_labels.get(rdf_type, rdf_type)} RDF: All Data Types Comparison\n"
        f"N={params['n_bacteria']} bacteria × {params['n_images']} images"
    )

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_all_rdf_types_comparison(
        results_poisson: dict,
        results_clustered: dict,
        results_repulsive: dict,
        *,
        figsize: tuple[float, float] = (16, 5),
        save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot comparison of all RDF types between all data types with SE in legend.
    Creates a 1×3 figure (one per RDF type).
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    r_um = results_poisson["r_um"]

    rdf_types = ["basic", "nematic", "body"]
    rdf_labels = {
        "basic": "Basic (Centroid)",
        "nematic": "Nematic (Orientation)",
        "body": "Body (3-Point)",
    }

    all_results = [
        ("poisson", results_poisson),
        ("clustered", results_clustered),
        ("repulsive", results_repulsive),
    ]

    for ax, rdf_type in zip(axes, rdf_types):
        for data_type, results in all_results:
            if rdf_type not in results:
                continue

            data = results[rdf_type]
            g_mean = data["g_mean"]
            g_se = data["g_se"]
            n = data["n_valid"]
            color = COLORS[data_type]

            # SE range in legend
            se_range = get_se_range_str(g_se)
            label = f"{LABELS[data_type]} (n={n}, {se_range})"

            ax.plot(r_um, g_mean, color=color, linewidth=2.5, label=label)
            ax.fill_between(r_um, g_mean - g_se, g_mean + g_se,
                            color=color, alpha=0.2)

        ax.axhline(1.0, color='#666666', linestyle='--', linewidth=1.5,
                   label='g(r) = 1', zorder=0)

        ax.set_xlabel(r'$r$ [μm]')
        ax.set_ylabel(r'$g(r)$')
        ax.set_title(rdf_labels.get(rdf_type, rdf_type))
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)

    params = results_poisson["params"]
    fig.suptitle(
        f"RDF Validation: Poisson vs Clustered vs Repulsive\n"
        f"N={params['n_bacteria']} bacteria × {params['n_images']} images",
        fontweight='bold'
    )
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return fig


# =============================================================================
# Main Validation Function
# =============================================================================

def run_full_validation(
        output_dir: str | Path,
        *,
        n_images: int = 100,
        n_bacteria: int = 200,
        image_size: tuple[int, int] = (1024, 1024),
        n_clusters: int = 8,
        cluster_std: float = 50.0,
        min_distance: float = 40.0,
        verbose: bool = True,
) -> Path:
    """
    Run complete validation comparing Poisson, Clustered, and Repulsive data.

    Creates:
    - synthetic_data_example.png: All three data types (same style as original)
    - validation_rdf_poisson.png: RDF for Poisson data
    - validation_rdf_clustered.png: RDF for Clustered data
    - validation_rdf_repulsive.png: RDF for Repulsive data
    - validation_rdf_comparison.png: All RDF types compared across all data types
    - validation_rdf_basic_comparison.png: Basic RDF comparison
    - validation_results.csv: Numerical results

    Parameters
    ----------
    output_dir : str or Path
        Output directory.
    n_images : int
        Number of synthetic images per data type.
    n_bacteria : int
        Bacteria per image.
    image_size : tuple
        Image dimensions.
    n_clusters : int
        Number of clusters for clustered data.
    cluster_std : float
        Cluster spread in pixels.
    min_distance : float
        Minimum distance for repulsive data.
    verbose : bool
        Print progress.

    Returns
    -------
    Path
        Output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("RDF Validation: Poisson vs Clustered vs Repulsive")
        print("=" * 60)

    # =========================================================================
    # 1. Generate example data and plot comparison
    # =========================================================================
    if verbose:
        print("\n1. Generating example synthetic data...")

    df_poisson = generate_synthetic_bacteria(
        n_bacteria=n_bacteria,
        image_size=image_size,
        seed=42,
    )

    df_clustered = generate_clustered_bacteria(
        n_bacteria=n_bacteria,
        image_size=image_size,
        n_clusters=n_clusters,
        cluster_std=cluster_std,
        seed=42,
    )

    df_repulsive = generate_repulsive_bacteria(
        n_bacteria=n_bacteria,
        image_size=image_size,
        min_distance=min_distance,
        seed=42,
    )

    # Plot all three data types in same style as original
    plot_all_synthetic_data_types(
        df_poisson, df_clustered, df_repulsive,
        save_path=output_dir / "synthetic_data_example.png",
    )

    if verbose:
        print(f"   Saved: synthetic_data_example.png")

    # =========================================================================
    # 2. Run Poisson validation
    # =========================================================================
    if verbose:
        print("\n2. Running POISSON validation...")

    results_poisson = run_null_model_validation(
        n_images=n_images,
        n_bacteria=n_bacteria,
        image_size=image_size,
        data_type="poisson",
        verbose=verbose,
    )

    plot_validation_results(
        results_poisson,
        save_path=output_dir / "validation_rdf_poisson.png",
    )

    if verbose:
        print(f"   Saved: validation_rdf_poisson.png")

    # =========================================================================
    # 3. Run Clustered validation
    # =========================================================================
    if verbose:
        print("\n3. Running CLUSTERED validation...")

    results_clustered = run_null_model_validation(
        n_images=n_images,
        n_bacteria=n_bacteria,
        image_size=image_size,
        data_type="clustered",
        n_clusters=n_clusters,
        cluster_std=cluster_std,
        verbose=verbose,
    )

    plot_validation_results(
        results_clustered,
        save_path=output_dir / "validation_rdf_clustered.png",
    )

    if verbose:
        print(f"   Saved: validation_rdf_clustered.png")

    # =========================================================================
    # 4. Run Repulsive validation
    # =========================================================================
    if verbose:
        print("\n4. Running REPULSIVE validation...")

    results_repulsive = run_null_model_validation(
        n_images=n_images,
        n_bacteria=n_bacteria,
        image_size=image_size,
        data_type="repulsive",
        min_distance=min_distance,
        verbose=verbose,
    )

    plot_validation_results(
        results_repulsive,
        save_path=output_dir / "validation_rdf_repulsive.png",
    )

    if verbose:
        print(f"   Saved: validation_rdf_repulsive.png")

    # =========================================================================
    # 5. Plot comparisons
    # =========================================================================
    if verbose:
        print("\n5. Creating comparison plots...")

    # All RDF types comparison (3 panels)
    plot_all_rdf_types_comparison(
        results_poisson, results_clustered, results_repulsive,
        save_path=output_dir / "validation_rdf_comparison.png",
    )

    if verbose:
        print(f"   Saved: validation_rdf_comparison.png")

    # Basic RDF comparison (single panel)
    plot_all_data_types_comparison(
        results_poisson, results_clustered, results_repulsive,
        rdf_type="basic",
        save_path=output_dir / "validation_rdf_basic_comparison.png",
    )

    if verbose:
        print(f"   Saved: validation_rdf_basic_comparison.png")

    # =========================================================================
    # 6. Save CSV
    # =========================================================================
    csv_data = {"r_um": results_poisson["r_um"]}

    for rdf_type in ["basic", "nematic", "body"]:
        for data_type, results in [("poisson", results_poisson),
                                    ("clustered", results_clustered),
                                    ("repulsive", results_repulsive)]:
            if rdf_type in results:
                csv_data[f"g_mean_{data_type}_{rdf_type}"] = results[rdf_type]["g_mean"]
                csv_data[f"g_se_{data_type}_{rdf_type}"] = results[rdf_type]["g_se"]

    csv_path = output_dir / "validation_results.csv"
    pd.DataFrame(csv_data).to_csv(csv_path, index=False)

    if verbose:
        print(f"   Saved: validation_results.csv")
        print("\n" + "=" * 60)
        print(f"Done! Results in: {output_dir}")
        print("=" * 60)
        print("\nSUMMARY:")
        print("-" * 40)
        print("Poisson (random):  Expected g(r) ≈ 1.0")
        print("Clustered:         Expected g(r) > 1.0 at small r")
        print("Repulsive:         Expected g(r) < 1.0 at small r")
        print("-" * 40)

    return output_dir