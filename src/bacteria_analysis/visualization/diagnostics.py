# """
# Diagnostic visualization functions for RDF analysis.
#
# This module provides functions for creating diagnostic plots that help
# verify the correctness of RDF computations and visualize the methodology.
#
# Main functions:
# - plot_body_rdf_diagnostic: Visualize 3-point body RDF with annulus
# - plot_nematic_rdf_diagnostic: Visualize orientation-weighted RDF with cosine similarity
# """
# from __future__ import annotations
#
# from pathlib import Path
#
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from matplotlib.patches import Circle, Wedge
# from matplotlib.collections import LineCollection
# from scipy.spatial import cKDTree
#
# from bacteria_analysis.config import PIXEL_SIZE_UM
#
#
# def plot_body_rdf_diagnostic(
#     image: np.ndarray,
#     df: pd.DataFrame,
#     *,
#     center_idx: int | None = None,
#     r_inner_um: float = 5.0,
#     r_outer_um: float = 15.0,
#     pixel_size: float = PIXEL_SIZE_UM,
#     save_path: str | Path | None = None,
#     figsize: tuple[float, float] = (12, 12),
# ) -> plt.Figure:
#     """
#     Visualize Body RDF (3-point) methodology.
#
#     Shows:
#     - Center bacterium with its 3 body points (green)
#     - Annulus ring [r_inner, r_outer]
#     - All neighbors in the annulus with their 3 body points (colored)
#     - Points inside annulus highlighted
#     """
#     from bacteria_analysis.analysis.rdf_body import build_body_points
#
#     H, W = image.shape[:2]
#
#     # Build 3 body points per bacterium
#     centroids_rc, points_rc, point_owner = build_body_points(df)
#     N = len(centroids_rc)
#
#     if N < 2:
#         raise ValueError("Need at least 2 bacteria")
#
#     # Select center bacterium
#     if center_idx is None:
#         r_outer_px = r_outer_um / pixel_size
#         valid_centers = []
#         for i in range(N):
#             r, c = centroids_rc[i]
#             if r > r_outer_px and r < H - r_outer_px and c > r_outer_px and c < W - r_outer_px:
#                 valid_centers.append(i)
#         if valid_centers:
#             center_idx = np.random.choice(valid_centers)
#         else:
#             center_idx = 0
#
#     center_idx = min(center_idx, N - 1)
#     center_rc = centroids_rc[center_idx]
#     center_yx = center_rc
#
#     # Convert radii to pixels
#     r_inner_px = r_inner_um / pixel_size
#     r_outer_px = r_outer_um / pixel_size
#
#     # Find all bacteria with centroids potentially in range
#     distances = np.linalg.norm(centroids_rc - center_rc, axis=1)
#
#     # Get points of center bacterium
#     center_points_mask = point_owner == center_idx
#     center_points = points_rc[center_points_mask]
#
#     # Create figure
#     fig, ax = plt.subplots(figsize=figsize)
#     ax.imshow(image, cmap='gray', origin='upper')
#
#     # Draw annulus
#     circle_inner = Circle((center_yx[1], center_yx[0]), r_inner_px,
#                           fill=False, edgecolor='cyan', linewidth=2, linestyle='--')
#     circle_outer = Circle((center_yx[1], center_yx[0]), r_outer_px,
#                           fill=False, edgecolor='cyan', linewidth=2, linestyle='-')
#     ax.add_patch(circle_inner)
#     ax.add_patch(circle_outer)
#
#     # Fill annulus with semi-transparent color
#     annulus = Wedge((center_yx[1], center_yx[0]), r_outer_px, 0, 360,
#                     width=r_outer_px - r_inner_px,
#                     facecolor='cyan', alpha=0.15, edgecolor='none')
#     ax.add_patch(annulus)
#
#     # Process each neighbor
#     colors_in = 'red'
#     colors_out = 'yellow'
#
#     for i in range(N):
#         if i == center_idx:
#             continue
#
#         bac_points_mask = point_owner == i
#         bac_points = points_rc[bac_points_mask]
#
#         if len(bac_points) == 0:
#             continue
#
#         # Check which points are in annulus
#         point_distances = np.linalg.norm(bac_points - center_rc, axis=1)
#         in_annulus = (point_distances >= r_inner_px) & (point_distances < r_outer_px)
#
#         if distances[i] > r_outer_px + 50:
#             continue
#
#         # Draw points
#         for j, (pt, is_in) in enumerate(zip(bac_points, in_annulus)):
#             color = colors_in if is_in else colors_out
#             size = 80 if is_in else 40
#             ax.scatter(pt[1], pt[0], c=color, s=size, edgecolors='black', linewidths=0.5, zorder=3)
#
#         # Draw lines connecting the 3 points
#         if len(bac_points) == 3:
#             line_color = 'red' if any(in_annulus) else 'gray'
#             alpha = 0.8 if any(in_annulus) else 0.3
#             ax.plot([bac_points[0, 1], bac_points[2, 1]], [bac_points[0, 0], bac_points[2, 0]], color=line_color, linewidth=1.5, alpha=alpha, zorder=2)
#
#     # Draw center bacterium (green, on top)
#     for pt in center_points:
#         ax.scatter(pt[1], pt[0], c='lime', s=120, edgecolors='black', linewidths=2, zorder=5)
#
#     if len(center_points) == 3:
#         ax.plot([center_points[0, 1], center_points[2, 1]], [center_points[0, 0], center_points[2, 0]], color='lime', linewidth=3, zorder=4)
#
#     # Mark centroid
#     ax.scatter(center_yx[1], center_yx[0], c='white', s=50, marker='+', linewidths=2, zorder=6)
#
#     # Legend
#     ax.scatter([], [], c='lime', s=100, label='Center bacterium (3 points)')
#     ax.scatter([], [], c='red', s=60, label='Neighbor points IN annulus')
#     ax.scatter([], [], c='yellow', s=40, label='Neighbor points OUT of annulus')
#     ax.legend(loc='upper right', fontsize=10)
#
#     ax.set_title(
#         f"Body RDF (3-Point) Diagnostic\n"
#         f"Center ID: {center_idx} | Annulus: [{r_inner_um:.1f}, {r_outer_um:.1f}] μm",
#         fontsize=14
#     )
#     ax.axis('off')
#
#     fig.tight_layout()
#
#     if save_path:
#         Path(save_path).parent.mkdir(parents=True, exist_ok=True)
#         fig.savefig(save_path, dpi=200, bbox_inches='tight')
#         plt.close(fig)
#
#     return fig
#
#
# def plot_nematic_rdf_diagnostic(
#     image: np.ndarray,
#     df: pd.DataFrame,
#     *,
#     center_idx: int | None = None,
#     r_inner_um: float = 5.0,
#     r_outer_um: float = 15.0,
#     pixel_size: float = PIXEL_SIZE_UM,
#     arrow_scale: float = 0.6,
#     save_path: str | Path | None = None,
#     figsize: tuple[float, float] = (14, 12),
# ) -> plt.Figure:
#     """
#     Visualize Nematic RDF (Cosine Similarity) methodology.
#
#     Shows:
#     - Center bacterium with orientation vector (GREEN)
#     - Annulus ring [r_inner, r_outer]
#     - All neighbors in annulus with orientation vectors colored by |cos(θ)|
#       - Blue = aligned (|cos| ≈ 1)
#       - Red = perpendicular (|cos| ≈ 0)
#     """
#     H, W = image.shape[:2]
#
#     # Extract data
#     centroids = np.column_stack([
#         df["centroid-1"].to_numpy(),  # x (col)
#         df["centroid-0"].to_numpy(),  # y (row)
#     ])
#     thetas = df["orientation"].to_numpy()
#     lengths = df["major_axis_length"].to_numpy()
#
#     N = len(centroids)
#     if N < 2:
#         raise ValueError("Need at least 2 bacteria")
#
#     # Unit vectors for orientation
#     u_dx = np.sin(thetas)
#     u_dy = np.cos(thetas)
#     unit_vecs = np.column_stack([u_dx, u_dy])
#
#     # Arrow vectors (for display)
#     arrow_dx = u_dx * lengths * arrow_scale
#     arrow_dy = u_dy * lengths * arrow_scale
#
#     # Convert radii to pixels
#     r_inner_px = r_inner_um / pixel_size
#     r_outer_px = r_outer_um / pixel_size
#
#     # Select center bacterium
#     if center_idx is None:
#         valid_centers = []
#         for i in range(N):
#             x, y = centroids[i]
#             if (r_outer_px < x < W - r_outer_px and r_outer_px < y < H - r_outer_px):
#                 valid_centers.append(i)
#         if valid_centers:
#             center_idx = np.random.choice(valid_centers)
#         else:
#             center_idx = 0
#
#     center_idx = min(center_idx, N - 1)
#     center_xy = centroids[center_idx]
#     center_unit_vec = unit_vecs[center_idx]
#
#     # Find neighbors in annulus
#     distances = np.linalg.norm(centroids - center_xy, axis=1)
#     in_annulus = (distances >= r_inner_px) & (distances < r_outer_px)
#     in_annulus[center_idx] = False
#
#     neighbor_indices = np.where(in_annulus)[0]
#
#     # Compute cosine similarity for neighbors
#     if len(neighbor_indices) > 0:
#         neighbor_unit_vecs = unit_vecs[neighbor_indices]
#         cos_sim = np.dot(neighbor_unit_vecs, center_unit_vec)
#         abs_cos_sim = np.abs(cos_sim)
#     else:
#         abs_cos_sim = np.array([])
#
#     # Create figure
#     fig, ax = plt.subplots(figsize=figsize)
#     ax.imshow(image, cmap='gray', origin='upper')
#
#     # Draw annulus
#     circle_inner = Circle((center_xy[0], center_xy[1]), r_inner_px,
#                           fill=False, edgecolor='white', linewidth=2, linestyle='--')
#     circle_outer = Circle((center_xy[0], center_xy[1]), r_outer_px,
#                           fill=False, edgecolor='white', linewidth=2, linestyle='-')
#     ax.add_patch(circle_inner)
#     ax.add_patch(circle_outer)
#
#     # Fill annulus
#     annulus = Wedge((center_xy[0], center_xy[1]), r_outer_px, 0, 360,
#                     width=r_outer_px - r_inner_px,
#                     facecolor='white', alpha=0.1, edgecolor='none')
#     ax.add_patch(annulus)
#
#     # Draw neighbors in annulus with colored arrows
#     if len(neighbor_indices) > 0:
#         q = ax.quiver(
#             centroids[neighbor_indices, 0],
#             centroids[neighbor_indices, 1],
#             arrow_dx[neighbor_indices],
#             arrow_dy[neighbor_indices],
#             abs_cos_sim,
#             cmap='coolwarm_r',
#             clim=(0, 1),
#             angles='xy', scale_units='xy', scale=1.0,
#             pivot='mid', width=0.004, headwidth=3, headlength=4,
#             zorder=3
#         )
#
#         cbar = plt.colorbar(q, ax=ax, shrink=0.6, pad=0.02)
#         cbar.set_label('|cos(θ)| alignment\n(Blue=Aligned, Red=Perpendicular)', fontsize=11)
#
#     # Draw bacteria outside annulus (faded)
#     outside = ~in_annulus & (distances < r_outer_px * 2)
#     outside[center_idx] = False
#     if np.any(outside):
#         ax.quiver(
#             centroids[outside, 0],
#             centroids[outside, 1],
#             arrow_dx[outside],
#             arrow_dy[outside],
#             color='gray', alpha=0.3,
#             angles='xy', scale_units='xy', scale=1.0,
#             pivot='mid', width=0.003, headwidth=3,
#             zorder=1
#         )
#
#     # Draw center bacterium (GREEN, on top)
#     ax.quiver(
#         center_xy[0], center_xy[1],
#         arrow_dx[center_idx] * 1.2,
#         arrow_dy[center_idx] * 1.2,
#         color='lime',
#         angles='xy', scale_units='xy', scale=1.0,
#         pivot='mid', width=0.006, headwidth=4, headlength=5,
#         zorder=5
#     )
#
#     # Mark center point
#     ax.scatter(center_xy[0], center_xy[1], c='lime', s=80, edgecolors='black', linewidths=2, zorder=6)
#
#     # Statistics text
#     if len(neighbor_indices) > 0:
#         mean_alignment = np.mean(abs_cos_sim)
#         stats_text = (
#             f"Neighbors in annulus: {len(neighbor_indices)}\n"
#             f"Mean |cos(θ)|: {mean_alignment:.3f}\n"
#             f"(Random expectation: {2/np.pi:.3f})"
#         )
#         ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11, verticalalignment='top',
#                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
#
#     ax.set_title(
#         f"Nematic RDF (Cosine Similarity) Diagnostic\n"
#         f"Center ID: {center_idx} | Annulus: [{r_inner_um:.1f}, {r_outer_um:.1f}] μm",
#         fontsize=14
#     )
#     ax.axis('off')
#
#     fig.tight_layout()
#
#     if save_path:
#         Path(save_path).parent.mkdir(parents=True, exist_ok=True)
#         fig.savefig(save_path, dpi=200, bbox_inches='tight')
#         plt.close(fig)
#
#     return fig
#
#
# def plot_mask_overlay(
#     image: np.ndarray,
#     mask: np.ndarray,
#     *,
#     alpha: float = 0.5,
#     save_path: str | Path | None = None,
# ) -> plt.Figure:
#     """Create RGB overlay of segmentation mask on grayscale image."""
#     from skimage.measure import label as sk_label
#
#     gray = image.astype(np.float32)
#     if gray.max() > 0:
#         gray = gray / gray.max()
#
#     labels = mask.astype(np.int32)
#     if labels.max() <= 1:
#         labels = sk_label(labels > 0)
#
#     max_label = int(labels.max())
#     rng = np.random.RandomState(42)
#     lut = rng.randint(0, 256, size=(max_label + 1, 3), dtype=np.uint8)
#     lut[0] = 0
#
#     colors = lut[np.clip(labels, 0, max_label)]
#     colors_f = colors.astype(np.float32) / 255.0
#
#     gray_rgb = np.stack([gray, gray, gray], axis=-1)
#     mask_fg = (labels > 0)[..., None].astype(np.float32)
#     overlay = (1.0 - mask_fg * alpha) * gray_rgb + (mask_fg * alpha) * colors_f
#     overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)
#
#     fig, ax = plt.subplots(figsize=(10, 10))
#     ax.imshow(overlay)
#     ax.set_title(f"Segmentation Overlay | {max_label} objects")
#     ax.axis("off")
#
#     if save_path:
#         Path(save_path).parent.mkdir(parents=True, exist_ok=True)
#         fig.savefig(save_path, dpi=150)
#         plt.close(fig)
#
#     return fig


"""
Diagnostic visualization functions for RDF analysis.

This module provides functions for creating diagnostic plots that help
verify the correctness of RDF computations and visualize the methodology.

Main functions:
- plot_body_rdf_diagnostic: Visualize 3-point body RDF with annulus
- plot_nematic_rdf_diagnostic: Visualize orientation-weighted RDF with cosine similarity
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

# NOTE: Keep imports minimal; diagnostics should be lightweight.

from bacteria_analysis.config import PIXEL_SIZE_UM


def _apply_center_zoom(
    ax: plt.Axes,
    *,
    center_xy: tuple[float, float],
    r_outer_px: float,
    image_shape: tuple[int, int],
    zoom_factor: float = 1.25,
    pad_px: float = 30.0,
) -> None:
    """Zoom the axes around the selected bacterium.

    We only change the view limits; all artists are still drawn, but
    the saved figure focuses on the local neighborhood.

    Notes
    -----
    These diagnostics use ``imshow(origin='upper')`` so the y-axis is
    inverted (larger y is lower in the image). To preserve the usual
    image orientation after zooming we set ``ylim(y_max, y_min)``.
    """
    H, W = image_shape
    cx, cy = center_xy

    half = float(r_outer_px) * float(zoom_factor) + float(pad_px)

    x_min = max(0.0, cx - half)
    x_max = min(float(W - 1), cx + half)
    y_min = max(0.0, cy - half)
    y_max = min(float(H - 1), cy + half)

    ax.set_xlim(x_min, x_max)
    # origin='upper' => invert y to keep image orientation
    ax.set_ylim(y_max, y_min)


def plot_body_rdf_diagnostic(
    image: np.ndarray,
    df: pd.DataFrame,
    *,
    center_idx: int | None = None,
    r_inner_um: float = 5.0,
    r_outer_um: float = 15.0,
    pixel_size: float = PIXEL_SIZE_UM,
    zoom: bool = True,
    zoom_factor: float = 1.25,
    zoom_pad_px: float = 30.0,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (12, 12),
) -> plt.Figure:
    """
    Visualize Body RDF (3-point) methodology.

    Shows:
    - Center bacterium with its 3 body points (green)
    - Annulus ring [r_inner, r_outer]
    - All neighbors in the annulus with their 3 body points (colored)
    - Points inside annulus highlighted
    """
    from bacteria_analysis.analysis.rdf_body import build_body_points

    H, W = image.shape[:2]

    # Build 3 body points per bacterium
    centroids_rc, points_rc, point_owner = build_body_points(df)
    N = len(centroids_rc)

    if N < 2:
        raise ValueError("Need at least 2 bacteria")

    # Select center bacterium
    if center_idx is None:
        r_outer_px = r_outer_um / pixel_size
        valid_centers = []
        for i in range(N):
            r, c = centroids_rc[i]
            if r > r_outer_px and r < H - r_outer_px and c > r_outer_px and c < W - r_outer_px:
                valid_centers.append(i)
        if valid_centers:
            center_idx = np.random.choice(valid_centers)
        else:
            center_idx = 0

    center_idx = min(center_idx, N - 1)
    center_rc = centroids_rc[center_idx]
    center_yx = center_rc

    # Convert radii to pixels
    r_inner_px = r_inner_um / pixel_size
    r_outer_px = r_outer_um / pixel_size

    # Find all bacteria with centroids potentially in range (used for light pruning)
    distances = np.linalg.norm(centroids_rc - center_rc, axis=1)

    # Get points of center bacterium
    center_points_mask = point_owner == center_idx
    center_points = points_rc[center_points_mask]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, cmap='gray', origin='upper')

    # Draw annulus outlines
    circle_inner = Circle((center_yx[1], center_yx[0]), r_inner_px,
                          fill=False, edgecolor='cyan', linewidth=2, linestyle='--')
    circle_outer = Circle((center_yx[1], center_yx[0]), r_outer_px,
                          fill=False, edgecolor='cyan', linewidth=2, linestyle='-')
    ax.add_patch(circle_inner)
    ax.add_patch(circle_outer)

    # Fill annulus with semi-transparent color
    annulus = Wedge((center_yx[1], center_yx[0]), r_outer_px, 0, 360,
                    width=r_outer_px - r_inner_px,
                    facecolor='cyan', alpha=0.15, edgecolor='none')
    ax.add_patch(annulus)

    # Neighbor point colors
    colors_in = 'red'
    colors_out = 'yellow'

    # Iterate all bacteria and draw their 3 body points (colored by annulus membership)
    for i in range(N):
        if i == center_idx:
            continue

        bac_points_mask = point_owner == i
        bac_points = points_rc[bac_points_mask]

        if len(bac_points) == 0:
            continue

        # Determine which of the 3 points fall inside the annulus
        point_distances = np.linalg.norm(bac_points - center_rc, axis=1)
        in_annulus = (point_distances >= r_inner_px) & (point_distances < r_outer_px)

        # Optional prune: skip very far bacteria to reduce clutter
        if distances[i] > r_outer_px + 50:
            continue

        # Draw the 3 points
        for pt, is_in in zip(bac_points, in_annulus):
            color = colors_in if is_in else colors_out
            size = 80 if is_in else 40
            ax.scatter(pt[1], pt[0], c=color, s=size, edgecolors='black', linewidths=0.5, zorder=3)

        # Draw a line connecting the first and third point (approx. body axis)
        if len(bac_points) == 3:
            line_color = 'red' if any(in_annulus) else 'gray'
            alpha = 0.8 if any(in_annulus) else 0.3
            ax.plot(
                [bac_points[0, 1], bac_points[2, 1]],
                [bac_points[0, 0], bac_points[2, 0]],
                color=line_color,
                linewidth=1.5,
                alpha=alpha,
                zorder=2
            )

    # Draw center bacterium (green, on top)
    for pt in center_points:
        ax.scatter(pt[1], pt[0], c='lime', s=120, edgecolors='black', linewidths=2, zorder=5)

    if len(center_points) == 3:
        ax.plot(
            [center_points[0, 1], center_points[2, 1]],
            [center_points[0, 0], center_points[2, 0]],
            color='lime',
            linewidth=3,
            zorder=4
        )

    # Mark centroid
    ax.scatter(center_yx[1], center_yx[0], c='white', s=50, marker='+', linewidths=2, zorder=6)

    # Legend (dummy points)
    ax.scatter([], [], c='lime', s=100, label='Center bacterium (3 points)')
    ax.scatter([], [], c='red', s=60, label='Neighbor points IN annulus')
    ax.scatter([], [], c='yellow', s=40, label='Neighbor points OUT of annulus')
    ax.legend(loc='upper right', fontsize=10)

    ax.set_title(
        f"Body RDF (3-Point) Diagnostic\n"
        f"Center ID: {center_idx} | Annulus: [{r_inner_um:.1f}, {r_outer_um:.1f}] μm",
        fontsize=14
    )

    # Zoom into the neighborhood around the chosen center bacterium.
    # IMPORTANT: body plotting uses (row, col) internally, but imshow expects x=col, y=row.
    if zoom:
        _apply_center_zoom(
            ax,
            center_xy=(float(center_yx[1]), float(center_yx[0])),  # (x, y)
            r_outer_px=float(r_outer_px),
            image_shape=(H, W),
            zoom_factor=float(zoom_factor),
            pad_px=float(zoom_pad_px),
        )

    ax.axis('off')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_nematic_rdf_diagnostic(
    image: np.ndarray,
    df: pd.DataFrame,
    *,
    center_idx: int | None = None,
    r_inner_um: float = 5.0,
    r_outer_um: float = 15.0,
    pixel_size: float = PIXEL_SIZE_UM,
    arrow_scale: float = 0.6,
    zoom: bool = True,
    zoom_factor: float = 1.25,
    zoom_pad_px: float = 30.0,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (14, 12),
) -> plt.Figure:
    """
    Visualize Nematic RDF (Cosine Similarity) methodology.

    Shows:
    - Center bacterium with orientation vector (GREEN)
    - Annulus ring [r_inner, r_outer]
    - All neighbors in annulus with orientation vectors colored by |cos(θ)|
      - Blue = aligned (|cos| ≈ 1)
      - Red = perpendicular (|cos| ≈ 0)
    """
    H, W = image.shape[:2]

    # Extract data
    centroids = np.column_stack([
        df["centroid-1"].to_numpy(),  # x (col)
        df["centroid-0"].to_numpy(),  # y (row)
    ])
    thetas = df["orientation"].to_numpy()
    lengths = df["major_axis_length"].to_numpy()

    N = len(centroids)
    if N < 2:
        raise ValueError("Need at least 2 bacteria")

    # Unit vectors for orientation
    u_dx = np.sin(thetas)
    u_dy = np.cos(thetas)
    unit_vecs = np.column_stack([u_dx, u_dy])

    # Arrow vectors (for display)
    arrow_dx = u_dx * lengths * arrow_scale
    arrow_dy = u_dy * lengths * arrow_scale

    # Convert radii to pixels
    r_inner_px = r_inner_um / pixel_size
    r_outer_px = r_outer_um / pixel_size

    # Select center bacterium
    if center_idx is None:
        valid_centers = []
        for i in range(N):
            x, y = centroids[i]
            if (r_outer_px < x < W - r_outer_px and r_outer_px < y < H - r_outer_px):
                valid_centers.append(i)
        if valid_centers:
            center_idx = np.random.choice(valid_centers)
        else:
            center_idx = 0

    center_idx = min(center_idx, N - 1)
    center_xy = centroids[center_idx]
    center_unit_vec = unit_vecs[center_idx]

    # Find neighbors in annulus (centroid-to-centroid)
    distances = np.linalg.norm(centroids - center_xy, axis=1)
    in_annulus = (distances >= r_inner_px) & (distances < r_outer_px)
    in_annulus[center_idx] = False

    neighbor_indices = np.where(in_annulus)[0]

    # Compute cosine similarity for neighbors: |u_neighbor · u_center|
    if len(neighbor_indices) > 0:
        neighbor_unit_vecs = unit_vecs[neighbor_indices]
        cos_sim = np.dot(neighbor_unit_vecs, center_unit_vec)
        abs_cos_sim = np.abs(cos_sim)
    else:
        abs_cos_sim = np.array([])

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, cmap='gray', origin='upper')

    # Draw annulus outlines
    circle_inner = Circle((center_xy[0], center_xy[1]), r_inner_px,
                          fill=False, edgecolor='white', linewidth=2, linestyle='--')
    circle_outer = Circle((center_xy[0], center_xy[1]), r_outer_px,
                          fill=False, edgecolor='white', linewidth=2, linestyle='-')
    ax.add_patch(circle_inner)
    ax.add_patch(circle_outer)

    # Fill annulus
    annulus = Wedge((center_xy[0], center_xy[1]), r_outer_px, 0, 360,
                    width=r_outer_px - r_inner_px,
                    facecolor='white', alpha=0.1, edgecolor='none')
    ax.add_patch(annulus)

    # Draw neighbors in annulus with colored arrows
    if len(neighbor_indices) > 0:
        q = ax.quiver(
            centroids[neighbor_indices, 0],
            centroids[neighbor_indices, 1],
            arrow_dx[neighbor_indices],
            arrow_dy[neighbor_indices],
            abs_cos_sim,
            cmap='coolwarm_r',
            clim=(0, 1),
            angles='xy', scale_units='xy', scale=1.0,
            pivot='mid', width=0.004, headwidth=3, headlength=4,
            zorder=3
        )

        cbar = plt.colorbar(q, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label('|cos(θ)| alignment\n(Blue=Aligned, Red=Perpendicular)', fontsize=11)

    # Draw bacteria outside annulus (faded, for context)
    outside = ~in_annulus & (distances < r_outer_px * 2)
    outside[center_idx] = False
    if np.any(outside):
        ax.quiver(
            centroids[outside, 0],
            centroids[outside, 1],
            arrow_dx[outside],
            arrow_dy[outside],
            color='gray', alpha=0.3,
            angles='xy', scale_units='xy', scale=1.0,
            pivot='mid', width=0.003, headwidth=3,
            zorder=1
        )

    # Draw center bacterium (GREEN, on top)
    ax.quiver(
        center_xy[0], center_xy[1],
        arrow_dx[center_idx] * 1.2,
        arrow_dy[center_idx] * 1.2,
        color='lime',
        angles='xy', scale_units='xy', scale=1.0,
        pivot='mid', width=0.006, headwidth=4, headlength=5,
        zorder=5
    )

    # Mark center point
    ax.scatter(center_xy[0], center_xy[1], c='lime', s=80, edgecolors='black', linewidths=2, zorder=6)

    # Statistics text
    if len(neighbor_indices) > 0:
        mean_alignment = np.mean(abs_cos_sim)
        stats_text = (
            f"Neighbors in annulus: {len(neighbor_indices)}\n"
            f"Mean |cos(θ)|: {mean_alignment:.3f}\n"
            f"(Random expectation: {2/np.pi:.3f})"
        )
        ax.text(
            0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    ax.set_title(
        f"Nematic RDF (Cosine Similarity) Diagnostic\n"
        f"Center ID: {center_idx} | Annulus: [{r_inner_um:.1f}, {r_outer_um:.1f}] μm",
        fontsize=14
    )

    # Zoom into the neighborhood around the chosen center bacterium.
    if zoom:
        _apply_center_zoom(
            ax,
            center_xy=(float(center_xy[0]), float(center_xy[1])),
            r_outer_px=float(r_outer_px),
            image_shape=(H, W),
            zoom_factor=float(zoom_factor),
            pad_px=float(zoom_pad_px),
        )

    ax.axis('off')
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)

    return fig


def plot_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.5,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create an RGB overlay of a segmentation mask on a grayscale image."""
    from skimage.measure import label as sk_label

    gray = image.astype(np.float32)
    if gray.max() > 0:
        gray = gray / gray.max()

    labels = mask.astype(np.int32)
    if labels.max() <= 1:
        labels = sk_label(labels > 0)

    max_label = int(labels.max())
    rng = np.random.RandomState(42)
    lut = rng.randint(0, 256, size=(max_label + 1, 3), dtype=np.uint8)
    lut[0] = 0

    colors = lut[np.clip(labels, 0, max_label)]
    colors_f = colors.astype(np.float32) / 255.0

    gray_rgb = np.stack([gray, gray, gray], axis=-1)
    mask_fg = (labels > 0)[..., None].astype(np.float32)
    overlay = (1.0 - mask_fg * alpha) * gray_rgb + (mask_fg * alpha) * colors_f
    overlay = np.clip(overlay * 255, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(overlay)
    ax.set_title(f"Segmentation Overlay | {max_label} objects")
    ax.axis("off")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    return fig

