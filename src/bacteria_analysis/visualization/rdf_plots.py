"""
Visualization functions for RDF analysis.

This module provides consistent, publication-quality plotting functions
for radial distribution functions and related diagnostics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt


# Default style settings
FIGURE_SIZE = (10, 6)
DPI = 150
COLORS = {
    "low": "#2563eb",    # blue
    "mid": "#16a34a",    # green  
    "high": "#dc2626",   # red
    "main": "#1f77b4",   # matplotlib blue
    "reference": "#333333",
}


def plot_rdf(
    r: np.ndarray,
    g: np.ndarray,
    *,
    ax: plt.Axes | None = None,
    label: str | None = None,
    color: str | None = None,
    show_reference: bool = True,
    xlabel: str = "r [μm]",
    ylabel: str = "g(r)",
    title: str | None = None,
) -> plt.Axes:
    """
    Plot a single RDF curve.

    Parameters
    ----------
    r : np.ndarray
        Radial distances.
    g : np.ndarray
        RDF values.
    ax : plt.Axes, optional
        Axes to plot on. If None, creates new figure.
    label : str, optional
        Legend label.
    color : str, optional
        Line color.
    show_reference : bool
        Whether to show g(r)=1 reference line.
    xlabel, ylabel, title : str
        Axis labels and title.

    Returns
    -------
    plt.Axes
        The axes object.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.plot(r, g, label=label, color=color or COLORS["main"], linewidth=1.5)

    if show_reference:
        ax.axhline(1.0, linestyle="--", color=COLORS["reference"], 
                   linewidth=1.0, label="Random (1.0)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    if label:
        ax.legend()

    return ax


def plot_rdf_with_error(
    r: np.ndarray,
    g_mean: np.ndarray,
    g_error: np.ndarray,
    *,
    ax: plt.Axes | None = None,
    label: str | None = None,
    color: str | None = None,
    alpha: float = 0.2,
    show_reference: bool = True,
    xlabel: str = "r [μm]",
    ylabel: str = "g(r)",
    title: str | None = None,
) -> plt.Axes:
    """
    Plot RDF with shaded error region.

    Parameters
    ----------
    r : np.ndarray
        Radial distances.
    g_mean : np.ndarray
        Mean RDF values.
    g_error : np.ndarray
        Error (std or sem) for shading.
    ax, label, color, show_reference, xlabel, ylabel, title
        See plot_rdf.
    alpha : float
        Transparency of error shading.

    Returns
    -------
    plt.Axes
        The axes object.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=FIGURE_SIZE)

    c = color or COLORS["main"]
    
    ax.plot(r, g_mean, label=label, color=c, linewidth=1.5)
    ax.fill_between(r, g_mean - g_error, g_mean + g_error, 
                    color=c, alpha=alpha)

    if show_reference:
        ax.axhline(1.0, linestyle="--", color=COLORS["reference"],
                   linewidth=1.0, label="Random (1.0)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    if label:
        ax.legend()

    return ax


def plot_rdf_by_groups(
    r: np.ndarray,
    groups: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    group_labels: dict[str, str] | None = None,
    title: str | None = None,
    ylabel: str = "g(r)",
    ylim: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot RDF curves for multiple groups (e.g., low/mid/high density).

    Parameters
    ----------
    r : np.ndarray
        Radial distances.
    groups : dict
        Mapping of group name to (g_mean, g_error) tuple.
    group_labels : dict, optional
        Custom labels for each group.
    title : str, optional
        Plot title.
    ylabel : str
        Y-axis label.
    ylim : tuple, optional
        Y-axis limits.
    save_path : str or Path, optional
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The figure object.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    for name, (g_mean, g_error) in groups.items():
        color = COLORS.get(name, None)
        
        if group_labels and name in group_labels:
            label = group_labels[name]
        else:
            label = name.capitalize()
        
        ax.plot(r, g_mean, label=label, color=color, linewidth=1.5)
        ax.fill_between(r, g_mean - g_error, g_mean + g_error,
                        color=color, alpha=0.2)

    ax.axhline(1.0, linestyle="--", color=COLORS["reference"],
               linewidth=1.5, label="Random (1.0)")

    ax.set_xlabel("r [μm]")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if ylim:
        ax.set_ylim(ylim)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=DPI)

    return fig


def plot_bacteria_count_histogram(
    counts: np.ndarray,
    *,
    percentiles: Sequence[float] = (25, 50, 75),
    title: str = "Bacteria Count Distribution",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plot histogram of bacteria counts per image with percentile markers.

    Parameters
    ----------
    counts : np.ndarray
        Array of bacteria counts per image.
    percentiles : sequence of float
        Percentiles to mark (default: 25, 50, 75).
    title : str
        Plot title.
    save_path : str or Path, optional
        If provided, save figure to this path.

    Returns
    -------
    plt.Figure
        The figure object.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(counts, bins=40, color='gray', alpha=0.7, edgecolor='white')

    colors = ['blue', 'green', 'red']
    p_values = np.percentile(counts, percentiles)
    
    for p, val, color in zip(percentiles, p_values, colors):
        ax.axvline(val, linestyle="--", color=color, linewidth=2,
                   label=f"Q{p:.0f} = {val:.1f}")

    ax.set_xlabel("N (bacteria per image)")
    ax.set_ylabel("Count")
    ax.set_title(f"{title} | n={len(counts)} images")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=DPI)

    return fig


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = DPI) -> None:
    """
    Save a figure with proper directory creation.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    path : str or Path
        Output path.
    dpi : int
        Resolution.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# RDF by Density Percentiles
# =============================================================================

def plot_bacteria_count_histogram(
        counts: np.ndarray,
        *,
        set_name: str = "",
        percentiles: tuple[float, float] = (25, 75),
        save_path: str | Path | None = None,
        figsize: tuple[float, float] = (10, 6),
) -> plt.Figure:
    """
    Plot histogram of bacteria counts with percentile markers.

    Parameters
    ----------
    counts : np.ndarray
        Array of bacteria counts per image.
    set_name : str
        Dataset name for title.
    percentiles : tuple
        (low, high) percentiles to mark.
    save_path : str or Path, optional
        If provided, save figure.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    p_low, p_high = percentiles
    q_low, q_mid, q_high = np.percentile(counts, [p_low, 50, p_high])

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(counts, bins=40, color='gray', alpha=0.7, edgecolor='white')

    ax.axvline(q_low, color=COLORS["low"], linestyle='--', linewidth=2,
               label=f'P{p_low:.0f} = {q_low:.0f}')
    ax.axvline(q_mid, color=COLORS["mid"], linestyle='--', linewidth=2,
               label=f'P50 = {q_mid:.0f}')
    ax.axvline(q_high, color=COLORS["high"], linestyle='--', linewidth=2,
               label=f'P{p_high:.0f} = {q_high:.0f}')

    ax.set_xlabel('Bacteria count per image', fontsize=12)
    ax.set_ylabel('Number of images', fontsize=12)
    ax.set_title(
        f'Bacteria Count Distribution\n'
        f'Dataset: {set_name} | Total Images: {len(counts)}',
        fontsize=14
    )
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig


def plot_rdf_by_density(
        r_um: np.ndarray,
        groups: dict[str, tuple[np.ndarray, np.ndarray]],
        *,
        rdf_type: str = "basic",
        set_name: str = "",
        total_images: int = 0,
        save_path: str | Path | None = None,
        figsize: tuple[float, float] = FIGURE_SIZE,
) -> plt.Figure:
    """
    Plot RDF curves grouped by density with SE shading.

    Parameters
    ----------
    r_um : np.ndarray
        Radii in microns.
    groups : dict
        {group_name: (g_mean, g_se)} for "low", "mid", "high".
    rdf_type : str
        Type of RDF for label ("basic", "nematic", "body").
    set_name : str
        Dataset name for title.
    total_images : int
        Total number of images.
    save_path : str or Path, optional
        If provided, save figure.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    labels = {"low": "Low", "mid": "Mid", "high": "High"}

    for group_name in ["low", "mid", "high"]:
        if group_name not in groups:
            continue

        g_mean, g_se, n_images = groups[group_name]
        color = COLORS[group_name]
        label = f"{labels[group_name]} (n={n_images})"

        ax.plot(r_um, g_mean, color=color, linewidth=1.5, label=label)
        ax.fill_between(r_um, g_mean - g_se, g_mean + g_se, color=color, alpha=0.2)

    ax.axhline(1.0, color='#333333', linestyle='--', linewidth=1.5, label='Random (1.0)')

    ax.set_xlabel('r [μm]', fontsize=12)

    y_labels = {
        "basic": "g(r)",
        "nematic": "g(r) (Nematic / Cosine Similarity)",
        "body": "g(r) (Body / 3-point)",
    }
    ax.set_ylabel(y_labels.get(rdf_type, "g(r)"), fontsize=12)

    titles = {
        "basic": "Basic (Centroid) RDF",
        "nematic": "Nematic (Orientation-Weighted) RDF",
        "body": "Body (3-Point) RDF",
    }
    ax.set_title(
        f'{titles.get(rdf_type, rdf_type)} by Density\n'
        f'Dataset: {set_name} | Total Images: {total_images}',
        fontsize=14
    )

    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig
