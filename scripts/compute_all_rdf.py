#!/usr/bin/env python
"""
Compute all RDF types (Basic, Nematic, Body) grouped by bacteria density percentiles.

Creates:
1. Histogram of bacteria counts per image with percentile markers
2. Three RDF plots (one per RDF type) with Low/Mid/High density curves + SE

Usage:
    python scripts/compute_all_rdf.py --set_name my_experiment
    python scripts/compute_all_rdf.py --set_name my_experiment --percentiles 25 75 --r_max_um 40
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple
from bacteria_analysis.config import DATA_DIR, PIXEL_SIZE_UM
from bacteria_analysis.io import load_regionprops, get_image_shape, list_regionprops_files, list_images
from bacteria_analysis.analysis import compute_rdf, compute_nematic_rdf, compute_body_rdf

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# =============================================================================
# FONT SETTINGS
# =============================================================================

FONT_SETTINGS = {
    'font.size': 20,           # ברירת מחדל לכל הטקסט
    'axes.titlesize': 20,      # כותרת הגרף
    'axes.labelsize': 20,      # תוויות הצירים (x, y labels)
    'xtick.labelsize': 14,     # מספרים על ציר x
    'ytick.labelsize': 14,     # מספרים על ציר y
    'legend.fontsize': 14,     # גודל טקסט ב-legend
    'figure.titlesize': 20,    # כותרת ראשית (suptitle)
}

plt.rcParams.update(FONT_SETTINGS)


# =============================================================================
# Plotting Style
# =============================================================================

COLORS = {"low": "#2563eb", "mid": "#16a34a", "high": "#dc2626"}
FIGURE_SIZE = (10, 7)
DPI = 150


def plot_histogram(
        counts: np.ndarray,
        percentiles: Tuple[float, float],
        set_name: str,
        save_path: Path,
) -> None:
    """Plot histogram of bacteria counts with percentile markers."""
    p_low, p_high = percentiles
    q_low, q_mid, q_high = np.percentile(counts, [p_low, 50, p_high])

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    ax.hist(counts, bins=40, color='gray', alpha=0.7, edgecolor='white')

    # Percentile lines
    ax.axvline(q_low, color=COLORS["low"], linestyle='--', linewidth=2.5,
               label=f'P{p_low:.0f} = {q_low:.0f}')
    ax.axvline(q_mid, color=COLORS["mid"], linestyle='--', linewidth=2.5,
               label=f'P50 = {q_mid:.0f}')
    ax.axvline(q_high, color=COLORS["high"], linestyle='--', linewidth=2.5,
               label=f'P{p_high:.0f} = {q_high:.0f}')

    ax.set_xlabel("Bacteria count per image")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Bacteria Count Distribution\nDataset: {set_name} | Total Images: {len(counts)}")
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved histogram: {save_path.name}")


def plot_rdf_by_density(
        r_um: np.ndarray,
        groups: Dict[str, Tuple[np.ndarray, np.ndarray]],  # {group: (mean, se)}
        n_images: Dict[str, int],
        rdf_type: str,
        set_name: str,
        total_images: int,
        save_path: Path,
        y_label: str = "g(r)",
) -> None:
    """Plot RDF curves grouped by density with SE shading."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    for group_name in ["low", "mid", "high"]:
        if group_name not in groups:
            continue

        g_mean, g_se = groups[group_name]
        n = n_images.get(group_name, 0)

        label = f"{group_name.capitalize()} (n={n})"
        color = COLORS[group_name]

        ax.plot(r_um, g_mean, color=color, linewidth=2.5, label=label)
        ax.fill_between(r_um, g_mean - g_se, g_mean + g_se, color=color, alpha=0.2)

    # Reference line
    ax.axhline(1.0, linestyle='--', color='#333333', linewidth=2, label='Random (1.0)')

    ax.set_xlabel(r"$r$ [μm]")
    ax.set_ylabel(y_label)
    ax.set_title(f"{rdf_type} RDF by Density\nDataset: {set_name} | Total Images: {total_images}")
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {rdf_type} RDF plot: {save_path.name}")


# =============================================================================
# Main Processing
# =============================================================================

def assign_group(n: int, q_low: float, q_high: float) -> str:
    """Assign image to density group based on bacteria count."""
    if n <= q_low:
        return "low"
    elif n > q_high:
        return "high"
    return "mid"


def compute_rdf_for_image(
        df: pd.DataFrame,
        image_shape: Tuple[int, int],
        rdf_type: str,
        r_max_um: float,
        dr_um: float,
        r_min_um: float,
) -> Tuple[np.ndarray, np.ndarray] | None:
    """Compute RDF for a single image. Returns (r, g) or None on failure."""
    try:
        r_max_px = r_max_um / PIXEL_SIZE_UM
        dr_px = dr_um / PIXEL_SIZE_UM
        r_min_px = r_min_um / PIXEL_SIZE_UM if r_min_um else None

        if rdf_type == "basic":
            r, g, _ = compute_rdf(
                df, image_shape,
                dr=dr_px, r_max=r_max_px, pixel_size=PIXEL_SIZE_UM,
                edge_mode="guard", r_min=r_min_px,
            )
        elif rdf_type == "nematic":
            r, g, _ = compute_nematic_rdf(
                df, image_shape,
                dr=dr_px, r_max=r_max_px, pixel_size=PIXEL_SIZE_UM,
                edge_mode="guard", r_min=r_min_px,
            )
        elif rdf_type == "body":
            r, g, _ = compute_body_rdf(
                df, image_shape,
                r_max_um=r_max_um, dr_um=dr_um, r_min_um=r_min_um,
                edge_mode="guard", membership="fraction",
            )
        else:
            return None

        return r, g

    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Compute all RDF types by density percentiles")

    parser.add_argument("--set_name", required=True, help="Dataset folder name")
    parser.add_argument("--r_max_um", type=float, default=40.0, help="Max radius [μm]")
    parser.add_argument("--dr_um", type=float, default=0.5, help="Bin width [μm]")
    parser.add_argument("--r_min_um", type=float, default=3.5, help="Min radius [μm]")
    parser.add_argument("--percentiles", type=float, nargs=2, default=[25, 75],
                        help="Low and high percentiles (default: 25 75)")
    parser.add_argument("--output_dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--max_images", type=int, default=None, help="Limit images (for testing)")
    parser.add_argument("--rdf_types", nargs="+", default=["basic", "nematic", "body"],
                        choices=["basic", "nematic", "body"], help="RDF types to compute")

    args = parser.parse_args()

    # Paths
    raw_dir = DATA_DIR / "raw" / args.set_name
    props_dir = DATA_DIR / "features" / args.set_name
    output_dir = args.output_dir or DATA_DIR / "rdf_analysis" / args.set_name
    output_dir.mkdir(parents=True, exist_ok=True)

    p_low, p_high = args.percentiles

    print(f"=" * 60)
    print(f"RDF Analysis: {args.set_name}")
    print(f"=" * 60)
    print(f"Percentiles: {p_low}% / {p_high}%")
    print(f"Radius range: [{args.r_min_um}, {args.r_max_um}] μm")
    print(f"RDF types: {', '.join(args.rdf_types)}")
    print()

    # ==========================================================================
    # Pass 1: Count bacteria per image
    # ==========================================================================
    print("Pass 1: Counting bacteria per image...")

    props_files = list(list_regionprops_files(props_dir))
    if args.max_images:
        props_files = props_files[:args.max_images]

    image_data: List[Dict] = []

    for csv_path in props_files:
        stem = csv_path.stem.replace("_props", "")

        # Find raw image for shape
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
            if len(df) < 2:
                continue

            shape = get_image_shape(raw_path)

            image_data.append({
                "stem": stem,
                "props_path": csv_path,
                "raw_path": raw_path,
                "shape": shape,
                "n_bacteria": len(df),
                "df": df,
            })
        except Exception:
            continue

    if not image_data:
        print("Error: No valid images found!")
        sys.exit(1)

    # Compute percentiles
    counts = np.array([d["n_bacteria"] for d in image_data])
    q_low, q_high = np.percentile(counts, [p_low, p_high])

    print(f"  Found {len(image_data)} valid images")
    print(f"  Bacteria counts: min={counts.min()}, max={counts.max()}, median={np.median(counts):.0f}")
    print(f"  Q{p_low:.0f}={q_low:.0f}, Q{p_high:.0f}={q_high:.0f}")
    print()

    # Assign groups
    for d in image_data:
        d["group"] = assign_group(d["n_bacteria"], q_low, q_high)

    # ==========================================================================
    # Save histogram
    # ==========================================================================
    print("Saving histogram...")
    plot_histogram(
        counts, (p_low, p_high), args.set_name,
        output_dir / "bacteria_count_histogram.png"
    )
    print()

    # ==========================================================================
    # Pass 2: Compute RDFs
    # ==========================================================================
    for rdf_type in args.rdf_types:
        print(f"Computing {rdf_type.upper()} RDF...")

        groups: Dict[str, List[np.ndarray]] = {"low": [], "mid": [], "high": []}
        r_ref = None

        for i, d in enumerate(image_data):
            result = compute_rdf_for_image(
                d["df"], d["shape"], rdf_type,
                args.r_max_um, args.dr_um, args.r_min_um,
            )

            if result is None:
                continue

            r, g = result

            if r_ref is None:
                r_ref = r
            elif len(g) != len(r_ref):
                continue

            groups[d["group"]].append(g)

            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(image_data)} images...")

        if r_ref is None:
            print(f"  No valid data for {rdf_type}")
            continue

        # Aggregate
        aggregated = {}
        n_images = {}

        for group_name in ["low", "mid", "high"]:
            if not groups[group_name]:
                continue

            g_stack = np.vstack(groups[group_name])
            n = g_stack.shape[0]
            n_images[group_name] = n

            g_mean = np.nanmean(g_stack, axis=0)
            g_std = np.nanstd(g_stack, axis=0, ddof=1)
            g_se = g_std / np.sqrt(n)

            aggregated[group_name] = (g_mean, g_se)

        # Plot
        y_labels = {
            "basic": r"$g(r)$",
            "nematic": r"$g(r)$ (Nematic)",
            "body": r"$g(r)$ (Body / 3-point)",
        }

        plot_rdf_by_density(
            r_ref, aggregated, n_images,
            rdf_type=rdf_type.capitalize(),
            set_name=args.set_name,
            total_images=len(image_data),
            save_path=output_dir / f"{rdf_type}_rdf_by_density.png",
            y_label=y_labels.get(rdf_type, "g(r)"),
        )

        # Save CSV
        csv_data = {"r_um": r_ref}
        for group_name in ["low", "mid", "high"]:
            if group_name in aggregated:
                g_mean, g_se = aggregated[group_name]
                csv_data[f"g_mean_{group_name}"] = g_mean
                csv_data[f"g_se_{group_name}"] = g_se
                csv_data[f"n_images_{group_name}"] = n_images[group_name]

        pd.DataFrame(csv_data).to_csv(output_dir / f"{rdf_type}_rdf_by_density.csv", index=False)
        print()

    print(f"=" * 60)
    print(f"Done! Results saved to: {output_dir}")
    print(f"=" * 60)


if __name__ == "__main__":
    main()