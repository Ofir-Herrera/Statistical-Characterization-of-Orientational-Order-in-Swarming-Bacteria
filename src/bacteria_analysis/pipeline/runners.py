"""
Pipeline runners for batch processing.

This module provides high-level functions for running the complete
analysis pipeline on folders of images.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from bacteria_analysis.config import (
    PIXEL_SIZE_UM,
    RDF_DR,
    RDF_MAX_RADIUS,
    RDF_R_MIN_UM,
    DATA_DIR
)

from bacteria_analysis.segmentation import segment_folder
from bacteria_analysis.features import process_folder
from bacteria_analysis.io import (
    load_regionprops,
    list_regionprops_files,
    get_image_shape,
    ensure_directory,
)

from bacteria_analysis.analysis import compute_rdf, compute_nematic_rdf, compute_body_rdf
from bacteria_analysis.visualization import (
    plot_bacteria_count_histogram,
    plot_rdf_by_density,
)


def compute_rdf_batch(
    raw_dir: Path,
    tables_dir: Path,
    output_dir: Path,
    *,
    pixel_size: float | None = None,
    dr: float | None = None,
    r_max: float | None = None,
    r_min: float | None = None,
    edge_mode: str = "guard",
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Compute RDF for all images in a folder and aggregate results.
    
    Parameters
    ----------
    raw_dir : Path
        Directory containing raw images (for image shapes).
    tables_dir : Path
        Directory containing regionprops CSV files.
    output_dir : Path
        Directory for output files.
    pixel_size : float, optional
        Microns per pixel. Default: config value.
    dr : float, optional
        Bin width in pixels. Default: config value.
    r_max : float, optional
        Maximum radius in pixels. Default: config value.
    r_min : float, optional
        Minimum radius in μm. Default: config value.
    edge_mode : str
        Edge correction mode.
    verbose : bool
        Whether to print progress.
        
    Returns
    -------
    r : np.ndarray
        Radial distances in μm.
    g_mean : np.ndarray
        Mean g(r).
    g_std : np.ndarray
        Standard deviation of g(r).
    meta : dict
        Aggregated metadata.
    """
    # Use config defaults
    px_size = pixel_size or PIXEL_SIZE_UM
    dr_px = dr or RDF_DR
    r_max_px = r_max or RDF_MAX_RADIUS
    r_min_um = r_min or RDF_R_MIN_UM
    r_min_px = r_min_um / px_size if r_min_um else None
    
    ensure_directory(output_dir)
    
    table_files = list(list_regionprops_files(tables_dir))
    if not table_files:
        raise ValueError(f"No regionprops files found in {tables_dir}")
    
    if verbose:
        print(f"[RDF] Processing {len(table_files)} images")
    
    all_r = []
    all_g = []
    
    for csv_path in table_files:
        stem = csv_path.stem
        if stem.endswith("_props"):
            image_stem = stem[:-6]
        else:
            image_stem = stem
        
        # Find corresponding raw image
        raw_path = raw_dir / f"{image_stem}.tif"
        if not raw_path.exists():
            raw_path = raw_dir / f"{image_stem}.tiff"
        
        if not raw_path.exists():
            if verbose:
                print(f"[RDF] Skipping {image_stem}: no raw image")
            continue
        
        try:
            df = load_regionprops(csv_path)
            if len(df) < 2:
                continue
            
            H, W = get_image_shape(raw_path)
            
            r, g, meta = compute_rdf(
                df, (H, W),
                dr=dr_px,
                r_max=min(r_max_px, min(H, W) / 2),
                pixel_size=px_size,
                edge_mode=edge_mode,
                r_min=r_min_px,
            )
            
            # Save per-image result
            out_csv = output_dir / f"{image_stem}_rdf.csv"
            pd.DataFrame({"r": r, "g": g}).to_csv(out_csv, index=False)
            
            all_r.append(r)
            all_g.append(g)
            
            if verbose:
                print(f"[RDF] {image_stem}: N={meta['N']}")
                
        except Exception as e:
            if verbose:
                print(f"[RDF] {image_stem}: Error - {e}")
    
    if not all_g:
        raise ValueError("No valid RDF curves computed")
    
    # Aggregate
    r_ref = all_r[0]
    g_stack = np.vstack(all_g)
    
    g_mean = np.nanmean(g_stack, axis=0)
    g_std = np.nanstd(g_stack, axis=0, ddof=1)
    g_sem = g_std / np.sqrt(g_stack.shape[0])
    
    # Save mean RDF
    mean_df = pd.DataFrame({
        "r": r_ref,
        "g_mean": g_mean,
        "g_std": g_std,
        "g_sem": g_sem,
        "n_images": g_stack.shape[0],
    })
    
    set_name = tables_dir.name
    mean_csv = output_dir / f"{set_name}_rdf_mean.csv"
    mean_df.to_csv(mean_csv, index=False)
    
    if verbose:
        print(f"[RDF] Saved mean RDF: {mean_csv}")
    
    meta = {
        "n_images": g_stack.shape[0],
        "pixel_size": px_size,
        "dr": dr_px,
        "r_max": r_max_px,
    }
    
    return r_ref, g_mean, g_std, meta


def run_pipeline(
    set_name: str,
    data_dir: Path,
    *,
    stages: Sequence[str] = ("segment", "features", "rdf"),
    force: bool = False,
    verbose: bool = True,
) -> None:
    """
    Run the complete analysis pipeline for a dataset.
    
    Parameters
    ----------
    set_name : str
        Name of the dataset folder under data_dir/raw/.
    data_dir : Path
        Root data directory.
    stages : sequence of str
        Stages to run: "segment", "features", "rdf".
    force : bool
        Whether to rerun completed stages.
    verbose : bool
        Whether to print progress.
    """

    raw_dir = data_dir / "raw" / set_name
    masks_dir = data_dir / "masks" / set_name
    features_dir = data_dir / "features" / set_name
    results_dir = data_dir / "results" / set_name
    
    if not raw_dir.exists():
        raise ValueError(f"Raw data directory not found: {raw_dir}")
    
    # Stage 1: Segmentation
    if "segment" in stages:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Stage 1: Segmentation")
            print(f"{'='*60}")
        
        done_flag = masks_dir / ".done"
        if force or not done_flag.exists():
            segment_folder(raw_dir, masks_dir, verbose=verbose)
            done_flag.touch()
        elif verbose:
            print("[SKIP] Segmentation already done")
    
    # Stage 2: Feature extraction
    if "features" in stages:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Stage 2: Feature Extraction")
            print(f"{'='*60}")
        
        overlays_dir = data_dir / "overlays" / set_name
        
        done_flag = features_dir / ".done"
        if force or not done_flag.exists():
            process_folder(
                masks_dir, 
                features_dir,
                raw_dir=raw_dir,
                overlays_dir=overlays_dir,
                verbose=verbose,
            )
            done_flag.touch()
        elif verbose:
            print("[SKIP] Feature extraction already done")
    
    # Stage 3: RDF computation
    if "rdf" in stages:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Stage 3: RDF Computation")
            print(f"{'='*60}")
        
        compute_rdf_batch(
            raw_dir=raw_dir,
            tables_dir=features_dir,
            output_dir=results_dir,
            verbose=verbose,
        )
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Pipeline complete!")
        print(f"{'='*60}")


def run_rdf_analysis(
        set_name: str,
        *,
        data_dir: Path = DATA_DIR,
        r_max_um: float = 40.0,
        dr_um: float = 0.5,
        r_min_um: float = 3.5,
        percentiles: tuple[float, float] = (25, 75),
        rdf_types: list[str] = ["basic", "nematic", "body"],
        output_dir: Path | None = None,
        verbose: bool = True,
) -> Path:
    """
    Run complete RDF analysis with density percentile grouping.

    Creates:
    - Histogram of bacteria counts with percentile markers
    - RDF plots (one per type) with Low/Mid/High density curves + SE
    - CSV files with the data

    Parameters
    ----------
    set_name : str
        Dataset folder name (under data/raw/ and data/features/).
    data_dir : Path
        Base data directory.
    r_max_um, dr_um, r_min_um : float
        RDF radial parameters in microns.
    percentiles : tuple
        (low, high) percentiles for grouping (default: 25, 75).
    rdf_types : list
        Which RDF types to compute: "basic", "nematic", "body".
    output_dir : Path, optional
        Output directory (default: data/rdf_analysis/set_name).
    verbose : bool
        Print progress.

    Returns
    -------
    Path
        Output directory.
    """

    raw_dir = data_dir / "raw" / set_name
    features_dir = data_dir / "features" / set_name
    output_dir = output_dir or data_dir / "rdf_analysis" / set_name
    ensure_directory(output_dir)

    p_low, p_high = percentiles

    if verbose:
        print(f"RDF Analysis: {set_name}")
        print(f"Percentiles: P{p_low:.0f} / P{p_high:.0f}")
        print(f"Radius: [{r_min_um}, {r_max_um}] μm, dr={dr_um} μm")
        print()

    # =========================================================================
    # Pass 1: Load data and count bacteria
    # =========================================================================
    if verbose:
        print("Loading data...")

    image_data = []

    for props_path in list_regionprops_files(features_dir):
        stem = props_path.stem.replace("_props", "")

        raw_path = None
        for ext in [".tif", ".tiff", ".png"]:
            candidate = raw_dir / f"{stem}{ext}"
            if candidate.exists():
                raw_path = candidate
                break

        if raw_path is None:
            continue

        try:
            df = load_regionprops(props_path)
            if len(df) < 5:
                continue

            shape = get_image_shape(raw_path)

            image_data.append({
                "stem": stem,
                "df": df,
                "shape": shape,
                "n_bacteria": len(df),
            })
        except Exception:
            continue

    if not image_data:
        raise ValueError(f"No valid images found in {features_dir}")

    counts = np.array([d["n_bacteria"] for d in image_data])
    q_low, q_high = np.percentile(counts, [p_low, p_high])

    if verbose:
        print(f"  Found {len(image_data)} images")
        print(f"  Bacteria: min={counts.min()}, max={counts.max()}, median={np.median(counts):.0f}")
        print(f"  Q{p_low:.0f}={q_low:.0f}, Q{p_high:.0f}={q_high:.0f}")
        print()

    # Assign groups
    for d in image_data:
        n = d["n_bacteria"]
        if n <= q_low:
            d["group"] = "low"
        elif n > q_high:
            d["group"] = "high"
        else:
            d["group"] = "mid"

    # =========================================================================
    # Histogram
    # =========================================================================
    if verbose:
        print("Creating histogram...")

    plot_bacteria_count_histogram(
        counts,
        set_name=set_name,
        percentiles=percentiles,
        save_path=output_dir / "bacteria_count_histogram.png",
    )

    # =========================================================================
    # Pass 2: Compute RDFs
    # =========================================================================
    dr_px = dr_um / PIXEL_SIZE_UM
    r_max_px = r_max_um / PIXEL_SIZE_UM
    r_min_px = r_min_um / PIXEL_SIZE_UM

    for rdf_type in rdf_types:
        if verbose:
            print(f"Computing {rdf_type} RDF...")

        groups_data = {"low": [], "mid": [], "high": []}
        r_ref = None

        for d in image_data:
            df = d["df"]
            shape = d["shape"]

            try:
                if rdf_type == "basic":
                    r, g, _ = compute_rdf(
                        df, shape, dr=dr_px, r_max=r_max_px,
                        pixel_size=PIXEL_SIZE_UM, r_min=r_min_px, edge_mode="guard",
                    )
                elif rdf_type == "nematic":
                    r, g, _ = compute_nematic_rdf(
                        df, shape, dr=dr_px, r_max=r_max_px,
                        pixel_size=PIXEL_SIZE_UM, r_min=r_min_px, edge_mode="guard",
                    )
                elif rdf_type == "body":
                    r, g, _ = compute_body_rdf(
                        df, shape, r_max_um=r_max_um, dr_um=dr_um,
                        r_min_um=r_min_um, edge_mode="guard", membership="fraction",
                    )
                else:
                    continue

                if r_ref is None:
                    r_ref = r

                if len(g) == len(r_ref):
                    groups_data[d["group"]].append(g)

            except Exception:
                continue

        if r_ref is None:
            if verbose:
                print(f"  No valid data for {rdf_type}")
            continue

        # Aggregate
        groups_aggregated = {}
        for group_name in ["low", "mid", "high"]:
            if not groups_data[group_name]:
                continue

            g_stack = np.vstack(groups_data[group_name])
            n = g_stack.shape[0]
            g_mean = np.nanmean(g_stack, axis=0)
            g_se = np.nanstd(g_stack, axis=0, ddof=1) / np.sqrt(n)

            groups_aggregated[group_name] = (g_mean, g_se, n)

        if verbose:
            ns = [f"{k}={len(groups_data[k])}" for k in ["low", "mid", "high"]]
            print(f"  Groups: {', '.join(ns)}")

        # Plot
        plot_rdf_by_density(
            r_ref, groups_aggregated,
            rdf_type=rdf_type,
            set_name=set_name,
            total_images=len(image_data),
            save_path=output_dir / f"{rdf_type}_rdf_by_density.png",
        )

        # Save CSV
        csv_data = {"r_um": r_ref}
        for gn, (g_mean, g_se, n) in groups_aggregated.items():
            csv_data[f"g_mean_{gn}"] = g_mean
            csv_data[f"g_se_{gn}"] = g_se

        pd.DataFrame(csv_data).to_csv(output_dir / f"{rdf_type}_rdf_by_density.csv", index=False)

    if verbose:
        print(f"\nDone! Results in: {output_dir}")

    return output_dir
