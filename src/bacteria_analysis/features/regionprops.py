"""
Feature extraction using scikit-image regionprops.

This module computes geometric and shape properties of segmented
bacterial cells, including:
- Position (centroid)
- Shape (area, perimeter, eccentricity)
- Orientation and axis lengths

It also generates colorful overlay visualizations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import cv2
from skimage.measure import regionprops_table, label as sk_label

from bacteria_analysis.config import DEFAULT_PROPERTIES
from bacteria_analysis.io import (
    read_grayscale,
    read_mask,
    list_mask_files,
    save_regionprops,
    ensure_directory,
)


def extract_features(
    mask: np.ndarray,
    *,
    properties: Sequence[str] = DEFAULT_PROPERTIES,
) -> pd.DataFrame:
    """
    Extract region properties from a segmentation mask.
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    mask_int = mask.astype(np.int32)

    # Convert binary to labeled if needed
    if mask_int.max() <= 1:
        labels = sk_label(mask_int > 0)
    else:
        labels = mask_int

    # Compute properties
    props_dict = regionprops_table(labels, properties=list(properties))
    return pd.DataFrame(props_dict)


def create_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create a colorful overlay of segmented objects on grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image.
    mask : np.ndarray
        2D label mask (0 = background, 1..N = objects).
    alpha : float
        Blend factor (0 = only image, 1 = only colors).

    Returns
    -------
    np.ndarray
        RGB overlay image (H, W, 3) as uint8.
    """
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Image and mask shapes differ: {image.shape} vs {mask.shape}"
        )

    # Ensure labeled mask
    labels = mask.astype(np.int32)
    if labels.max() <= 1 or set(np.unique(labels)) <= {0, 255}:
        labels = sk_label(labels > 0)

    # Normalize grayscale to [0, 1]
    gray = image.astype(np.float32)
    if gray.max() > 0:
        gray = gray / gray.max()

    # Create RGB from grayscale
    gray_rgb = np.stack([gray, gray, gray], axis=-1)

    max_label = int(labels.max())
    if max_label <= 0:
        return (gray_rgb * 255).astype(np.uint8)

    # Generate random colors (deterministic seed for reproducibility)
    rng = np.random.RandomState(42)
    colors_lut = rng.randint(0, 256, size=(max_label + 1, 3), dtype=np.uint8)
    colors_lut[0] = 0  # Background = black

    # Map labels to colors
    colors = colors_lut[np.clip(labels, 0, max_label)]
    colors_f = colors.astype(np.float32) / 255.0

    # Blend: where mask > 0, blend colors with grayscale
    mask_fg = (labels > 0)[..., None].astype(np.float32)
    overlay = (1.0 - mask_fg * alpha) * gray_rgb + (mask_fg * alpha) * colors_f

    return np.clip(overlay * 255, 0, 255).astype(np.uint8)


def process_mask_file(
    mask_path: str | Path,
    output_csv: str | Path,
    *,
    raw_image_path: str | Path | None = None,
    output_overlay: str | Path | None = None,
    image_name: str | None = None,
    properties: Sequence[str] = DEFAULT_PROPERTIES,
    alpha: float = 0.5,
) -> pd.DataFrame:
    """
    Extract features from a mask file and save to CSV.
    Optionally create overlay visualization.
    """
    mask_path = Path(mask_path)
    output_csv = Path(output_csv)

    mask = read_mask(mask_path)
    df = extract_features(mask, properties=properties)

    # Add image identifier
    if image_name is None:
        image_name = mask_path.stem.replace("_mask", "")
    df.insert(0, "image", image_name)

    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    save_regionprops(df, output_csv)

    # Create overlay if requested
    if output_overlay is not None and raw_image_path is not None:
        raw_image_path = Path(raw_image_path)
        if raw_image_path.exists():
            image = read_grayscale(raw_image_path)
            overlay = create_overlay(image, mask, alpha=alpha)

            output_overlay = Path(output_overlay)
            output_overlay.parent.mkdir(parents=True, exist_ok=True)

            # Save as BGR for cv2
            cv2.imwrite(str(output_overlay), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return df


def process_folder(
    masks_dir: str | Path,
    output_dir: str | Path,
    *,
    raw_dir: str | Path | None = None,
    overlays_dir: str | Path | None = None,
    properties: Sequence[str] = DEFAULT_PROPERTIES,
    verbose: bool = True,
) -> list[Path]:
    """
    Extract features from all masks in a folder.

    Parameters
    ----------
    masks_dir : str or Path
        Directory containing *_mask.tif files.
    output_dir : str or Path
        Directory for output CSV files.
    raw_dir : str or Path, optional
        Directory containing raw images (for overlays).
    overlays_dir : str or Path, optional
        Directory for overlay images. If None, no overlays created.
    properties : sequence of str
        Properties to compute.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    list of Path
        Paths to created CSV files.
    """
    masks_dir = Path(masks_dir)
    output_dir = Path(output_dir)
    ensure_directory(output_dir)

    if overlays_dir is not None:
        overlays_dir = Path(overlays_dir)
        ensure_directory(overlays_dir)

    if raw_dir is not None:
        raw_dir = Path(raw_dir)

    mask_files = list(list_mask_files(masks_dir))
    if not mask_files:
        if verbose:
            print(f"[Features] No mask files found in {masks_dir}")
        return []

    if verbose:
        print(f"[Features] Processing {len(mask_files)} masks")
        if overlays_dir:
            print(f"[Features] Overlays will be saved to: {overlays_dir}")

    output_paths = []

    for mask_path in mask_files:
        # Derive names
        stem = mask_path.stem
        if stem.endswith("_mask"):
            image_name = stem[:-5]
        else:
            image_name = stem

        out_csv = output_dir / f"{image_name}_props.csv"

        # Find raw image
        raw_path = None
        if raw_dir is not None:
            for ext in [".tif", ".tiff", ".png", ".jpg"]:
                candidate = raw_dir / f"{image_name}{ext}"
                if candidate.exists():
                    raw_path = candidate
                    break

        # Output overlay path
        out_overlay = None
        if overlays_dir is not None:
            out_overlay = overlays_dir / f"{image_name}_overlay.png"

        if verbose:
            print(f"[Features] {image_name}...", end=" ")

        try:
            df = process_mask_file(
                mask_path,
                out_csv,
                raw_image_path=raw_path,
                output_overlay=out_overlay,
                image_name=image_name,
                properties=properties,
            )

            status = f"✓ ({len(df)} objects)"
            if out_overlay and out_overlay.exists():
                status += " + overlay"

            if verbose:
                print(status)

            output_paths.append(out_csv)

        except Exception as e:
            if verbose:
                print(f"✗ ({e})")

    if verbose:
        print(f"[Features] Done. Created {len(output_paths)} tables.")

    return output_paths
