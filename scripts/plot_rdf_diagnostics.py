#!/usr/bin/env python
"""
Generate diagnostic visualizations for RDF methods.

Usage:
    # Single image:
    python scripts/plot_rdf_diagnostics.py --image "data/raw/my_experiment/02.09.24-0 min-5.5hr-case 1-0001.tif" --props "data/features/my_experiment/02.09.24-0 min-5.5hr-case 1-0001_props.csv"

    # Entire folder:
    python scripts/plot_rdf_diagnostics.py --set_name my_experiment

    # With custom radii:
    python scripts/plot_rdf_diagnostics.py --set_name my_experiment --r_inner 5 --r_outer 20
"""
from __future__ import annotations
from bacteria_analysis.io import read_grayscale, load_regionprops, list_images
from bacteria_analysis.config import DATA_DIR
from bacteria_analysis.visualization import (
    plot_body_rdf_diagnostic,
    plot_nematic_rdf_diagnostic,
)
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def process_single_image(
        image_path: Path,
        props_path: Path,
        output_dir: Path,
        *,
        rdf_type: str,
        center_idx: int | None,
        r_inner: float,
        r_outer: float,
):
    """Process a single image."""
    image = read_grayscale(image_path)
    df = load_regionprops(props_path)

    stem = image_path.stem

    if rdf_type in ["body", "both"]:
        out_path = output_dir / f"{stem}_body_diagnostic.png"
        plot_body_rdf_diagnostic(
            image, df,
            center_idx=center_idx,
            r_inner_um=r_inner,
            r_outer_um=r_outer,
            save_path=out_path,
        )
        print(f"  ✓ Body: {out_path.name}")

    if rdf_type in ["nematic", "both"]:
        out_path = output_dir / f"{stem}_nematic_diagnostic.png"
        plot_nematic_rdf_diagnostic(
            image, df,
            center_idx=center_idx,
            r_inner_um=r_inner,
            r_outer_um=r_outer,
            save_path=out_path,
        )
        print(f"  ✓ Nematic: {out_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate RDF diagnostic visualizations"
    )

    # Mode 1: Single image
    parser.add_argument("--image", type=Path, help="Path to single raw image")
    parser.add_argument("--props", type=Path, help="Path to single props CSV")

    # Mode 2: Entire folder
    parser.add_argument("--set_name", type=str, help="Dataset name (folder under data/raw/)")

    # Common options
    parser.add_argument(
        "--type",
        choices=["body", "nematic", "both"],
        default="both",
        help="Type of diagnostic (default: both)",
    )
    parser.add_argument("--center", type=int, default=None, help="Center bacterium index")
    parser.add_argument("--r_inner", type=float, default=5.0, help="Inner radius [μm]")
    parser.add_argument("--r_outer", type=float, default=15.0, help="Outer radius [μm]")
    parser.add_argument("--output_dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--max_images", type=int, default=None, help="Limit number of images")

    args = parser.parse_args()

    # Determine mode
    if args.set_name:
        # Folder mode
        raw_dir = DATA_DIR / "raw" / args.set_name
        props_dir = DATA_DIR / "features" / args.set_name
        output_dir = args.output_dir or Path("diagnostics") / args.set_name

        if not raw_dir.exists():
            print(f"Error: Raw directory not found: {raw_dir}")
            sys.exit(1)
        if not props_dir.exists():
            print(f"Error: Features directory not found: {props_dir}")
            sys.exit(1)

        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = list(list_images(raw_dir))
        if args.max_images:
            image_files = image_files[:args.max_images]

        print(f"Processing {len(image_files)} images from {args.set_name}")
        print(f"Annulus: [{args.r_inner}, {args.r_outer}] μm")
        print(f"Output: {output_dir}\n")

        for i, img_path in enumerate(image_files):
            stem = img_path.stem
            props_path = props_dir / f"{stem}_props.csv"

            if not props_path.exists():
                print(f"[{i + 1}/{len(image_files)}] {stem}: props not found, skipping")
                continue

            print(f"[{i + 1}/{len(image_files)}] {stem}")
            try:
                process_single_image(
                    img_path, props_path, output_dir,
                    rdf_type=args.type,
                    center_idx=args.center,
                    r_inner=args.r_inner,
                    r_outer=args.r_outer,
                )
            except Exception as e:
                print(f"  ✗ Error: {e}")

    elif args.image and args.props:
        # Single image mode
        output_dir = args.output_dir or Path("diagnostics")
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Processing single image: {args.image.name}")
        process_single_image(
            args.image, args.props, output_dir,
            rdf_type=args.type,
            center_idx=args.center,
            r_inner=args.r_inner,
            r_outer=args.r_outer,
        )
    else:
        print("Error: Provide either --set_name OR both --image and --props")
        sys.exit(1)

    print("\nDone! ✓")


if __name__ == "__main__":
    main()
