#!/usr/bin/env python
"""
Main pipeline runner script.

Usage:
    python scripts/run_pipeline.py --set_name my_experiment
    python scripts/run_pipeline.py --set_name exp1 --stages segment features
    python scripts/run_pipeline.py --set_name exp1 --force
    python scripts/run_pipeline.py --set_name exp1 --analyze_rdf --percentiles 20 80
    python scripts/run_pipeline.py --set_name exp1 --analyze_rdf

    Validation (Poisson vs Clustered vs Repulsive):
    # validation only
    python scripts/run_pipeline.py --set_name dummy --validate

    # Validation with more syntactic images
    python scripts/run_pipeline.py --set_name dummy --validate --validation_images 100

    # Validation with custom parameters
    python scripts/run_pipeline.py --set_name dummy --validate --n_clusters 10 --cluster_std 40 --min_distance 50

    #  pipeline + RDF analysis + validation
    python scripts/run_pipeline.py --set_name my_exp --analyze_rdf --validate


"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from bacteria_analysis.config import DATA_DIR
from bacteria_analysis.pipeline import run_pipeline
from bacteria_analysis.pipeline import run_rdf_analysis

# Add src to path for development
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main():
    parser = argparse.ArgumentParser(
        description="Run the bacteria analysis pipeline."
    )

    parser.add_argument(
        "--set_name",
        required=True,
        help="Name of the dataset folder under data/raw/",
    )

    parser.add_argument(
        "--stages",
        nargs="+",
        default=["segment", "features", "rdf"],
        choices=["segment", "features", "rdf"],
        help="Pipeline stages to run (default: all)",
    )

    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DATA_DIR,
        help="Root data directory",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rerun of completed stages",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )
    parser.add_argument(
        "--analyze_rdf",
        action="store_true",
        help="Also run RDF analysis with density percentiles",
    )
    parser.add_argument(
        "--percentiles",
        type=float,
        nargs=2,
        default=[25, 75],
        help="Percentiles for density grouping (default: 25 75)",
    )

    # =========================================================================
    # Validation arguments
    # =========================================================================
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation on synthetic data (Poisson vs Clustered vs Repulsive)",
    )
    parser.add_argument(
        "--validation_images",
        type=int,
        default=50,
        help="Number of synthetic images for validation (default: 50)",
    )
    parser.add_argument(
        "--validation_bacteria",
        type=int,
        default=200,
        help="Number of bacteria per validation image (default: 200)",
    )
    # Clustered data parameters
    parser.add_argument(
        "--n_clusters",
        type=int,
        default=8,
        help="Number of clusters for clustered validation data (default: 8)",
    )
    parser.add_argument(
        "--cluster_std",
        type=float,
        default=50.0,
        help="Cluster spread in pixels for clustered validation data (default: 50.0)",
    )
    # Repulsive data parameters
    parser.add_argument(
        "--min_distance",
        type=float,
        default=40.0,
        help="Minimum distance in pixels for repulsive validation data (default: 40.0)",
    )

    args = parser.parse_args()

    try:
        run_pipeline(
            set_name=args.set_name,
            data_dir=args.data_dir,
            stages=args.stages,
            force=args.force,
            verbose=not args.quiet,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.analyze_rdf:
        run_rdf_analysis(
            args.set_name,
            percentiles=tuple(args.percentiles),
            verbose=True,
        )

    if args.validate:
        from bacteria_analysis.analysis import run_full_validation
        run_full_validation(
            output_dir=args.data_dir / "validation",
            n_images=args.validation_images,
            n_bacteria=args.validation_bacteria,
            n_clusters=args.n_clusters,
            cluster_std=args.cluster_std,
            min_distance=args.min_distance,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()