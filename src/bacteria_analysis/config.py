"""
Configuration for the bacteria analysis pipeline.

This module defines global constants for:
- Spatial calibration (pixel → micron conversion)
- RDF computation parameters
- Cellpose segmentation defaults
- Project paths

All values can be overridden via environment variables or by modifying
this file directly.

Notes
-----
This module performs NO I/O operations.
It only stores constants that other modules import.
"""
from __future__ import annotations

from pathlib import Path
from typing import Final


# =============================================================================
# Project Paths
# =============================================================================

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"

# Input directories
RAW_DIR: Final[Path] = DATA_DIR / "raw"

# Output directories
MASKS_DIR: Final[Path] = DATA_DIR / "masks"
FEATURES_DIR: Final[Path] = DATA_DIR / "features"
RESULTS_DIR: Final[Path] = DATA_DIR / "results"


# =============================================================================
# Spatial Calibration
# =============================================================================

# Pixel size in microns per pixel (μm/px)
#
# Calibration:
#   L_phys = 7 μm (typical bacterium length)
#   L_px   = 82.6 px (measured mean major-axis length)
#   PIXEL_SIZE_UM = L_phys / L_px ≈ 0.085 μm/px

PIXEL_SIZE_UM: Final[float] = 0.085  # μm/px


# =============================================================================
# RDF (Radial Distribution Function) Parameters
# =============================================================================

# All RDF parameters in MICRONS (physical units)
# Internal conversions to pixels happen in compute functions

RDF_R_MAX_UM: Final[float] = 50.0   # Maximum radius [μm]
RDF_DR_UM: Final[float] = 0.17      # Bin width [μm]
RDF_R_MIN_UM: Final[float] = 5    # Minimum reliable radius [μm]

# Derived pixel values (for backward compatibility)
RDF_MAX_RADIUS: Final[float] = RDF_R_MAX_UM / PIXEL_SIZE_UM  # [px]
RDF_DR: Final[float] = RDF_DR_UM / PIXEL_SIZE_UM             # [px]


# =============================================================================
# Cellpose Segmentation Parameters
# =============================================================================

CELLPOSE_MODEL: Final[str] = "bact_phase"
CELLPROB_THRESHOLD: Final[float] = 0.0
MIN_AREA: Final[int] = 50
USE_GPU: Final[bool] = True
MAX_RESIZE: Final[int] = 1000  # Max image dimension before downscaling


# =============================================================================
# Regionprops Default Properties
# =============================================================================

DEFAULT_PROPERTIES: Final[tuple[str, ...]] = (
    "label",
    "area",
    "perimeter",
    "eccentricity",
    "orientation",
    "major_axis_length",
    "minor_axis_length",
    "centroid",
)


# =============================================================================
# Utility Functions
# =============================================================================

def um_to_px(value_um: float) -> float:
    """Convert microns to pixels."""
    return value_um / PIXEL_SIZE_UM


def px_to_um(value_px: float) -> float:
    """Convert pixels to microns."""
    return value_px * PIXEL_SIZE_UM
