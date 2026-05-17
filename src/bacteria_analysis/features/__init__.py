"""
Feature extraction module.

This module provides functions for extracting geometric and shape
properties from segmented bacterial cells using scikit-image regionprops.
"""
from bacteria_analysis.features.regionprops import (
    extract_features,
    process_mask_file,
    process_folder,
)

__all__ = [
    "extract_features",
    "process_mask_file", 
    "process_folder",
]
