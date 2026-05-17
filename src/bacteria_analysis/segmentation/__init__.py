"""
Segmentation module for bacterial cell detection.

This module wraps Cellpose for segmenting rod-shaped bacteria
in phase-contrast microscopy images.
"""
from bacteria_analysis.segmentation.cellpose import (
    CellposeSegmenter,
    SegmentationConfig,
    segment_image,
    segment_folder,
)

__all__ = [
    "CellposeSegmenter",
    "SegmentationConfig", 
    "segment_image",
    "segment_folder",
]
