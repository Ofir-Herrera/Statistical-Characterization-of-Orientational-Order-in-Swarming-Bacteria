"""
I/O utilities for the bacteria analysis pipeline.

This module provides a unified interface for reading and writing:
- Images (microscopy data, masks)
- CSV files (regionprops, RDF results)
- Directory management
"""
from bacteria_analysis.io.image import (
    read_grayscale,
    read_mask,
    get_image_shape,
    save_mask,
    save_image,
    list_images,
    ensure_directory,
    IMAGE_EXTENSIONS,
)

from bacteria_analysis.io.csv import (
    load_regionprops,
    save_regionprops,
    load_rdf,
    save_rdf,
    list_regionprops_files,
    list_mask_files,
)

__all__ = [
    # Image I/O
    "read_grayscale",
    "read_mask",
    "get_image_shape",
    "save_mask",
    "save_image",
    "list_images",
    "ensure_directory",
    "IMAGE_EXTENSIONS",
    # CSV I/O
    "load_regionprops",
    "save_regionprops",
    "load_rdf",
    "save_rdf",
    "list_regionprops_files",
    "list_mask_files",
]
