"""
Image I/O utilities.

This module provides functions for reading and writing images,
with support for various formats used in microscopy analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

# Supported image extensions
IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"
})


def read_grayscale(path: str | Path) -> np.ndarray:
    """
    Read an image as a 2D grayscale array.

    Parameters
    ----------
    path : str or Path
        Path to the image file.

    Returns
    -------
    np.ndarray
        2D float32 array with grayscale intensities.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the image cannot be read.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    
    return img.astype(np.float32)


def read_mask(path: str | Path) -> np.ndarray:
    """
    Read a segmentation mask as an integer array.

    Parameters
    ----------
    path : str or Path
        Path to the mask file.

    Returns
    -------
    np.ndarray
        2D int32 array with label values (0 = background).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the mask cannot be read.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path}")
    
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not read mask: {path}")
    
    # Handle multi-channel masks
    if mask.ndim == 3:
        mask = mask[..., 0]
    
    return mask.astype(np.int32)


def get_image_shape(path: str | Path) -> tuple[int, int]:
    """
    Get the shape of an image without loading it fully into memory.

    Parameters
    ----------
    path : str or Path
        Path to the image file.

    Returns
    -------
    tuple[int, int]
        Image shape as (height, width).
    """
    img = read_grayscale(path)
    return int(img.shape[0]), int(img.shape[1])


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """
    Save a segmentation mask.

    Parameters
    ----------
    mask : np.ndarray
        2D array with label values.
    path : str or Path
        Output path.

    Raises
    ------
    RuntimeError
        If the mask cannot be saved.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    success = cv2.imwrite(str(path), mask.astype(np.uint16))
    if not success:
        raise RuntimeError(f"Failed to save mask: {path}")


def save_image(image: np.ndarray, path: str | Path, normalize: bool = True) -> None:
    """
    Save an image.

    Parameters
    ----------
    image : np.ndarray
        2D or 3D array.
    path : str or Path
        Output path.
    normalize : bool
        If True, normalize to 0-255 range.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if normalize and image.max() > 0:
        image = (image / image.max() * 255).astype(np.uint8)
    
    cv2.imwrite(str(path), image)


def list_images(directory: str | Path) -> Iterator[Path]:
    """
    Iterate over all image files in a directory.

    Parameters
    ----------
    directory : str or Path
        Directory to search.

    Yields
    ------
    Path
        Paths to image files.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return
    
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def ensure_directory(path: str | Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Parameters
    ----------
    path : str or Path
        Directory path.

    Returns
    -------
    Path
        The directory path.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
