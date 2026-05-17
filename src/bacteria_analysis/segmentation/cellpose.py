"""
Cellpose segmentation wrapper.

This module provides a clean interface to Cellpose for bacterial
cell segmentation in phase-contrast microscopy images.

Usage
-----
>>> from bacteria_analysis.segmentation import segment_image, segment_folder
>>> mask = segment_image("image.tif")
>>> segment_folder("raw/", "masks/")
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import inspect

import numpy as np
import cv2
from cellpose import models

from bacteria_analysis.config import (
    CELLPOSE_MODEL,
    CELLPROB_THRESHOLD,
    MIN_AREA,
    USE_GPU,
    MAX_RESIZE,
)
from bacteria_analysis.io import (
    read_grayscale,
    save_mask,
    list_images,
    ensure_directory,
)


@dataclass
class SegmentationConfig:
    """
    Configuration for Cellpose segmentation.
    
    Attributes
    ----------
    model_type : str
        Cellpose model name (e.g., "bact_phase", "cyto2").
    cellprob_threshold : float
        Cell probability threshold.
    min_area : int
        Minimum object area in pixels.
    use_gpu : bool
        Whether to use GPU acceleration.
    max_resize : int
        Maximum image dimension before downscaling.
    """
    model_type: str = CELLPOSE_MODEL
    cellprob_threshold: float = CELLPROB_THRESHOLD
    min_area: int = MIN_AREA
    use_gpu: bool = USE_GPU
    max_resize: int = MAX_RESIZE


class CellposeSegmenter:
    """
    Wrapper for Cellpose segmentation.
    
    This class handles:
    - Model initialization
    - Optional image downscaling for large images
    - Post-processing (small object removal)
    - API compatibility across Cellpose versions
    
    Parameters
    ----------
    config : SegmentationConfig, optional
        Configuration object. If None, uses defaults.
    
    Examples
    --------
    >>> segmenter = CellposeSegmenter()
    >>> mask = segmenter.segment("image.tif")
    >>> print(f"Found {mask.max()} objects")
    """
    
    def __init__(self, config: SegmentationConfig | None = None):
        self.config = config or SegmentationConfig()
        
        self.model = models.CellposeModel(
            gpu=self.config.use_gpu,
            model_type=self.config.model_type,
        )
        
    def segment(self, image: np.ndarray | str | Path) -> np.ndarray:
        """
        Segment a single image.
        
        Parameters
        ----------
        image : np.ndarray or str or Path
            Input image (2D array) or path to image file.
            
        Returns
        -------
        np.ndarray
            Label mask (0 = background, 1..N = objects).
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = read_grayscale(image)
        
        # Ensure 2D grayscale
        if image.ndim == 3:
            image = image[..., 0]
        image = np.ascontiguousarray(image)
        
        H0, W0 = image.shape
        img_eval = image
        resized = False
        
        # Downscale if too large
        if self.config.max_resize is not None:
            max_side = max(H0, W0)
            if max_side > self.config.max_resize:
                scale = self.config.max_resize / max_side
                new_h = int(H0 * scale)
                new_w = int(W0 * scale)
                img_eval = cv2.resize(image, (new_w, new_h), 
                                      interpolation=cv2.INTER_AREA)
                resized = True
        
        # Build eval kwargs (handle API differences)
        eval_kwargs = self._build_eval_kwargs()
        
        # Run segmentation
        output = self.model.eval(
            img_eval,
            channels=[0, 0],
            invert=True,  # Important for phase-contrast
            **eval_kwargs,
        )
        
        # Parse output (handles different Cellpose versions)
        mask = self._parse_output(output)
        
        # Upsample back to original size
        if resized and mask.shape != (H0, W0):
            mask = cv2.resize(mask, (W0, H0), interpolation=cv2.INTER_NEAREST)
        
        # Remove small objects
        if self.config.min_area > 1:
            mask = self._remove_small_objects(mask, self.config.min_area)
        
        return mask.astype(np.uint16)
    
    def _build_eval_kwargs(self) -> dict:
        """Build kwargs compatible with installed Cellpose version."""
        candidate = {
            "cellprob_threshold": self.config.cellprob_threshold,
            "normalize": True,
        }
        
        # Filter to supported parameters
        sig = inspect.signature(self.model.eval)
        allowed = set(sig.parameters.keys())
        
        return {k: v for k, v in candidate.items() if k in allowed}

    @staticmethod
    def _parse_output(output) -> np.ndarray:
        """Parse Cellpose output (handles different return formats)."""
        if isinstance(output, dict):
            masks = output.get("masks")
        elif isinstance(output, (list, tuple)):
            masks = output[0]
        else:
            raise RuntimeError(f"Unexpected Cellpose output: {type(output)}")
        
        if masks is None:
            raise RuntimeError("Cellpose returned no masks")
        
        return np.asarray(masks).astype(np.int32)
    
    @staticmethod
    def _remove_small_objects(mask: np.ndarray, min_area: int) -> np.ndarray:
        """Remove objects smaller than min_area pixels."""
        labels, counts = np.unique(mask, return_counts=True)
        keep = labels[(counts >= min_area) & (labels != 0)]
        
        if len(keep) == 0:
            return np.zeros_like(mask)
        
        out = np.zeros_like(mask)
        for label in keep:
            out[mask == label] = label
        
        return out


def segment_image(
    image_path: str | Path,
    *,
    config: SegmentationConfig | None = None,
) -> np.ndarray:
    """
    Segment a single image file.
    
    Parameters
    ----------
    image_path : str or Path
        Path to input image.
    config : SegmentationConfig, optional
        Segmentation configuration.
        
    Returns
    -------
    np.ndarray
        Label mask.
    """
    segmenter = CellposeSegmenter(config)
    return segmenter.segment(image_path)


def segment_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    config: SegmentationConfig | None = None,
    suffix: str = "_mask.tif",
    verbose: bool = True,
) -> list[Path]:
    """
    Segment all images in a folder.
    
    Parameters
    ----------
    input_dir : str or Path
        Directory containing input images.
    output_dir : str or Path
        Directory for output masks.
    config : SegmentationConfig, optional
        Segmentation configuration.
    suffix : str
        Suffix for output mask files.
    verbose : bool
        Whether to print progress.
        
    Returns
    -------
    list of Path
        Paths to created mask files.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    ensure_directory(output_dir)
    
    image_paths = list(list_images(input_dir))
    if not image_paths:
        if verbose:
            print(f"[Segmentation] No images found in {input_dir}")
        return []
    
    if verbose:
        print(f"[Segmentation] Processing {len(image_paths)} images")
    
    segmenter = CellposeSegmenter(config)
    output_paths = []
    
    for img_path in image_paths:
        if verbose:
            print(f"[Segmentation] {img_path.name}...", end=" ")
        
        try:
            mask = segmenter.segment(img_path)
            
            out_name = f"{img_path.stem}{suffix}"
            out_path = output_dir / out_name
            save_mask(mask, out_path)
            
            if verbose:
                print(f"✓ ({int(mask.max())} objects)")
            
            output_paths.append(out_path)
            
        except Exception as e:
            if verbose:
                print(f"✗ ({e})")
    
    if verbose:
        print(f"[Segmentation] Done. Created {len(output_paths)} masks.")
    
    return output_paths
