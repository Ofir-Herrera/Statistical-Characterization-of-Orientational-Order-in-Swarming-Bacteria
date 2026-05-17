"""
Pytest configuration and fixtures.
"""
import sys
from pathlib import Path

import pytest
import numpy as np

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def sample_image():
    """Create a sample grayscale image."""
    return np.random.rand(512, 512).astype(np.float32) * 255


@pytest.fixture
def sample_mask():
    """Create a sample segmentation mask with 10 objects."""
    mask = np.zeros((512, 512), dtype=np.int32)
    
    # Create 10 circular objects
    for i in range(10):
        y, x = 50 + i * 45, 50 + (i % 5) * 90
        yy, xx = np.ogrid[:512, :512]
        circle = ((yy - y)**2 + (xx - x)**2) < 400
        mask[circle] = i + 1
    
    return mask


@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory for test outputs."""
    return tmp_path
