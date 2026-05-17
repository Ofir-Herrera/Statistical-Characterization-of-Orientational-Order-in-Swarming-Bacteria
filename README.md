# Bacteria Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A pipeline for analyzing swarming bacteria dynamics from phase-contrast microscopy images.

## Overview

This package provides tools for:
- **Segmentation**: Cell detection using Cellpose
- **Feature Extraction**: Geometric properties via regionprops
- **RDF Analysis**: Three types of radial distribution functions
  - Basic (centroid-based)
  - Nematic (orientation-weighted)
  - Body (3-point extended particles)
- **Visualization**: Publication-quality plots

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/bacteria-analysis.git
cd bacteria-analysis

# Install in development mode
pip install -e .

# Or with dev dependencies
pip install -e ".[dev]"
```

## Quick Start

### Python API

```python
from bacteria_analysis.io import load_regionprops, read_grayscale
from bacteria_analysis.analysis import compute_rdf, compute_nematic_rdf
from bacteria_analysis.visualization import plot_rdf_with_error

# Load data
df = load_regionprops("data/features/sample_props.csv")
image = read_grayscale("data/raw/sample.tif")

# Compute basic RDF
r, g, meta = compute_rdf(df, image.shape)
print(f"Found {meta['N']} bacteria, density = {meta['rho']:.2e}")

# Compute nematic (alignment) RDF
r, g_nematic, meta = compute_nematic_rdf(df, image.shape)

# Plot
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
plot_rdf_with_error(r, g, g * 0.05, ax=ax, label="Basic RDF")
plt.show()
```

### Command Line

```bash
# Run full pipeline on a dataset
python scripts/run_pipeline.py --set_name my_experiment

# Segment only
python scripts/segment.py --input data/raw/exp1 --output data/masks/exp1

# Compute RDF
python scripts/compute_rdf.py --set_name exp1 --r_max_um 40
```

## Project Structure

```
bacteria-analysis/
├── src/bacteria_analysis/
│   ├── analysis/          # RDF computations
│   │   ├── rdf.py         # Basic centroid RDF
│   │   ├── rdf_nematic.py # Orientation-weighted RDF
│   │   └── rdf_body.py    # 3-point body RDF
│   ├── features/          # Regionprops extraction
│   ├── io/                # File I/O utilities
│   ├── segmentation/      # Cellpose wrapper
│   ├── visualization/     # Plotting functions
│   └── config.py          # Global configuration
├── scripts/               # CLI entry points
├── tests/                 # Unit tests
└── data/                  # Data directory (gitignored)
```

## RDF Methods

### Basic RDF (Centroid-Based)

Standard radial distribution function:

$$g(r) = \frac{n(r)}{\rho \cdot A(r, \Delta r)}$$

Where $n(r)$ is the mean neighbor count in shell $[r, r+\Delta r)$.

### Nematic RDF (Orientation-Weighted)

Quantifies alignment correlation:

$$g_{nem}(r) = \frac{\sum_j w_{ij}}{\rho_{nem} \cdot A(r, \Delta r)}$$

Where $w_{ij} = |\cos(\theta_i - \theta_j)|$ and $\rho_{nem} = \rho \cdot \frac{2}{\pi}$.

- $g(r) > 1$: Neighbors are more aligned than random
- $g(r) = 1$: Random orientation
- $g(r) < 1$: Neighbors avoid alignment

### Body RDF (3-Point)

Accounts for extended particle shape by sampling 3 points along each bacterium's major axis.

## Configuration

Key parameters in `src/bacteria_analysis/config.py`:

```python
PIXEL_SIZE_UM = 0.085      # μm per pixel
RDF_R_MAX_UM = 50.0        # Maximum radius [μm]
RDF_DR_UM = 0.17           # Bin width [μm]
CELLPOSE_MODEL = "bact_phase"
```

## Testing

```bash
pytest tests/ -v
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{bacteria_analysis,
  author = {Ofir Herrera},
  title = {Bacteria Analysis: RDF Pipeline for Swarming Dynamics},
  year = {2026},
  url = {https://github.com/yourusername/bacteria-analysis}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.
