"""
CSV and DataFrame I/O utilities.

This module provides functions for reading and writing CSV files,
particularly for regionprops tables and RDF results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd
import numpy as np


def load_regionprops(path: str | Path) -> pd.DataFrame:
    """
    Load a regionprops CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame with regionprops data.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Regionprops file not found: {path}")
    
    df = pd.read_csv(path)
    
    # Validate required columns
    required = {"centroid-0", "centroid-1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    
    return df


def save_regionprops(df: pd.DataFrame, path: str | Path) -> None:
    """
    Save a regionprops DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        Regionprops data.
    path : str or Path
        Output path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_rdf(path: str | Path) -> pd.DataFrame:
    """
    Load an RDF results CSV file.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame with RDF data (r, g columns).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"RDF file not found: {path}")
    
    return pd.read_csv(path)


def save_rdf(
    r: "np.ndarray",
    g: "np.ndarray",
    path: str | Path,
    **extra_columns,
) -> None:
    """
    Save RDF results to CSV.

    Parameters
    ----------
    r : np.ndarray
        Radial bin centers.
    g : np.ndarray
        RDF values.
    path : str or Path
        Output path.
    **extra_columns
        Additional columns to include (e.g., g_std, g_sem).
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {"r": r, "g": g, **extra_columns}
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)


def list_regionprops_files(directory: str | Path) -> Iterator[Path]:
    """
    Iterate over regionprops CSV files in a directory.

    Parameters
    ----------
    directory : str or Path
        Directory to search.

    Yields
    ------
    Path
        Paths to *_props.csv files.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return
    
    for path in sorted(directory.glob("*_props.csv")):
        yield path


def list_mask_files(directory: str | Path) -> Iterator[Path]:
    """
    Iterate over mask files in a directory.

    Parameters
    ----------
    directory : str or Path
        Directory to search.

    Yields
    ------
    Path
        Paths to *_mask.tif files.
    """
    directory = Path(directory)
    if not directory.is_dir():
        return
    
    for path in sorted(directory.glob("*_mask.tif")):
        yield path
