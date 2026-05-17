"""
Tests for RDF computation functions.

These tests verify that RDF functions produce correct results
for known synthetic distributions.
"""
import numpy as np
import pandas as pd
import pytest

from bacteria_analysis.analysis import (
    compute_rdf,
    compute_nematic_rdf,
    compute_body_rdf,
)


class TestBasicRDF:
    """Tests for basic centroid-based RDF."""
    
    def test_random_distribution_approaches_one(self):
        """RDF of random points should approach 1.0 at large r."""
        # Generate random points
        np.random.seed(42)
        N = 500
        W, H = 1000, 1000
        
        df = pd.DataFrame({
            "centroid-0": np.random.uniform(0, H, N),
            "centroid-1": np.random.uniform(0, W, N),
        })
        
        r, g, meta = compute_rdf(df, (H, W), r_max=200.0, dr=5.0)
        
        # At large r, g(r) should be close to 1
        large_r_mask = (r > 50) & (r < 150)
        g_large_r = g[large_r_mask]
        
        # Should be within 20% of 1.0
        assert np.nanmean(g_large_r) == pytest.approx(1.0, rel=0.2)
    
    def test_minimum_particles(self):
        """Should raise error with fewer than 2 particles."""
        df = pd.DataFrame({
            "centroid-0": [100.0],
            "centroid-1": [100.0],
        })
        
        with pytest.raises(ValueError, match="at least 2"):
            compute_rdf(df, (500, 500))
    
    def test_missing_columns(self):
        """Should raise error if required columns missing."""
        df = pd.DataFrame({
            "x": [100.0, 200.0],
            "y": [100.0, 200.0],
        })
        
        with pytest.raises(ValueError, match="centroid"):
            compute_rdf(df, (500, 500))
    
    def test_returns_correct_shapes(self):
        """Output arrays should have consistent shapes."""
        np.random.seed(42)
        N = 100
        df = pd.DataFrame({
            "centroid-0": np.random.uniform(0, 500, N),
            "centroid-1": np.random.uniform(0, 500, N),
        })
        
        r, g, meta = compute_rdf(df, (500, 500), r_max=100.0, dr=5.0)
        
        assert r.shape == g.shape
        assert len(r) > 0
        assert meta["N"] == N


class TestNematicRDF:
    """Tests for orientation-weighted RDF."""
    
    def test_random_orientations_approach_one(self):
        """Random orientations should give g(r) ≈ 1.0."""
        np.random.seed(42)
        N = 500
        W, H = 1000, 1000
        
        df = pd.DataFrame({
            "centroid-0": np.random.uniform(0, H, N),
            "centroid-1": np.random.uniform(0, W, N),
            "orientation": np.random.uniform(0, 2 * np.pi, N),
        })
        
        r, g, meta = compute_nematic_rdf(df, (H, W), r_max=200.0, dr=5.0)
        
        # Should be close to 1.0 for random orientations
        large_r_mask = (r > 50) & (r < 150)
        g_large_r = g[large_r_mask]
        
        assert np.nanmean(g_large_r) == pytest.approx(1.0, rel=0.2)
    
    def test_aligned_particles_greater_than_one(self):
        """Aligned particles should have g(r) > 1."""
        np.random.seed(42)
        N = 200
        W, H = 1000, 1000
        
        # All particles aligned (same orientation)
        df = pd.DataFrame({
            "centroid-0": np.random.uniform(100, H-100, N),
            "centroid-1": np.random.uniform(100, W-100, N),
            "orientation": np.full(N, np.pi / 4),  # All at 45°
        })
        
        r, g, meta = compute_nematic_rdf(df, (H, W), r_max=100.0, dr=5.0)
        
        # Aligned particles should have g > 1
        valid_mask = ~np.isnan(g) & (r > 10) & (r < 80)
        if np.any(valid_mask):
            assert np.nanmean(g[valid_mask]) > 1.0


class TestBodyRDF:
    """Tests for 3-point body RDF."""
    
    def test_random_distribution(self):
        """Body RDF of random particles should approach 1.0."""
        np.random.seed(42)
        N = 300
        W, H = 1000, 1000
        
        df = pd.DataFrame({
            "centroid-0": np.random.uniform(100, H-100, N),
            "centroid-1": np.random.uniform(100, W-100, N),
            "orientation": np.random.uniform(0, 2 * np.pi, N),
            "major_axis_length": np.full(N, 30.0),
        })
        
        r, g, meta = compute_body_rdf(
            df, (H, W), 
            r_max_um=20.0, 
            dr_um=1.0,
            r_min_um=5.0,
            pixel_size=0.1,  # Simple conversion for test
        )
        
        # Should be close to 1.0
        valid_mask = ~np.isnan(g)
        if np.any(valid_mask):
            assert np.nanmean(g[valid_mask]) == pytest.approx(1.0, rel=0.3)
    
    def test_missing_columns(self):
        """Should raise error without required columns."""
        df = pd.DataFrame({
            "centroid-0": [100.0, 200.0],
            "centroid-1": [100.0, 200.0],
            # Missing: orientation, major_axis_length
        })
        
        with pytest.raises(ValueError, match="Missing"):
            compute_body_rdf(df, (500, 500))


@pytest.fixture
def random_bacteria_df():
    """Fixture for random bacteria DataFrame."""
    np.random.seed(42)
    N = 200
    return pd.DataFrame({
        "centroid-0": np.random.uniform(50, 450, N),
        "centroid-1": np.random.uniform(50, 450, N),
        "orientation": np.random.uniform(0, 2 * np.pi, N),
        "major_axis_length": np.random.uniform(20, 40, N),
    })


def test_all_rdf_methods_consistent(random_bacteria_df):
    """All RDF methods should give similar results for random data."""
    df = random_bacteria_df
    shape = (500, 500)
    
    # Basic RDF
    r1, g1, _ = compute_rdf(df, shape, r_max=150, dr=5.0)
    
    # Nematic RDF
    r2, g2, _ = compute_nematic_rdf(df, shape, r_max=150, dr=5.0)
    
    # All should be around 1.0 for random data
    for g, name in [(g1, "basic"), (g2, "nematic")]:
        valid = ~np.isnan(g) & (r1 > 20) & (r1 < 100)
        if np.any(valid):
            mean_g = np.nanmean(g[valid])
            assert 0.5 < mean_g < 1.5, f"{name} RDF out of range: {mean_g}"
