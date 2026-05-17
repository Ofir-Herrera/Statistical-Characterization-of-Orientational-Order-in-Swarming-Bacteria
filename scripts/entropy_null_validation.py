"""
entropy_null_validation.py
==========================
Validates whether the entropy values computed from experimental data
reflect genuine physical structure, or are inflated by finite-N statistical
artifacts.

The Test
--------
For each density bin in the experimental data, we generate M Poisson
(completely random) synthetic frames with the SAME N as that bin.
A truly uncorrelated system should yield h ≈ 0 by definition of the
functional — but with finite N and a finite q-grid, numerical noise
pushes h slightly negative even for Poisson data.

We call this the "Poisson baseline" h_baseline(N).

Three outputs per density bin
------------------------------
1. h_exp         — mean entropy from experimental frames
2. h_poisson     — mean entropy from Poisson frames at same N
3. h_corrected   = h_exp - h_poisson   (bias-corrected signal)
4. SNR           = |h_exp| / |h_poisson|  (signal-to-noise ratio)

Interpretation
--------------
SNR >> 1  →  the experimental signal is real, not a finite-N artifact.
SNR ≈ 1   →  the signal is dominated by numerical noise; interpret with care.
h_corrected gives the physically meaningful excess entropy.

Usage
-----
python entropy_null_validation.py \\
    --datasets ccw4 02.09.24-0min-5.5hr \\
    --data_root data/features \\
    --output_dir results/entropy_validation \\
    --n_poisson_frames 200
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tqdm import tqdm

from bacteria_analysis.config import PIXEL_SIZE_UM
from bacteria_analysis.analysis.entropy import compute_entropy_single

# Reuse loading and binning from main script
from entropy_analysis import load_dataset, STYLE, ENTROPY_COMPONENTS, DATASET_COLORS


# =============================================================================
# Poisson frame generator
# =============================================================================

def generate_poisson_frame(
    N: int,
    image_shape: tuple[int, int],
    *,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """
    Generate a single Poisson (completely random) frame with N bacteria.

    Positions are drawn uniformly in the image; orientations are drawn
    uniformly in [0, π) (nematic symmetry — head-tail invariant).

    Parameters
    ----------
    N : int
        Number of bacteria.
    image_shape : tuple[int, int]
        (height, width) in pixels.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    pd.DataFrame with columns: centroid-0, centroid-1, orientation
    """
    if rng is None:
        rng = np.random.default_rng()

    H, W = image_shape
    return pd.DataFrame({
        "centroid-0":  rng.uniform(0, H, size=N),          # y (row)
        "centroid-1":  rng.uniform(0, W, size=N),          # x (col)
        "orientation": rng.uniform(0, np.pi, size=N),      # nematic: [0, π)
    })


# =============================================================================
# Core validation: Poisson baseline per N
# =============================================================================

def compute_poisson_baseline(
    N: int,
    image_shape: tuple[int, int],
    *,
    n_frames: int = 200,
    q_max_um: float = 1.0,
    pixel_size: float = PIXEL_SIZE_UM,
    seed: int = 42,
) -> dict[str, float]:
    """
    Compute mean entropy of n_frames Poisson frames at bacteria count N.

    Returns
    -------
    dict with keys: h_total, h_ex_S, h_ex_D2, h_cross  (mean and se)
    """
    rng = np.random.default_rng(seed)
    results = {k: [] for k in ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]}

    for _ in range(n_frames):
        df = generate_poisson_frame(N, image_shape, rng=rng)
        try:
            res = compute_entropy_single(df, image_shape,
                                         q_max_um=q_max_um,
                                         pixel_size=pixel_size)
            results["h_total"].append(res.h_ex_M)
            results["h_ex_S"].append(res.h_ex_S)
            results["h_ex_D2"].append(res.h_ex_D2)
            results["h_cross"].append(res.h_cross)
        except Exception:
            continue

    out = {}
    for k, vals in results.items():
        arr = np.array(vals)
        out[f"{k}_mean"] = float(arr.mean()) if len(arr) > 0 else np.nan
        out[f"{k}_se"]   = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else np.nan
    return out


# =============================================================================
# Full validation pipeline
# =============================================================================

def run_validation(
    dataframes: list[pd.DataFrame],
    shapes: list[tuple[int, int]],
    counts: np.ndarray,
    *,
    density_bins: int = 15,
    n_poisson_frames: int = 200,
    q_max_um: float = 1.0,
    pixel_size: float = PIXEL_SIZE_UM,
    min_frames_per_bin: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    For each density bin: compute experimental entropy AND Poisson baseline,
    then derive bias-corrected entropy and SNR.

    Returns
    -------
    pd.DataFrame with columns:
        rho_um2, mean_N, n_frames,
        {comp}_exp_mean, {comp}_exp_se,
        {comp}_poisson_mean, {comp}_poisson_se,
        {comp}_corrected,          # exp - poisson
        {comp}_snr                 # |exp| / |poisson|
    for comp in [h_total, h_ex_S, h_ex_D2, h_cross]
    """
    H, W = shapes[0]
    area_um2 = (H * pixel_size) * (W * pixel_size)

    percentiles = np.linspace(0, 100, density_bins + 1)
    bin_edges   = np.unique(np.percentile(counts, percentiles))
    n_actual_bins = len(bin_edges) - 1
    components = ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]

    rows = []

    for k in range(n_actual_bins):
        lo, hi = bin_edges[k], bin_edges[k + 1]
        mask = ((counts >= lo) & (counts <= hi)) if k == n_actual_bins - 1 \
               else ((counts >= lo) & (counts < hi))
        idx = np.where(mask)[0]

        if len(idx) < min_frames_per_bin:
            continue

        # ── Experimental entropy ──────────────────────────────────────────
        exp = {c: [] for c in components}
        for i in idx:
            try:
                res = compute_entropy_single(dataframes[i], shapes[i],
                                              q_max_um=q_max_um,
                                              pixel_size=pixel_size)
                exp["h_total"].append(res.h_ex_M)
                exp["h_ex_S"].append(res.h_ex_S)
                exp["h_ex_D2"].append(res.h_ex_D2)
                exp["h_cross"].append(res.h_cross)
            except Exception:
                continue

        if len(exp["h_total"]) < min_frames_per_bin:
            continue

        mean_N = float(counts[idx].mean())
        rho    = mean_N / area_um2
        n_exp  = len(exp["h_total"])

        # ── Poisson baseline at same N ────────────────────────────────────
        if verbose:
            print(f"  bin [{lo:.0f}–{hi:.0f}]  ρ={rho:.4f}  N≈{mean_N:.0f} "
                  f"→ computing Poisson baseline ({n_poisson_frames} frames)...")

        baseline = compute_poisson_baseline(
            int(round(mean_N)), shapes[0],
            n_frames=n_poisson_frames,
            q_max_um=q_max_um,
            pixel_size=pixel_size,
            seed=k,   # different seed per bin
        )

        # ── Assemble row ──────────────────────────────────────────────────
        row = {
            "bin_label": f"{lo:.0f}–{hi:.0f}",
            "mean_N":    mean_N,
            "rho_um2":   rho,
            "n_frames":  n_exp,
        }

        for comp in components:
            e_vals = np.array(exp[comp])
            e_mean = float(e_vals.mean())
            e_se   = float(e_vals.std(ddof=1) / np.sqrt(n_exp))
            p_mean = baseline[f"{comp}_mean"]

            corrected = e_mean - p_mean
            snr = abs(e_mean) / abs(p_mean) if abs(p_mean) > 1e-12 else np.nan

            row[f"{comp}_exp_mean"]     = e_mean
            row[f"{comp}_exp_se"]       = e_se
            row[f"{comp}_poisson_mean"] = p_mean
            row[f"{comp}_poisson_se"]   = baseline[f"{comp}_se"]
            row[f"{comp}_corrected"]    = corrected
            row[f"{comp}_snr"]          = snr

        rows.append(row)
        if verbose:
            print(f"    h_total: exp={row['h_total_exp_mean']:.3f}  "
                  f"poisson={row['h_total_poisson_mean']:.3f}  "
                  f"corrected={row['h_total_corrected']:.3f}  "
                  f"SNR={row['h_total_snr']:.1f}")

    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================

def plot_validation(
    results: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
) -> None:
    """
    4-panel figure per component:
      Left : experimental vs. Poisson baseline
      Right: bias-corrected signal with SNR annotation
    """
    components = ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]
    x   = results["rho_um2"].to_numpy()
    x_N = results["mean_N"].to_numpy()

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle(
            f"Finite-N Bias Validation — {dataset_name}\n"
            r"Top: Exp vs Poisson baseline  |  Bottom: Corrected signal ($h_\mathrm{exp} - h_\mathrm{Poisson}$)",
            fontsize=14, y=1.01,
        )

        for col, comp in enumerate(components):
            cfg  = ENTROPY_COMPONENTS[comp]
            e_y  = results[f"{comp}_exp_mean"].to_numpy()
            e_ye = results[f"{comp}_exp_se"].to_numpy()
            p_y  = results[f"{comp}_poisson_mean"].to_numpy()
            p_ye = results[f"{comp}_poisson_se"].to_numpy()
            corr = results[f"{comp}_corrected"].to_numpy()
            snr  = results[f"{comp}_snr"].to_numpy()

            # ── Top panel: exp vs Poisson ─────────────────────────────────
            ax_top = axes[0, col]
            ax_top.plot(x, e_y, color=cfg["color"], ls=cfg["ls"],
                        lw=2.2, label="Experimental")
            ax_top.fill_between(x, e_y - e_ye, e_y + e_ye,
                                color=cfg["color"], alpha=0.15)
            ax_top.plot(x, p_y, color="gray", ls="--", lw=1.5,
                        label="Poisson baseline")
            ax_top.fill_between(x, p_y - p_ye, p_y + p_ye,
                                color="gray", alpha=0.2)
            ax_top.axhline(0, color="lightgray", lw=1, ls=":")
            ax_top.set_title(cfg["label"])
            ax_top.set_xlabel(r"$\rho$ [bact/μm²]")
            ax_top.set_ylabel("Excess entropy")
            ax_top.legend(fontsize=9)

            # Secondary N axis
            ax2 = ax_top.twiny()
            ax2.set_xlim(ax_top.get_xlim())
            tick_idx = np.linspace(0, len(x) - 1, min(5, len(x)), dtype=int)
            ax2.set_xticks(x[tick_idx])
            ax2.set_xticklabels([f"{n:.0f}" for n in x_N[tick_idx]], fontsize=8)
            ax2.set_xlabel("Mean $N$", fontsize=8)

            # ── Bottom panel: corrected + SNR ─────────────────────────────
            ax_bot = axes[1, col]
            ax_bot.plot(x, corr, color=cfg["color"], ls=cfg["ls"], lw=2.2,
                        label="Corrected")
            ax_bot.fill_between(x, corr - e_ye, corr + e_ye,
                                color=cfg["color"], alpha=0.15)
            ax_bot.axhline(0, color="gray", lw=1, ls="--", alpha=0.5)

            # Annotate mean SNR
            valid_snr = snr[~np.isnan(snr)]
            if len(valid_snr):
                ax_bot.text(0.97, 0.05,
                            f"Mean SNR = {valid_snr.mean():.1f}×",
                            transform=ax_bot.transAxes,
                            ha="right", va="bottom", fontsize=10,
                            color=cfg["color"],
                            bbox=dict(boxstyle="round,pad=0.3",
                                      fc="white", ec=cfg["color"], alpha=0.8))

            ax_bot.set_title(f"Bias-corrected {cfg['label']}")
            ax_bot.set_xlabel(r"$\rho$ [bact/μm²]")
            ax_bot.set_ylabel(r"$h_\mathrm{exp} - h_\mathrm{Poisson}$")
            ax_bot.xaxis.set_minor_locator(ticker.AutoMinorLocator())

        fig.tight_layout()
        out = output_dir / f"validation_{dataset_name}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


def plot_snr_summary(
    all_val: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """
    Bar chart of mean SNR per component per dataset.
    Makes it easy to see which components are physically significant.
    """
    components = ["h_total", "h_ex_S", "h_ex_D2", "h_cross"]
    labels     = [ENTROPY_COMPONENTS[c]["label"] for c in components]
    x_pos      = np.arange(len(components))
    width      = 0.8 / len(all_val)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))

        for i, (name, results) in enumerate(all_val.items()):
            color  = DATASET_COLORS[i % len(DATASET_COLORS)]
            means  = [results[f"{c}_snr"].mean() for c in components]
            offset = (i - len(all_val) / 2 + 0.5) * width
            bars   = ax.bar(x_pos + offset, means, width * 0.9,
                            label=name, color=color, alpha=0.85)

            # Label bars with value
            for bar, val in zip(bars, means):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.3,
                            f"{val:.1f}×", ha="center", va="bottom",
                            fontsize=9, color=color)

        ax.axhline(1, color="red", ls="--", lw=1.5,
                   label="SNR = 1 (noise floor)")
        ax.axhline(3, color="orange", ls=":", lw=1,
                   label="SNR = 3 (weak signal)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel("Mean SNR  ($|h_\\mathrm{exp}| / |h_\\mathrm{Poisson}|$)",
                      fontsize=12)
        ax.set_title("Signal-to-Noise Ratio per Entropy Component\n"
                     "SNR > 1 → physical signal exceeds finite-N baseline",
                     fontsize=13)
        ax.legend(fontsize=10)
        ax.set_ylim(bottom=0)
        fig.tight_layout()

        out = output_dir / "snr_summary.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  → saved: {out}")


# =============================================================================
# Main
# =============================================================================

def run_validation_pipeline(
    datasets: list[str],
    *,
    data_root: Path = Path("data/features"),
    output_dir: Path = Path("results/entropy_validation"),
    density_bins: int = 10,
    n_poisson_frames: int = 200,
    q_max_um: float = 1.0,
    min_bacteria: int = 50,
    min_frames_per_bin: int = 5,
    image_shape: tuple[int, int] = (1024, 1024),
    pixel_size: float = PIXEL_SIZE_UM,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:

    output_dir.mkdir(parents=True, exist_ok=True)
    all_val: dict[str, pd.DataFrame] = {}

    for name in datasets:
        folder = data_root / name
        if not folder.exists():
            warnings.warn(f"Folder not found: {folder} — skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"  Validating: {name}")
        print(f"{'='*60}")

        try:
            dataframes, shapes, counts = load_dataset(
                folder, min_bacteria=min_bacteria,
                image_shape=image_shape, pixel_size=pixel_size,
                verbose=verbose,
            )
        except FileNotFoundError as e:
            warnings.warn(str(e))
            continue

        results = run_validation(
            dataframes, shapes, counts,
            density_bins=density_bins,
            n_poisson_frames=n_poisson_frames,
            q_max_um=q_max_um,
            pixel_size=pixel_size,
            min_frames_per_bin=min_frames_per_bin,
            verbose=verbose,
        )

        if results.empty:
            warnings.warn(f"No results for {name}.")
            continue

        all_val[name] = results

        csv_path = output_dir / f"validation_{name}.csv"
        results.to_csv(csv_path, index=False, float_format="%.6f")
        print(f"\n  → saved CSV: {csv_path}")

        plot_validation(results, name, output_dir)

    if len(all_val) > 0:
        plot_snr_summary(all_val, output_dir)

    print(f"\n✓ Validation complete. Results saved to: {output_dir}")
    return all_val


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Finite-N bias validation for entropy analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data_root", type=Path, default=Path("data/features"))
    parser.add_argument("--output_dir", type=Path,
                        default=Path("results/entropy_validation"))
    parser.add_argument("--density_bins", type=int, default=10)
    parser.add_argument("--n_poisson_frames", type=int, default=200,
                        help="Poisson frames per bin (more = more accurate baseline)")
    parser.add_argument("--q_max_um", type=float, default=1.0)
    parser.add_argument("--min_bacteria", type=int, default=50)
    parser.add_argument("--min_frames_per_bin", type=int, default=5)
    parser.add_argument("--image_height", type=int, default=1024)
    parser.add_argument("--image_width", type=int, default=1024)
    parser.add_argument("--pixel_size", type=float, default=PIXEL_SIZE_UM)
    args = parser.parse_args()

    run_validation_pipeline(
        datasets=args.datasets,
        data_root=args.data_root,
        output_dir=args.output_dir,
        density_bins=args.density_bins,
        n_poisson_frames=args.n_poisson_frames,
        q_max_um=args.q_max_um,
        min_bacteria=args.min_bacteria,
        min_frames_per_bin=args.min_frames_per_bin,
        image_shape=(args.image_height, args.image_width),
        pixel_size=args.pixel_size,
        verbose=True,
    )