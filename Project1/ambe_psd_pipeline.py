"""
AmBe Source Pulse Shape Discrimination (PSD) Analysis
======================================================
Analyses neutron/gamma discrimination data from an AmBe radioactive source
using Pulse Height (PH) and Zero-Crossing (ZC) pulse shape parameters.

Pipeline:
    1. Load ROOT data and apply quality cuts.
    2. Fit a double-Gaussian to ZC projections across PH slices to locate
       the valley between neutron and gamma populations.
    3. Fit an exponential curve to the valley locus.
    4. Apply the discrimination cut and plot the neutron-enriched sample.

Dependencies:
    uproot, torch, scikit-learn, scipy, pandas, numpy,
    uncertainties, matplotlib
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uproot
from scipy.optimize import fminbound, leastsq
from uncertainties import ufloat


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CutConfig:
    """Quality cuts applied to the raw ROOT data."""
    ph_min: float = 5_000
    ph_max: float = 75_000
    zc_min: float = 0.0
    zc_max: float = 1.0


@dataclass(frozen=True)
class FitConfig:
    """Parameters governing the valley-finding fit."""
    ph_slice_width: float = 1_000          # half-width of each PH slice [channel]
    zc_bins: int = 100                     # histogram bins for ZC projection
    zc_range: tuple[float, float] = (0.09, 0.45)
    # Initial parameters for double-Gaussian + offset:
    #   [offset, amp1, mean1, sigma1, amp2, mean2, sigma2]
    gauss2_init: list[float] = field(
        default_factory=lambda: [0.0, 400.0, 0.13, 0.01, 600.0, 0.30, 0.12]
    )


@dataclass(frozen=True)
class PlotConfig:
    """Visual settings shared across all figures."""
    hist2d_range: list[list[float]] = field(
        default_factory=lambda: [[5_000, 75_000], [0.0, 0.6]]
    )
    hist2d_bins: list[int] = field(default_factory=lambda: [1_000, 1_000])
    colormap: str = "viridis"
    figure_dpi: int = 150


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(root_path: str | Path, tree_key: str = "reduit;1") -> pd.DataFrame:
    """
    Open a ROOT file and return a DataFrame containing PH_1 and ZC_1 branches.

    Parameters
    ----------
    root_path:
        Path to the ``.root`` file.
    tree_key:
        ROOT tree key to read (default ``"reduit;1"``).

    Returns
    -------
    pd.DataFrame with columns ``PH_1`` (pulse height) and ``ZC_1``
    (zero-crossing pulse shape parameter).
    """
    path = Path(root_path)
    if not path.exists():
        raise FileNotFoundError(f"ROOT file not found: {path}")

    with uproot.open(f"{path}:{tree_key}") as tree:
        df = tree.arrays(["PH_1", "ZC_1"], library="pd")

    return df


def apply_quality_cuts(df: pd.DataFrame, cfg: CutConfig = CutConfig()) -> pd.DataFrame:
    """
    Remove events outside the defined PH and ZC acceptance windows.

    Parameters
    ----------
    df:
        Raw DataFrame with ``PH_1`` and ``ZC_1`` columns.
    cfg:
        Cut thresholds.

    Returns
    -------
    Filtered copy of the input DataFrame.
    """
    mask = (
        df.PH_1.between(cfg.ph_min, cfg.ph_max) &
        df.ZC_1.between(cfg.zc_min, cfg.zc_max)
    )
    filtered = df.loc[mask].copy()
    n_removed = len(df) - len(filtered)
    print(f"Quality cuts: {len(df):,} → {len(filtered):,} events "
          f"({n_removed:,} removed, {100*n_removed/len(df):.1f} %)")
    return filtered


# ---------------------------------------------------------------------------
# Valley-finding model
# ---------------------------------------------------------------------------

def _double_gaussian(params: Sequence[float], x: np.ndarray) -> np.ndarray:
    """
    Evaluate a double Gaussian with a constant offset.

    Model: f(x) = p0 + p1·exp[-½((x-p2)/p3)²] + p4·exp[-½((x-p5)/p6)²]

    Parameters
    ----------
    params:
        ``[offset, amp1, mean1, sigma1, amp2, mean2, sigma2]``
    x:
        Evaluation points.
    """
    p = params
    g1 = p[1] * np.exp(-0.5 * ((x - p[2]) / p[3]) ** 2)
    g2 = p[4] * np.exp(-0.5 * ((x - p[5]) / p[6]) ** 2)
    return p[0] + g1 + g2


def _fit_zc_slice(
    zc_values: pd.Series,
    cfg: FitConfig,
) -> tuple[float, float, float] | None:
    """
    Fit a double Gaussian to a ZC histogram slice and return the valley minimum.

    Parameters
    ----------
    zc_values:
        ZC values for events inside a PH slice.
    cfg:
        Fit configuration.

    Returns
    -------
    ``(valley_position, mean1, mean2)`` on success, ``None`` if the fit fails.
    """
    counts, edges = np.histogram(zc_values, bins=cfg.zc_bins, range=cfg.zc_range)
    bin_centres = 0.5 * (edges[:-1] + edges[1:])

    residuals = lambda p, x, y: y - _double_gaussian(p, x)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, info, ier, _ = leastsq(
            residuals, cfg.gauss2_init, args=(bin_centres, counts), full_output=True
        )

    if ier not in (1, 2, 3, 4):
        return None

    fitted = lambda x: _double_gaussian(result, x)
    mean_lo, mean_hi = sorted([result[2], result[5]])

    # Guard against degenerate fits where both peaks are at the same position
    if abs(mean_hi - mean_lo) < 1e-4:
        return None

    valley = fminbound(fitted, mean_lo, mean_hi, disp=False)
    return float(valley), float(result[2]), float(result[5])


def find_valley_locus(
    df: pd.DataFrame,
    ph_centres: Sequence[float],
    fit_cfg: FitConfig = FitConfig(),
) -> pd.DataFrame:
    """
    Scan across PH slices and record the ZC valley position for each slice.

    For each value in ``ph_centres`` a slice of width
    ``±fit_cfg.ph_slice_width`` is extracted, a double Gaussian is fitted to
    the ZC histogram, and the inter-peak minimum (valley) is recorded.

    Parameters
    ----------
    df:
        Filtered event DataFrame.
    ph_centres:
        PH channel values at which to evaluate the valley.
    fit_cfg:
        Fit settings.

    Returns
    -------
    DataFrame with columns ``ph_centre``, ``valley``, ``peak_lo``, ``peak_hi``.
    Rows where the fit failed are dropped.
    """
    records: list[dict] = []

    for ph in ph_centres:
        half = fit_cfg.ph_slice_width
        mask = df.PH_1.between(ph - half, ph + half)
        n_events = mask.sum()

        if n_events < 50:
            print(f"  PH={ph:6.0f}: skipped (only {n_events} events in slice)")
            continue

        result = _fit_zc_slice(df.loc[mask, "ZC_1"], fit_cfg)
        if result is None:
            print(f"  PH={ph:6.0f}: fit did not converge")
            continue

        valley, peak_lo, peak_hi = result
        records.append(
            {"ph_centre": ph, "valley": valley, "peak_lo": peak_lo, "peak_hi": peak_hi}
        )

    locus = pd.DataFrame(records)
    print(f"\nValley locus: {len(locus)} / {len(ph_centres)} slices fitted successfully.")
    return locus


# ---------------------------------------------------------------------------
# Discrimination-curve fit
# ---------------------------------------------------------------------------

def _exponential_model(params: Sequence[float], x: np.ndarray) -> np.ndarray:
    """
    Evaluate  f(x) = p0 + p1·exp(p2·x).

    Parameters
    ----------
    params:
        ``[offset, amplitude, decay_rate]``
    x:
        Evaluation points.
    """
    p = params
    return p[0] + p[1] * np.exp(p[2] * x)


def fit_discrimination_curve(
    locus: pd.DataFrame,
    init: Sequence[float] = (0.16, 0.10, -5e-5),
) -> np.ndarray:
    """
    Fit an exponential to the valley locus to produce a PSD discrimination curve.

    The model is  PSP_cut(PH) = p0 + p1·exp(p2·PH),  fitted by nonlinear
    least squares.

    Parameters
    ----------
    locus:
        DataFrame returned by :func:`find_valley_locus`.
    init:
        Initial parameter guess ``[offset, amplitude, decay_rate]``.

    Returns
    -------
    Fitted parameter array ``[p0, p1, p2]``.
    """
    residuals = lambda p, x, y: y - _exponential_model(p, x)
    params, _, ier, msg = leastsq(
        residuals, init,
        args=(locus.ph_centre.values, locus.valley.values),
        full_output=True,
    )
    if ier not in (1, 2, 3, 4):
        raise RuntimeError(f"Exponential fit did not converge: {msg}")

    print(
        f"Discrimination curve:  PSP = {params[0]:.4f} + "
        f"{params[1]:.4f}·exp({params[2]:.3e}·PH)"
    )
    return params


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _base_hist2d(
    df: pd.DataFrame,
    cfg: PlotConfig = PlotConfig(),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Draw the PH vs ZC 2-D histogram and return the Axes object."""
    if ax is None:
        _, ax = plt.subplots()
    ax.hist2d(
        df.PH_1, df.ZC_1,
        range=cfg.hist2d_range,
        bins=cfg.hist2d_bins,
        cmap=cfg.colormap,
    )
    ax.set_xlabel("Pulse Height [channel]")
    ax.set_ylabel("Pulse Shape Parameter (ZC)")
    return ax


def plot_raw_2d(
    df: pd.DataFrame,
    plot_cfg: PlotConfig = PlotConfig(),
    save_path: str | Path | None = None,
) -> None:
    """Plot the uncut PH vs ZC scatter density."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=plot_cfg.figure_dpi)
    _base_hist2d(df, plot_cfg, ax)
    ax.set_title("Raw PH vs ZC (after quality cuts)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    plt.show()


def plot_valley_locus(
    df: pd.DataFrame,
    locus: pd.DataFrame,
    plot_cfg: PlotConfig = PlotConfig(),
    save_path: str | Path | None = None,
) -> None:
    """Overlay the fitted valley locus on the PH vs ZC histogram."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=plot_cfg.figure_dpi)
    _base_hist2d(df, plot_cfg, ax)
    ax.scatter(
        locus.ph_centre, locus.valley,
        s=12, color="red", label="Valley locus", zorder=3,
    )
    ax.legend()
    ax.set_title("PSD valley locus from double-Gaussian fits")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    plt.show()


def plot_discrimination_curve(
    df: pd.DataFrame,
    locus: pd.DataFrame,
    params: np.ndarray,
    plot_cfg: PlotConfig = PlotConfig(),
    save_path: str | Path | None = None,
) -> None:
    """Plot valley locus with the fitted exponential discrimination curve."""
    ph_grid = np.linspace(*plot_cfg.hist2d_range[0], 500)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=plot_cfg.figure_dpi)
    _base_hist2d(df, plot_cfg, ax)
    ax.scatter(locus.ph_centre, locus.valley, s=12, color="red",
               label="Valley locus", zorder=3)
    ax.plot(ph_grid, _exponential_model(params, ph_grid),
            color="orange", lw=1.5, label="Exponential fit")
    ax.legend()
    ax.set_title("PSD discrimination curve")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    plt.show()


def plot_neutron_sample(
    df_neutron: pd.DataFrame,
    locus: pd.DataFrame,
    params: np.ndarray,
    plot_cfg: PlotConfig = PlotConfig(),
    save_path: str | Path | None = None,
) -> None:
    """Plot the neutron-enriched sample after applying the PSD cut."""
    ph_grid = np.linspace(*plot_cfg.hist2d_range[0], 500)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=plot_cfg.figure_dpi)
    _base_hist2d(df_neutron, plot_cfg, ax)
    ax.scatter(locus.ph_centre, locus.valley, s=12, color="red",
               label="Valley locus", zorder=3)
    ax.plot(ph_grid, _exponential_model(params, ph_grid),
            color="orange", lw=1.5, label="Discrimination cut")
    ax.legend()
    ax.set_title("Neutron-enriched sample (ZC above discrimination curve)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_psd_analysis(
    root_path: str | Path,
    output_dir: str | Path = Path("."),
    ph_step: float = 1_000,
    cut_cfg: CutConfig = CutConfig(),
    fit_cfg: FitConfig = FitConfig(),
    plot_cfg: PlotConfig = PlotConfig(),
) -> dict:
    """
    Execute the full PSD analysis pipeline.

    Steps
    -----
    1. Load ROOT data and apply quality cuts.
    2. Scan PH slices to locate the neutron/gamma valley.
    3. Fit an exponential discrimination curve to the valley locus.
    4. Select the neutron-enriched sample and produce output figures.

    Parameters
    ----------
    root_path:
        Path to the ``.root`` input file.
    output_dir:
        Directory in which to save output figures.
    ph_step:
        Spacing between PH slice centres [channel].
    cut_cfg, fit_cfg, plot_cfg:
        Configuration dataclasses (use defaults or override as needed).

    Returns
    -------
    dict with keys:
        ``"data"``         – filtered DataFrame,
        ``"locus"``        – valley-locus DataFrame,
        ``"curve_params"`` – exponential fit parameters,
        ``"neutrons"``     – neutron-enriched DataFrame.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- 1. Data loading and cuts -------------------------------------------
    print("=" * 60)
    print("Step 1 — Loading data")
    print("=" * 60)
    df_raw = load_data(root_path)
    df = apply_quality_cuts(df_raw, cut_cfg)

    plot_raw_2d(df, plot_cfg, save_path=out / "01_raw_ph_vs_zc.png")

    # --- 2. Valley locus scan ------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 2 — Scanning PH slices for valley positions")
    print("=" * 60)
    ph_centres = np.arange(cut_cfg.ph_min + ph_step, cut_cfg.ph_max, ph_step)
    locus = find_valley_locus(df, ph_centres, fit_cfg)

    plot_valley_locus(df, locus, plot_cfg, save_path=out / "02_valley_locus.png")

    # --- 3. Discrimination curve fit ----------------------------------------
    print("\n" + "=" * 60)
    print("Step 3 — Fitting exponential discrimination curve")
    print("=" * 60)
    curve_params = fit_discrimination_curve(locus)

    plot_discrimination_curve(
        df, locus, curve_params, plot_cfg,
        save_path=out / "03_discrimination_curve.png",
    )

    # --- 4. Neutron selection ------------------------------------------------
    print("\n" + "=" * 60)
    print("Step 4 — Applying PSD cut")
    print("=" * 60)
    cut_values = _exponential_model(curve_params, df.PH_1.values)
    df_neutron = df.loc[df.ZC_1.values > cut_values].copy()

    frac = 100 * len(df_neutron) / len(df)
    print(f"Events above cut: {len(df_neutron):,} / {len(df):,}  ({frac:.1f} %)")

    plot_neutron_sample(
        df_neutron, locus, curve_params, plot_cfg,
        save_path=out / "04_neutron_sample.png",
    )

    print("\nAnalysis complete.  Figures saved to:", out.resolve())
    return {
        "data": df,
        "locus": locus,
        "curve_params": curve_params,
        "neutrons": df_neutron,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_psd_analysis(
        root_path="../Data/2022-08-31_18h53_AmBe_analyse.root",
        output_dir="figures",
        ph_step=1_000,
    )
