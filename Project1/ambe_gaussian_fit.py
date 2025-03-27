"""
AmBe source — exploratory Gaussian fitting on ZC pulse-shape distributions.

Loads PH and ZC data from a ROOT file, applies quality cuts, and fits
progressively more detailed models to a ZC histogram slice at PH ≈ 30 000:
    1. Single Gaussian per peak via piecewise linear regression.
    2. Piecewise quadratic regression on the log-count spectrum.
    3. Full double-Gaussian via nonlinear least squares.

These fits provide intuition about neutron/gamma separation in ZC space
before running the complete pipeline in ambe_psd_pipeline.py.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.linear_model as skl
import uncertainties
import uproot
from scipy.optimize import leastsq


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(root_path: str) -> pd.DataFrame:
    """
    Open a ROOT file and return a quality-cut DataFrame with PH_1 and ZC_1.

    Quality cuts applied:  5 000 ≤ PH_1 ≤ 75 000  and  0 ≤ ZC_1 ≤ 1.

    Parameters
    ----------
    root_path : str
        Path to the ``.root`` file (tree key ``"reduit;1"``).

    Returns
    -------
    pd.DataFrame
    """
    with uproot.open(f"{root_path}:reduit;1") as tree:
        df = tree.arrays(["PH_1", "ZC_1"], library="pd")

    mask = (
        (df.PH_1 >= 5_000) & (df.PH_1 <= 75_000) &
        (df.ZC_1 >= 0) & (df.ZC_1 <= 1)
    )
    filtered = df.loc[mask].copy()
    print(f"Events after cuts: {len(filtered):,} / {len(df):,}")
    return filtered


# ---------------------------------------------------------------------------
# Histogram helper
# ---------------------------------------------------------------------------

def build_zc_histogram(zc_values: pd.Series,
                       n_bins: int = 100,
                       zc_range: tuple = (0.09, 0.29)) -> pd.DataFrame:
    """
    Histogram ZC values and return a DataFrame with bin centres and counts.

    Parameters
    ----------
    zc_values : pd.Series
        ZC data for the selected PH slice.
    n_bins : int
        Number of histogram bins.
    zc_range : tuple of (float, float)
        Histogram range.

    Returns
    -------
    pd.DataFrame with columns ``PSP`` (bin centre) and ``counts``.
    """
    counts, edges = np.histogram(zc_values, bins=n_bins, range=zc_range)
    return pd.DataFrame({
        "PSP":    0.5 * (edges[:-1] + edges[1:]),
        "counts": counts.astype(float),
    })


# ---------------------------------------------------------------------------
# Model 1: piecewise single-Gaussian basis via linear regression
# ---------------------------------------------------------------------------

def fit_gaussian_basis(slice_df: pd.DataFrame, hist: pd.DataFrame) -> None:
    """
    Fit each peak with a single Gaussian basis function via linear regression.

    Two Gaussians are constructed — one centred on the gamma peak
    (ZC ∈ [0.10, 0.17]) and one on the neutron peak (ZC ∈ [0.19, 0.27]) —
    using the sample mean and std as shape parameters.  Linear regression
    then scales the two basis functions to match the histogram counts.
    """
    def _gauss(x, mean, std):
        return np.exp(-(x - mean)**2 / (2 * std**2))

    X = pd.DataFrame(0.0, index=hist.index, columns=["a1", "a2"])

    for col, zc_lo, zc_hi in [("a1", 0.10, 0.17), ("a2", 0.19, 0.27)]:
        peak_zc = slice_df.ZC_1[(slice_df.ZC_1 >= zc_lo) & (slice_df.ZC_1 <= zc_hi)]
        bin_mask = (hist.PSP >= zc_lo) & (hist.PSP <= zc_hi)
        X.loc[bin_mask, col] = _gauss(hist.loc[bin_mask, "PSP"],
                                      peak_zc.mean(), peak_zc.std())

    clf = skl.LinearRegression().fit(X, hist.counts)
    y_fit = clf.predict(X)

    print(f"Gaussian basis — coeff: {clf.coef_}  intercept: {clf.intercept_:.3f}")

    plt.figure()
    plt.hist(slice_df.ZC_1, bins=100, range=(0.09, 0.29), label="Data")
    plt.plot(hist.PSP, y_fit, label="Gaussian basis fit")
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title("Single-Gaussian basis fit")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fit_gaussian_basis.png")
    plt.show()


# ---------------------------------------------------------------------------
# Model 2: piecewise quadratic on log counts
# ---------------------------------------------------------------------------

def fit_log_quadratic(slice_df: pd.DataFrame, hist: pd.DataFrame) -> None:
    """
    Fit a piecewise quadratic to the log of the histogram counts.

    Columns [a1, a2, a3] span the gamma peak; [b1, b2, b3] the neutron peak.
    Fitting in log-count space linearises the Gaussian shape.
    """
    log_counts = np.log(
        hist.counts, where=(hist.counts != 0),
        out=np.zeros_like(hist.counts.values, dtype=float),
    )

    X = pd.DataFrame(0.0, index=hist.index,
                     columns=["a1", "a2", "a3", "b1", "b2", "b3"])

    for prefix, lo, hi in [("a", 0.10, 0.17), ("b", 0.19, 0.27)]:
        mask = (hist.PSP >= lo) & (hist.PSP <= hi)
        X.loc[mask, f"{prefix}1"] = hist.loc[mask, "PSP"] ** 2
        X.loc[mask, f"{prefix}2"] = hist.loc[mask, "PSP"]
        X.loc[mask, f"{prefix}3"] = 1.0

    clf = skl.LinearRegression().fit(X, log_counts)
    y_fit = np.exp(clf.predict(X))

    print(f"Log-quadratic — coeff: {clf.coef_}  intercept: {clf.intercept_:.3f}")

    plt.figure()
    plt.hist(slice_df.ZC_1, bins=100, range=(0.09, 0.29), label="Data")
    plt.plot(hist.PSP, y_fit, label="Log-quadratic fit (exponentiated)")
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title("Piecewise quadratic on log-counts")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fit_log_quadratic.png")
    plt.show()


# ---------------------------------------------------------------------------
# Model 3: double-Gaussian via nonlinear least squares
# ---------------------------------------------------------------------------

def fit_double_gaussian(slice_df: pd.DataFrame, hist: pd.DataFrame) -> None:
    """
    Fit a double Gaussian + constant offset to the ZC histogram.

    Model: f(x) = p0 + p1·exp[-½((x-p2)/p3)²] + p4·exp[-½((x-p5)/p6)²]
    Parameters p = [offset, amp1, mean1, sigma1, amp2, mean2, sigma2].
    """
    def _model(p, x):
        g1 = p[1] * np.exp(-0.5 * ((x - p[2]) / p[3]) ** 2)
        g2 = p[4] * np.exp(-0.5 * ((x - p[5]) / p[6]) ** 2)
        return p[0] + g1 + g2

    init = [0.0, 400.0, 0.13, 0.01, 500.0, 0.23, 0.01]
    params, _ = leastsq(
        lambda p, x, y: y - _model(p, x),
        init,
        args=(hist.PSP.values, hist.counts.values),
    )
    print(f"Double-Gaussian parameters: {params}")

    plt.figure()
    plt.hist(slice_df.ZC_1, bins=100, range=(0.09, 0.29), label="Data")
    plt.plot(hist.PSP, _model(params, hist.PSP.values), label="Double-Gaussian fit")
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title("Double-Gaussian nonlinear least-squares fit")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fit_double_gaussian.png")
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    root_path = "../Data/2022-08-31_18h53_AmBe_analyse.root"
    df = load_data(root_path)

    print(df.describe(percentiles=[0.01, 0.5, 0.99]))

    # 2-D PH vs ZC overview
    plt.figure()
    plt.hist2d(df.PH_1, df.ZC_1, range=[[5_000, 75_000], [0, 1]],
               bins=[1_000, 1_000])
    plt.xlabel("Pulse Height [channel]")
    plt.ylabel("Pulse Shape Parameter (ZC)")
    plt.title("PH vs ZC — all events")
    plt.tight_layout()
    plt.show()

    # Marginal ZC distribution
    plt.figure()
    plt.hist(df.ZC_1, bins=1000)
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title("ZC distribution — all events")
    plt.tight_layout()
    plt.show()

    # Select PH slice: 30 000 ± 1 000
    ch = uncertainties.ufloat(30_000, 1_000)
    slice_df = df.loc[
        (df.PH_1 > ch.nominal_value - ch.s) &
        (df.PH_1 < ch.nominal_value + ch.s)
    ]

    plt.figure()
    plt.hist(slice_df.ZC_1, bins=100, range=(0.09, 0.29))
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title(f"ZC at PH = {ch.nominal_value:.0f} ± {ch.s:.0f}")
    plt.tight_layout()
    plt.savefig("zc_slice.png")
    plt.show()

    hist = build_zc_histogram(slice_df.ZC_1)

    fit_gaussian_basis(slice_df, hist)
    fit_log_quadratic(slice_df, hist)
    fit_double_gaussian(slice_df, hist)


if __name__ == "__main__":
    main()
