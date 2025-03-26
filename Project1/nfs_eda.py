"""
Neutron Filter Spectrometer (NFS) — exploratory data analysis.

Loads 4-D nuclear detector data (PH, ZC, TOF, IDET) from a ROOT file,
applies quality cuts, and produces a series of 2-D PH vs ZC scatter-density
plots for different time-of-flight (TOF) windows to explore the particle
populations present in the data.
"""

import matplotlib.pyplot as plt
import uncertainties
import uproot


def load_and_filter(root_path: str) -> "pd.DataFrame":
    """
    Open the ROOT file and return a quality-cut DataFrame.

    Quality cuts applied:
        5 000 ≤ PH ≤ 80 000
        0 ≤ ZC ≤ 1
        IDET == 2
        0 ≤ TOF ≤ 5 000

    Parameters
    ----------
    root_path : str
        Path to the ``.root`` file (tree key ``"mini"``).

    Returns
    -------
    pd.DataFrame with columns PH, ZC, TOF, IDET.
    """
    with uproot.open(f"{root_path}:mini") as tree:
        df = tree.arrays(["PH", "ZC", "TOF", "IDET"], library="pd")

    mask = (
        (df.PH >= 5_000) & (df.PH <= 80_000) &
        (df.ZC >= 0) & (df.ZC <= 1) &
        (df.IDET == 2) &
        (df.TOF >= 0) & (df.TOF <= 5_000)
    )
    filtered = df.loc[mask].copy()
    print(f"Events after cuts: {len(filtered):,} / {len(df):,}")
    return filtered


def plot_ph_vs_zc(df, title: str, tof_min: float = None, tof_max: float = None) -> None:
    """
    Draw a 2-D PH vs ZC histogram, optionally within a TOF window.

    Parameters
    ----------
    df : pd.DataFrame
    title : str
        Figure title.
    tof_min, tof_max : float, optional
        If provided, restrict to events inside this TOF range.
    """
    sel = df
    if tof_min is not None:
        sel = sel.loc[sel.TOF >= tof_min]
    if tof_max is not None:
        sel = sel.loc[sel.TOF <= tof_max]

    plt.figure()
    plt.hist2d(sel.PH, sel.ZC, range=[[5_000, 80_000], [0, 1]], bins=[200, 200])
    plt.xlabel("Pulse Height [channel]")
    plt.ylabel("Pulse Shape Parameter (ZC)")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def main() -> None:
    root_path = "../Data/run_0027_analyse.root"
    df = load_and_filter(root_path)

    print(df.describe(percentiles=[0.01, 0.5, 0.99]))

    # TOF spectrum
    df.TOF.hist(bins=2000, range=[1600, 3800])
    plt.xlabel("TOF [channel]")
    plt.ylabel("Counts")
    plt.title("Time-of-Flight spectrum")
    plt.tight_layout()
    plt.show()

    # ZC distribution (all events)
    plt.figure()
    plt.hist(df.ZC, bins=1000)
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title("ZC distribution — all events")
    plt.tight_layout()
    plt.show()

    # PH vs ZC for all events
    plot_ph_vs_zc(df, "PH vs ZC — all events")

    # PH vs ZC for late TOF (TOF ≥ 2150) — likely neutron-rich region
    plot_ph_vs_zc(df, "PH vs ZC — TOF ≥ 2150", tof_min=2150)

    # PH vs ZC for gamma flash window (1900 ≤ TOF ≤ 1950)
    plot_ph_vs_zc(df, "PH vs ZC — 1900 ≤ TOF ≤ 1950",
                  tof_min=1900, tof_max=1950)

    # PH vs ZC for neutron window (1950 ≤ TOF ≤ 2150)
    plot_ph_vs_zc(df, "PH vs ZC — 1950 ≤ TOF ≤ 2150",
                  tof_min=1950, tof_max=2150)

    # ZC histogram at PH ≈ 30 000 ± 1 000
    ch = uncertainties.ufloat(30_000, 1_000)
    zc_slice = df.loc[
        (df.PH > ch.nominal_value - ch.s) &
        (df.PH < ch.nominal_value + ch.s),
        "ZC",
    ]
    plt.figure()
    plt.hist(zc_slice, bins=1000)
    plt.xlabel("Pulse Shape Parameter (ZC)")
    plt.ylabel("Counts")
    plt.title(f"ZC at PH = {ch.nominal_value:.0f} ± {ch.s:.0f}")
    plt.tight_layout()
    plt.show()

    # Descriptive statistics for likely neutron candidates in the slice
    neutron_candidates = df.loc[
        (df.PH > ch.nominal_value - ch.s) &
        (df.ZC > 0.175),
        "ZC",
    ]
    print("\nNeutron-candidate ZC statistics:")
    print(neutron_candidates.describe())


if __name__ == "__main__":
    main()
