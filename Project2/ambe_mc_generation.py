#!/usr/bin/env python3
"""
Monte Carlo generation of an AmBe-like neutron/gamma dataset.

Reads a ROOT file containing raw AmBe measurements (PH_1, ZC_1), fits
double-Gaussian PSP distributions per luminosity slice, extracts energy-
dependent mean, standard deviation, and event-rate parameters, then samples
a synthetic dataset (MC_AmBe.df) that reproduces the measured distributions.

Output:
    ../Data/MC_AmBe.df  — MC-generated particle dataset (pandas pickle)
    ../Data/NFS_AmBe.df — Renamed/filtered NFS measurement dataset (pandas pickle)
"""

import numpy
import pandas
import matplotlib
import matplotlib.pyplot as plt
import sklearn.linear_model as skl
import scipy
from scipy.optimize import leastsq
from scipy.signal import find_peaks
from scipy.special import erfc
from tqdm import tqdm
import torch
import uproot
import uncertainties


# ---------------------------------------------------------------------------
# Load raw ROOT data
# ---------------------------------------------------------------------------

AmBe_1_file = uproot.open("../Data/2022-08-31_18h53_AmBe_analyse.root:reduit;1")
AmBe_1_file.show()

AmBe_1_df = AmBe_1_file.arrays(["PH_1", "ZC_1"], library="pd")

# Apply quality cuts: restrict to the physical luminosity and PSP range
AmBe_1_df = AmBe_1_df[
    (AmBe_1_df.PH_1 >= 5000)
    & (AmBe_1_df.PH_1 <= 75000)
    & (AmBe_1_df.ZC_1 <= 1)
    & (AmBe_1_df.ZC_1 >= 0)
]

plt.hist2d(
    AmBe_1_df.PH_1, AmBe_1_df.ZC_1,
    range=[[5000, 75000], [0, 1]], bins=[1000, 1000],
)
plt.xlabel("Luminosity [channel]")
plt.ylabel("Pulse Shape Parameter")
plt.show()


# ---------------------------------------------------------------------------
# Double-Gaussian fit per luminosity slice
# ---------------------------------------------------------------------------

un = 1000
channel_list = range(6000, 66000, un * 2)

gaus_fit = pandas.DataFrame(
    columns=[
        "Luminosity", "mean_1", "stdev_1", "amp_1", "area_1",
        "mean_2", "stdev_2", "amp_2", "area_2",
    ]
)
gaus_fit.Luminosity = channel_list

for i in tqdm(channel_list):
    ch = uncertainties.ufloat(i, un)

    proj = AmBe_1_df[
        (AmBe_1_df.PH_1 > ch.nominal_value - ch.s)
        & (AmBe_1_df.PH_1 < ch.nominal_value + ch.s)
    ]

    histogram = numpy.histogram(proj, bins=100, range=[0.09, 0.45])
    hist, bin_edges = histogram
    bins = pandas.DataFrame(histogram).T
    bins.rename({0: "counts", 1: "edges"}, axis="columns", inplace=True)
    bins["PSP"] = bins.edges + (bins.edges[1] - bins.edges[0]) / 2
    bins.drop(bins.tail(1).index, inplace=True)
    bins.drop("edges", axis=1, inplace=True)

    fitfunc = lambda p, x: (
        p[0]
        + p[1] * numpy.exp(-0.5 * ((x - p[2]) / p[3]) ** 2)
        + p[4] * numpy.exp(-0.5 * ((x - p[5]) / p[6]) ** 2)
    )
    errfunc = lambda p, x, y: y - fitfunc(p, x)

    peaks, _ = find_peaks(bins.counts, height=50, prominence=100, distance=10)

    if len(peaks) == 2:
        init = [
            0.0,
            bins.loc[bins.index == peaks[0], "counts"].values[0],
            bins.loc[bins.index == peaks[0], "PSP"].values[0],
            0.02,
            bins.loc[bins.index == peaks[1], "counts"].values[0],
            bins.loc[bins.index == peaks[1], "PSP"].values[0],
            0.02,
        ]
    else:
        init = [0.0, 400.0, 0.13, 0.02, 600.0, 0.3, 0.2]

    params, _ = leastsq(errfunc, init, args=(bins.PSP, bins.counts))

    # Ensure peak 1 (neutron) has higher PSP than peak 2 (gamma)
    if params[2] < params[5]:
        params[1], params[4] = params[4], params[1]
        params[2], params[5] = params[5], params[2]
        params[3], params[6] = params[6], params[3]

    if params[2] > params[5]:
        gaus_fit.loc[gaus_fit.Luminosity == i, "mean_1"] = params[2]
        gaus_fit.loc[gaus_fit.Luminosity == i, "stdev_1"] = params[3]
        gaus_fit.loc[gaus_fit.Luminosity == i, "amp_1"] = params[1]
        gaus_fit.loc[gaus_fit.Luminosity == i, "mean_2"] = params[5]
        gaus_fit.loc[gaus_fit.Luminosity == i, "stdev_2"] = params[6]
        gaus_fit.loc[gaus_fit.Luminosity == i, "amp_2"] = params[4]

gaus_fit.area_1 = gaus_fit.amp_1 * (numpy.pi * gaus_fit.stdev_1) ** 0.5
gaus_fit.area_2 = gaus_fit.amp_2 * (numpy.pi * gaus_fit.stdev_2) ** 0.5

# Overlay fitted peak positions on the 2-D histogram
plt.hist2d(
    AmBe_1_df.PH_1, AmBe_1_df.ZC_1,
    range=[[5000, 75000], [0, 0.6]], bins=[1000, 1000],
)
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_1, color="r", label="Neutron")
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_1 - gaus_fit.stdev_1, color="r", linestyle="dashed")
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_1 + gaus_fit.stdev_1, color="r", linestyle="dashed")
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_2, color="k", label="Gamma")
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_2 - gaus_fit.stdev_2, color="k", linestyle="dashed")
plt.plot(gaus_fit.Luminosity, gaus_fit.mean_2 + gaus_fit.stdev_2, color="k", linestyle="dashed")
plt.xlabel("Luminosity [channel]")
plt.ylabel("Pulse Shape Parameter")
plt.legend()
plt.savefig("hist3.png")


# ---------------------------------------------------------------------------
# Fit energy-dependent area, mean, and standard deviation
# ---------------------------------------------------------------------------

# Neutron area: simple exponential decay
exp_func_area_1 = lambda p, x: p[0] + p[1] * numpy.exp(-p[2] * x)
err_func_area_1 = lambda p, x, y: y - exp_func_area_1(p, x)
params_1, _ = leastsq(err_func_area_1, [0, 0, 0], args=(gaus_fit.Luminosity, gaus_fit.area_1))

# Gamma area: erfc + multi-Gaussian model
exp_func_area_2 = (
    lambda p, x:
    p[0] / 2 * erfc((x - p[1]) / (p[2] * 2 ** 0.5))
    + p[3] * numpy.exp(-p[4] * x)
    + p[5] * numpy.exp(-0.5 * ((x - p[6]) / p[7]) ** 2)
    + p[8] * numpy.exp(-0.5 * ((x - p[9]) / p[10]) ** 2)
    + p[11] * numpy.exp(-0.5 * ((x - p[12]) / p[13]) ** 2)
)
err_func_area_2 = lambda p, x, y: y - exp_func_area_2(p, x)
in_ = [120, 62000, 2500, 900, 1 / 5000, 75, 58000, 2000, 30, 50000, 2000, 15, 33000, 4000]
params_2, _ = leastsq(err_func_area_2, in_, args=(gaus_fit.Luminosity, gaus_fit.area_2))

plt.scatter(gaus_fit.Luminosity, gaus_fit.area_1 + gaus_fit.area_2, color="b", label="Total")
plt.scatter(gaus_fit.Luminosity, gaus_fit.area_1, color="r", label="Neutron")
plt.plot(gaus_fit.Luminosity, exp_func_area_1(params_1, gaus_fit.Luminosity), color="r")
plt.scatter(gaus_fit.Luminosity, gaus_fit.area_2, color="k", label="Gamma")
plt.plot(gaus_fit.Luminosity, exp_func_area_2(params_2, gaus_fit.Luminosity), color="k")
plt.xlabel("Luminosity [channel]")
plt.ylabel("Events")
plt.legend()
plt.savefig("hist3_area.png")

# Mean PSP fits
exp_func_mean_1 = lambda p, x: p[0] + p[1] * numpy.exp(-p[2] * x)
err_func_mean_1 = lambda p, x, y: y - exp_func_mean_1(p, x)
params_mean_1, _ = leastsq(
    err_func_mean_1, [0.25, 0.055, 1 / 20000], args=(gaus_fit.Luminosity, gaus_fit.mean_1)
)

exp_func_mean_2 = lambda p, x: p[0] + p[1] * numpy.exp(-p[2] * x)
err_func_mean_2 = lambda p, x, y: y - exp_func_mean_2(p, x)
params_mean_2, _ = leastsq(
    err_func_mean_2, [0.15, 0.055, 1 / 20000], args=(gaus_fit.Luminosity, gaus_fit.mean_2)
)

plt.scatter(gaus_fit.Luminosity, gaus_fit.mean_1, color="r", label="Neutron")
plt.plot(gaus_fit.Luminosity, exp_func_mean_1(params_mean_1, gaus_fit.Luminosity), color="r")
plt.scatter(gaus_fit.Luminosity, gaus_fit.mean_2, color="k", label="Gamma")
plt.plot(gaus_fit.Luminosity, exp_func_mean_2(params_mean_2, gaus_fit.Luminosity), color="k")
plt.xlabel("Luminosity [channel]")
plt.ylabel("Mean PSP")
plt.legend()
plt.savefig("hist3_mean.png")

# Standard deviation fits
exp_func_stdev_1 = lambda p, x: p[0] + p[1] * numpy.exp(-p[2] * x)
err_func_stdev_1 = lambda p, x, y: y - exp_func_stdev_1(p, x)
params_stdev_1, _ = leastsq(
    err_func_stdev_1, [0.1, 0.055, 1 / 20000], args=(gaus_fit.Luminosity, gaus_fit.stdev_1)
)

exp_func_stdev_2 = lambda p, x: p[0] + p[1] * numpy.exp(-p[2] * x)
err_func_stdev_2 = lambda p, x, y: y - exp_func_stdev_2(p, x)
params_stdev_2, _ = leastsq(
    err_func_stdev_2, [0.1, 0.07, 1 / 20000], args=(gaus_fit.Luminosity, gaus_fit.stdev_2)
)

plt.scatter(gaus_fit.Luminosity, gaus_fit.stdev_1, color="r", label="Neutron")
plt.plot(gaus_fit.Luminosity, exp_func_stdev_1(params_stdev_1, gaus_fit.Luminosity), color="r")
plt.scatter(gaus_fit.Luminosity, gaus_fit.stdev_2, color="k", label="Gamma")
plt.plot(gaus_fit.Luminosity, exp_func_stdev_2(params_stdev_2, gaus_fit.Luminosity), color="k")
plt.xlabel("Luminosity [channel]")
plt.ylabel("Standard deviation")
plt.legend()
plt.savefig("hist3_stdev.png")


# ---------------------------------------------------------------------------
# Monte Carlo generation
# ---------------------------------------------------------------------------

MC = pandas.DataFrame(
    columns=["Particle", "Luminosity", "PSP", "rand_y", "rand_p", "rand_g"]
)
N = 150_000_000

MC.Luminosity = numpy.random.uniform(low=5000, high=67000, size=N)
MC.rand_y = numpy.random.uniform(low=0, high=1500, size=N)
MC.rand_p = numpy.random.uniform(low=0, high=1, size=N)
MC.rand_g = numpy.random.standard_normal(size=N)

# Rejection sampling: keep events proportional to total rate
total_rate = exp_func_area_1(params_1, MC.Luminosity) + exp_func_area_2(params_2, MC.Luminosity)
MC = MC[MC.rand_y <= total_rate].reset_index(drop=True)
MC.drop(columns=["rand_y"], inplace=True)

# Assign particle type with probability proportional to neutron fraction
neutron_fraction = (
    exp_func_area_1(params_1, MC.Luminosity) / total_rate[MC.index]
)
MC.loc[MC.rand_p <= neutron_fraction, "Particle"] = 1
MC.Particle.fillna(0, inplace=True)
MC.drop(columns=["rand_p"], inplace=True)

# Sample PSP from the appropriate Gaussian for each particle type
MC.loc[MC.Particle == 1, "PSP"] = (
    exp_func_mean_1(params_mean_1, MC.Luminosity)
    + exp_func_stdev_1(params_stdev_1, MC.Luminosity) * MC.rand_g
)
MC.PSP.fillna(
    exp_func_mean_2(params_mean_2, MC.Luminosity)
    + exp_func_stdev_2(params_stdev_2, MC.Luminosity) * MC.rand_g,
    inplace=True,
)
MC.drop(columns=["rand_g"], inplace=True)

# Visual comparison between MC and measured data
fig, axs = plt.subplots(1, 2, figsize=(15, 5))
fig.suptitle("Comparison between MC simulation and real data")
axs[0].hist2d(MC.Luminosity, MC.PSP, range=[[5000, 67000], [0, 1]], bins=[1000, 1000])
axs[1].hist2d(
    AmBe_1_df.PH_1, AmBe_1_df.ZC_1, range=[[5000, 67000], [0, 1]], bins=[1000, 1000]
)
for ax in axs.flat:
    ax.set(xlabel="Luminosity [channel]", ylabel="Pulse Shape Parameter")
    ax.label_outer()
plt.show()


# ---------------------------------------------------------------------------
# Persist datasets
# ---------------------------------------------------------------------------

MC.to_pickle("../Data/MC_AmBe.df")
AmBe_1_df.rename(columns={"PH_1": "Luminosity", "ZC_1": "PSP"}, inplace=True)
AmBe_1_df.to_pickle("../Data/NFS_AmBe.df")
