#!/usr/bin/env python3
"""
AmBe PSP boundary fitting and Keras regression on real NFS measurement data.

Reads MC_AmBe.df and NFS_AmBe.df, fits a double-Gaussian separation boundary
on each dataset, then trains a Keras linear-activation network to regress
the PSP boundary curve.  The main section trains a gradient-descent model on
the Gaussian design matrix and plots predictions vs. targets.
"""

import numpy
import pandas
import matplotlib.pyplot as plt
import sklearn.linear_model as skl
import tensorflow as tf
import numpy as np
import pandas as pd
import scikitplot as skplt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from scipy.optimize import leastsq, fmin, fminbound
import uncertainties


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

MC = pd.read_pickle("../Data/MC_AmBe.df")
NFS = pd.read_pickle("../Data/NFS_AmBe.df")


# ---------------------------------------------------------------------------
# Boundary fit on Monte Carlo data
# ---------------------------------------------------------------------------

def fit_min_mc(df, channel_list, uncertainty=1000):
    """Fit a double-Gaussian model per luminosity slice and return the minima.

    Parameters:
        df: DataFrame with columns ``Luminosity`` and ``PSP``.
        channel_list: Iterable of centre luminosity values for each slice.
        uncertainty: Half-width of each luminosity slice in channels.

    Returns:
        minima (DataFrame): Columns ``Luminosity``, ``PSP``, ``P1``, ``P2``.
    """
    minima = pandas.DataFrame(columns=["Luminosity", "PSP", "P1", "P2"])
    minima.Luminosity = channel_list

    for i in channel_list:
        ch = uncertainties.ufloat(i, uncertainty)
        proj = df[
            (df.Luminosity > ch.nominal_value - ch.s)
            & (df.Luminosity < ch.nominal_value + ch.s)
        ]

        bins = pandas.DataFrame(numpy.histogram(proj, bins=100, range=[0.09, 0.45])).T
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
        init = [0.0, 400.0, 0.13, 0.01, 600.0, 0.3, 0.12]

        out = leastsq(errfunc, init, args=(bins.PSP, bins.counts))
        c = out[0]

        fitfunc1 = lambda x: fitfunc(c, x)
        b = fminbound(fitfunc1, min(c[2], c[5]), max(c[2], c[5]), disp=False)

        minima.loc[minima.Luminosity == i, "PSP"] = b
        minima.loc[minima.Luminosity == i, "P1"] = c[2]
        minima.loc[minima.Luminosity == i, "P2"] = c[5]

    return minima


x = range(6000, 60000, 2500)
y = fit_min_mc(MC, x)

plt.hist2d(MC.Luminosity, MC.PSP, range=[[5000, 75000], [0, 1]], bins=[1000, 1000])
plt.scatter(y.Luminosity, y.PSP)
plt.xlabel("Luminosity [channel]")
plt.ylabel("Pulse Shape Parameter")
plt.show()


# ---------------------------------------------------------------------------
# Boundary fit on NFS (real) data
# ---------------------------------------------------------------------------

def fit_min_nfs(df, channel_list, uncertainty=1000):
    """Fit a double-Gaussian model per luminosity slice on NFS data.

    Parameters:
        df: DataFrame with columns ``PH_1`` and ``ZC_1``.
        channel_list: Iterable of centre luminosity values for each slice.
        uncertainty: Half-width of each luminosity slice in channels.

    Returns:
        minima (DataFrame): Columns ``PH_1``, ``ZC_1``, ``P1``, ``P2``.
    """
    minima = pandas.DataFrame(columns=["PH_1", "ZC_1", "P1", "P2"])
    minima.PH_1 = channel_list

    for i in channel_list:
        ch = uncertainties.ufloat(i, uncertainty)
        proj = df[
            (df.PH_1 > ch.nominal_value - ch.s)
            & (df.PH_1 < ch.nominal_value + ch.s)
        ]

        bins = pandas.DataFrame(numpy.histogram(proj, bins=100, range=[0.09, 0.45])).T
        bins.rename({0: "counts", 1: "edges"}, axis="columns", inplace=True)
        bins["ZC_1"] = bins.edges + (bins.edges[1] - bins.edges[0]) / 2
        bins.drop(bins.tail(1).index, inplace=True)
        bins.drop("edges", axis=1, inplace=True)

        fitfunc = lambda p, x: (
            p[0]
            + p[1] * numpy.exp(-0.5 * ((x - p[2]) / p[3]) ** 2)
            + p[4] * numpy.exp(-0.5 * ((x - p[5]) / p[6]) ** 2)
        )
        errfunc = lambda p, x, y: y - fitfunc(p, x)
        init = [0.0, 400.0, 0.13, 0.01, 600.0, 0.3, 0.12]

        out = leastsq(errfunc, init, args=(bins.ZC_1, bins.counts))
        c = out[0]

        fitfunc1 = lambda x: fitfunc(c, x)
        b = fminbound(fitfunc1, min(c[2], c[5]), max(c[2], c[5]), disp=False)

        minima.loc[minima.PH_1 == i, "ZC_1"] = b
        minima.loc[minima.PH_1 == i, "P1"] = c[2]
        minima.loc[minima.PH_1 == i, "P2"] = c[5]

    return minima


x_real = range(6000, 60000, 1000)
y_real = fit_min_nfs(NFS, x_real)

plt.hist2d(NFS.PH_1, NFS.ZC_1, range=[[5000, 75000], [0, 1]], bins=[1000, 1000])
plt.scatter(y_real.PH_1, y_real.ZC_1)
plt.xlabel("Luminosity [channel]")
plt.ylabel("Pulse Shape Parameter")
plt.show()

# Remove the last outlier point before fitting
y_real = y_real.drop([51])


# ---------------------------------------------------------------------------
# Polynomial regression on NFS boundary points
# ---------------------------------------------------------------------------

log = lambda x: numpy.log(x, where=(x != 0))

X1 = pandas.DataFrame(index=y_real.index, columns=["a1", "a2", "a3"])
X1.a1[y_real.index != 51] = 1
X1.a2[y_real.index != 51] = y_real.PH_1
X1.a3[y_real.index != 51] = y_real.PH_1 ** 2
X1.fillna(0, inplace=True)

clf1_OLS = skl.LinearRegression().fit(X1, y_real.ZC_1)
clf1_Rdg = skl.Ridge(alpha=1.0).fit(X1, y_real.ZC_1)
clf1_Las = skl.Lasso(alpha=1.0).fit(X1, y_real.ZC_1)
fity_real1_OLS = clf1_OLS.predict(X1)

X2 = pandas.DataFrame(index=y_real.index, columns=["a1", "a2", "a3", "a4"])
X2.a1[y_real.index != 51] = 1
X2.a2[y_real.index != 51] = y_real.PH_1
X2.a3[y_real.index != 51] = y_real.PH_1 ** 2
X2.a4[y_real.index != 51] = y_real.PH_1 ** 3
X2.fillna(0, inplace=True)

clf2_OLS = skl.LinearRegression().fit(X2, y_real.ZC_1)
fity_real2_OLS = clf2_OLS.predict(X2)

plt.hist2d(NFS.PH_1, NFS.ZC_1, range=[[5000, 75000], [0, 0.6]], bins=[1000, 1000])
plt.scatter(y_real.PH_1, y_real.ZC_1)
plt.plot(y_real.PH_1, fity_real1_OLS, color="r", label="OLS degree 2")
plt.plot(y_real.PH_1, fity_real2_OLS, color="y", label="OLS degree 3")
plt.ylabel("Pulse Shape Parameter")
plt.xlabel("Luminosity [channel]")
plt.legend()
plt.savefig("h1.png")

# Exponential fit
fit1 = lambda p, x: p[0] + p[1] * numpy.exp(p[2] * x)
errfunc = lambda p, x, y_r: y_r - fit1(p, x)
init = [0.16, 0.1, -1 / 20000]
out = leastsq(errfunc, init, args=(y_real.PH_1, y_real.ZC_1))
c = out[0]
print("Exponential fit parameters:", c)

plt.hist2d(NFS.PH_1, NFS.ZC_1, range=[[5000, 75000], [0, 0.6]], bins=[1000, 1000])
plt.scatter(y_real.PH_1, y_real.ZC_1)
plt.plot(y_real.PH_1, fit1(c, y_real.PH_1), color="r")
plt.ylabel("Pulse Shape Parameter")
plt.xlabel("Luminosity [channel]")
plt.savefig("hist5.png")

# Apply boundary to NFS data
NFS_n = NFS[NFS.ZC_1 > fit1(c, NFS.PH_1)]
plt.hist2d(
    NFS_n.PH_1, NFS_n.ZC_1, range=[[5000, 75000], [0, 0.6]], bins=[1000, 1000]
)
plt.scatter(y_real.PH_1, y_real.ZC_1)
plt.plot(y_real.PH_1, fit1(c, y_real.PH_1), color="r")
plt.ylabel("Pulse Shape Parameter")
plt.xlabel("Luminosity [channel]")
plt.savefig("hist6.png")


# ---------------------------------------------------------------------------
# Keras neural network regression on the boundary design matrix
# ---------------------------------------------------------------------------

X3 = pandas.DataFrame(index=y_real.index, columns=["a1", "a2", "ZC_1"])
X3.a1[y_real.index != 51] = 1
X3.a2[y_real.index != 51] = y_real.PH_1
X3.ZC_1[y_real.index != 51] = y_real.ZC_1[y_real.index != 51]
X3.fillna(0, inplace=True)

X_train, X_test, Y_train, Y_test = train_test_split(X3, y_real.ZC_1, random_state=2)

sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc = sc.transform(X_test)

X_train_ = np.asarray(X_train_sc).astype("float32")
Y_train_ = np.asarray(Y_train).astype("float32")
X_test_ = np.asarray(X_test_sc).astype("float32")

model = tf.keras.Sequential(
    [
        tf.keras.layers.Dense(40, activation="linear", input_dim=X1.shape[1]),
        tf.keras.layers.Dense(20, activation="linear"),
        tf.keras.layers.Dense(1, activation="linear"),
    ]
)
custom_optimizer = tf.keras.optimizers.SGD(learning_rate=0.02)
model.compile(optimizer=custom_optimizer, loss="mean_squared_error")
model.fit(X_train_, Y_train_, epochs=100, verbose=1)

print("Layer 0 weights:", model.layers[0].get_weights()[0])
print("Layer 0 biases: ", model.layers[0].get_weights()[1])

rmse = mean_squared_error(Y_train_, Y_train_.round(1), squared=False)
print(f"Training RMSE: {rmse:.4f}")

plt.scatter(
    np.squeeze(model.predict_on_batch(X_train_)),
    np.squeeze(Y_train_),
    c="#88c999",
)
plt.xlabel("Predicted PSP boundary")
plt.ylabel("True PSP boundary")
plt.show()
