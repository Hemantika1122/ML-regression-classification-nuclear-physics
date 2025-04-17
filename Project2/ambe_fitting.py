#!/usr/bin/env python3
"""
PSP distribution fitting and Keras neural network regression on AmBe CSV data.

Reads NFS_AmBe.csv, applies quality cuts, fits a double-Gaussian model to
the PSP distribution at a fixed luminosity slice using least squares, then
trains a small Keras network to regress on the Gaussian design matrix.
The cumulative gain curve and area ratio are reported.
"""

import numpy
import pandas
import matplotlib.pyplot as plt
import sklearn.linear_model as skl
import tensorflow as tf
import numpy as np
import pandas as pd
import scikitplot as skplt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, auc
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from scipy.optimize import leastsq, fmin, fminbound
import uncertainties


# ---------------------------------------------------------------------------
# Data loading and quality cuts
# ---------------------------------------------------------------------------

AmBe_1_df = pd.read_csv(
    "NFS_AmBe.csv", sep=";", usecols=["Entry", "PH1", "ZC1", "PH2", "ZC2"]
)

AmBe_1_df = AmBe_1_df[
    (AmBe_1_df.PH1 >= 5000)
    & (AmBe_1_df.PH1 <= 75000)
    & (AmBe_1_df.ZC1 <= 1)
    & (AmBe_1_df.ZC1 >= 0)
]

plt.hist2d(
    AmBe_1_df.PH1, AmBe_1_df.ZC1,
    range=[[5000, 75000], [0, 1]], bins=[1000, 1000],
)
plt.xlabel("Luminosity [channel]")
plt.ylabel("Pulse Shape Parameter")
plt.savefig("hist1.png")

plt.hist(AmBe_1_df.ZC1, bins=1000)
plt.xlabel("Pulse Shape Parameter")
plt.ylabel("Counts")
plt.show()


# ---------------------------------------------------------------------------
# Slice at a fixed luminosity and fit a double Gaussian
# ---------------------------------------------------------------------------

ch = uncertainties.ufloat(30000, 1000)
proj = AmBe_1_df[
    (AmBe_1_df.PH1 > ch.nominal_value - ch.s)
    & (AmBe_1_df.PH1 < ch.nominal_value + ch.s)
]

plt.hist(proj.ZC1, bins=100, range=[0.09, 0.29])
plt.xlabel("Pulse Shape Parameter")
plt.ylabel("Counts")
plt.savefig("p1.png")

bins = pandas.DataFrame(numpy.histogram(proj.ZC1, bins=100, range=[0.09, 0.29])).T
bins.rename({0: "counts", 1: "edges"}, axis="columns", inplace=True)
bins["PSP"] = bins.edges + (bins.edges[1] - bins.edges[0]) / 2
bins.drop(bins.tail(1).index, inplace=True)
bins.drop("edges", axis=1, inplace=True)

# Build a Gaussian design matrix using the empirical peak positions
gaus = lambda x, mean, stdev: numpy.exp(-((x - mean) ** 2) / (2 * stdev ** 2))

X = pandas.DataFrame(index=bins.index, columns=["a1", "a2"])

X.a1[(bins.PSP >= 0.1) & (bins.PSP <= 0.17)] = gaus(
    bins.PSP[(bins.PSP >= 0.1) & (bins.PSP <= 0.17)],
    proj.ZC1[(proj.ZC1 >= 0.1) & (proj.ZC1 <= 0.17)].mean(),
    proj.ZC1[(proj.ZC1 >= 0.1) & (proj.ZC1 <= 0.17)].std(),
)
X.a2[(bins.PSP >= 0.19) & (bins.PSP <= 0.27)] = gaus(
    bins.PSP[(bins.PSP >= 0.19) & (bins.PSP <= 0.27)],
    proj.ZC1[(proj.ZC1 >= 0.19) & (proj.ZC1 <= 0.27)].mean(),
    proj.ZC1[(proj.ZC1 >= 0.19) & (proj.ZC1 <= 0.27)].std(),
)
X.fillna(0, inplace=True)

clf = skl.LinearRegression().fit(X, bins.counts)
fity = clf.predict(X)

plt.plot(bins.PSP, fity)
plt.hist(proj.ZC1, bins=100, range=[0.09, 0.29])
plt.xlabel("Pulse Shape Parameter")
plt.ylabel("Counts")
plt.savefig("p20.png")
print("OLS coefficients:", clf.coef_, "intercept:", clf.intercept_)

# Least-squares double Gaussian fit
fitfunc = lambda p, x: (
    p[0]
    + p[1] * numpy.exp(-0.5 * ((x - p[2]) / p[3]) ** 2)
    + p[4] * numpy.exp(-0.5 * ((x - p[5]) / p[6]) ** 2)
)
errfunc = lambda p, x, y: y - fitfunc(p, x)

init = [0.0, 400.0, 0.13, 0.01, 500.0, 0.23, 0.01]
out = leastsq(errfunc, init, args=(bins.PSP, bins.counts))
c = out[0]
print("Fit parameters:", c)

plt.plot(bins.PSP, fitfunc(c, bins.PSP))
plt.hist(proj.ZC1, bins=100, range=[0.09, 0.29])
plt.xlabel("Pulse Shape Parameter")
plt.ylabel("Counts")
plt.savefig("p4.png")


# ---------------------------------------------------------------------------
# Keras neural network on the Gaussian design matrix
# ---------------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(X, bins.counts, test_size=0.4)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = tf.keras.Sequential(
    [
        tf.keras.layers.Dense(40, activation="sigmoid", input_dim=X.shape[1]),
        tf.keras.layers.Dense(20, activation="sigmoid"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
)
model.compile(loss="binary_crossentropy", optimizer="adam")
print(model.summary())

model.fit(X_train, y_train, epochs=10, batch_size=31)
probas = model.predict(X_test)
y_pred = np.c_[1 - probas, probas]


# ---------------------------------------------------------------------------
# Cumulative gain chart and area ratio
# ---------------------------------------------------------------------------

skplt.metrics.plot_cumulative_gain(y_test, y_pred)
defaults = int(sum(y_test))
total = len(y_test)

x = np.linspace(0, 1, total)
y1 = np.linspace(0, 1, defaults)
y2 = np.ones(total - defaults)
best = np.concatenate([y1, y2])
plt.plot(x, best)
plt.show()

score = y_pred[:, 1]
pos = pd.get_dummies(y_test).to_numpy()[:, 1]
npos = np.sum(pos)
index = np.argsort(score)[::-1]
gain = np.cumsum(pos[index]) / npos
n = y_test.shape[0]
abscissa = np.arange(1, n + 1) / n

area_model = metrics.auc(abscissa, gain) - metrics.auc(abscissa, abscissa)
area_best = metrics.auc(abscissa, best) - metrics.auc(abscissa, abscissa)
print(f"Area ratio: {area_model / area_best:.4f}")
