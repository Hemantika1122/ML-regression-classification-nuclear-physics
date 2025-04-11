#!/usr/bin/env python3
"""
AmBe source neutron/gamma discrimination using Radius Neighbours Classifier.

Normalises MC simulation data with MinMaxScaler, then scans radius values
from 0.1 to 0.95 (step 0.05) with distance-weighted voting and records
test-set accuracy for each radius.
"""

import numpy
import pandas
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import sklearn.linear_model as skl
import scipy
from scipy.optimize import leastsq
from scipy.signal import find_peaks
from scipy.special import erfc
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm
import torch
import uproot
import uncertainties


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

MC = pandas.read_pickle("../Data/MC_AmBe.df")
NFS = pandas.read_pickle("../Data/NFS_AmBe.df")

feature_1, feature_2 = numpy.meshgrid(
    numpy.linspace(MC.Luminosity.min(), MC.Luminosity.max()),
    numpy.linspace(MC.PSP.min(), MC.PSP.max()),
)
grid = numpy.vstack([feature_1.ravel(), feature_2.ravel()]).T

# Normalise features to [0, 1] so that the radius parameter is meaningful
scaler = MinMaxScaler()
MC_norm = pandas.DataFrame(scaler.fit_transform(MC), columns=MC.columns)

X_train, X_test, Y_train, Y_test = train_test_split(
    MC_norm[["Luminosity", "PSP"]],
    MC_norm.Particle,
    random_state=2,
    test_size=0.02,
    train_size=0.08,
)


# ---------------------------------------------------------------------------
# Radius scan
# ---------------------------------------------------------------------------

score = pandas.DataFrame(index=numpy.arange(0.1, 1, 0.05), columns=["Score"])

for r in tqdm(score.index):
    knn = RadiusNeighborsClassifier(radius=r, weights="distance")
    knn.fit(X_train, Y_train)
    score.loc[score.index == r, "Score"] = knn.score(X_test, Y_test) * 100


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

plt.scatter(score.index, score.Score)
plt.xlabel("Radius")
plt.ylabel("Score (%)")
plt.show()

print(score)
