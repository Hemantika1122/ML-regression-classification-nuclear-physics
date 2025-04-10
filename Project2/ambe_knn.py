#!/usr/bin/env python3
"""
AmBe source neutron/gamma discrimination using K-Nearest Neighbours.

Scans odd-numbered k values from 1 to 101 on MC simulation data, records
test-set accuracy for each, and produces a scatter plot of score vs. k.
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import DecisionBoundaryDisplay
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

X_train, X_test, Y_train, Y_test = train_test_split(
    MC[["Luminosity", "PSP"]],
    MC.Particle,
    random_state=2,
    test_size=0.1,
    train_size=0.3,
)


# ---------------------------------------------------------------------------
# k scan
# ---------------------------------------------------------------------------

score = pandas.DataFrame(index=range(1, 102, 5), columns=["Score"])

for k in tqdm(score.index):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, Y_train)
    score.loc[score.index == k, "Score"] = knn.score(X_test, Y_test) * 100


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

plt.scatter(score.index, score.Score)
plt.xlabel("Neighbours")
plt.ylabel("Score (%)")
plt.show()

print(score)
