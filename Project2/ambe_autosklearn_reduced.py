#!/usr/bin/env python3
"""
AmBe neutron/gamma classification using AutoSklearn with a reduced dataset.

Trains AutoSklearnClassifier on a smaller subset of the MC data
(train_size=0.3, test_size=0.1) with an extended 8-hour time budget.
Serialises the fitted model separately from the full-data run.
"""

import pickle

import numpy
import pandas
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import sklearn.linear_model as skl
import sklearn.metrics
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
import autosklearn.classification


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
# AutoSklearn classifier (extended budget, reduced dataset)
# ---------------------------------------------------------------------------

automl = autosklearn.classification.AutoSklearnClassifier(
    time_left_for_this_task=30000,   # ~8-hour total budget
    memory_limit=18432,
    per_run_time_limit=1800,
    tmp_folder="./autosklearn_classification_tmp_2",
)
automl.fit(X_train, Y_train)

print(automl.leaderboard())
print("Accuracy score:", sklearn.metrics.accuracy_score(Y_test, automl.predict(X_test)))


# ---------------------------------------------------------------------------
# Serialise model
# ---------------------------------------------------------------------------

with open("../Data/AutoSklearnClassifier-less-data.pickle", "wb") as f:
    pickle.dump(automl, f)
