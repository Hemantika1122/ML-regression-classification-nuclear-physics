#!/usr/bin/env python3
"""
Side-by-side comparison of classifier accuracy on the AmBe MC dataset.

Trains KNN (k=1), a Decision Tree, and a least-squares exponential boundary,
loads a pre-trained AutoSklearn model and a Neural Network regressor from
pickles, evaluates accuracy and F1 score for each, and prints a summary table.
"""

import pickle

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
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import DecisionBoundaryDisplay
from tqdm import tqdm
import torch
import uproot
import uncertainties


# ---------------------------------------------------------------------------
# Data loading and train/test split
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
decimal_places = 5


# ---------------------------------------------------------------------------
# Initialise results table
# ---------------------------------------------------------------------------

scores = pandas.DataFrame(
    columns=["MethodObject", "Accuracy", "F1"],
    index=[
        "KNeighborsClassifier",
        "DecisionTreeClassifier",
        "AutoSklearnClassifier",
        "LeastSquareScipy",
        "NeuralNetworkRegression",
    ],
)


# ---------------------------------------------------------------------------
# K-Nearest Neighbours (k=1)
# ---------------------------------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, Y_train)

scores.loc["KNeighborsClassifier", "MethodObject"] = knn
scores.loc["KNeighborsClassifier", "Accuracy"] = (
    round(knn.score(X_test, Y_test), decimal_places) * 100
)


# ---------------------------------------------------------------------------
# Decision Tree (best hyperparameters from grid search)
# ---------------------------------------------------------------------------

dtc = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=11,
    min_samples_leaf=21,
    min_samples_split=2,
)
dtc.fit(X_train, Y_train)

scores.loc["DecisionTreeClassifier", "MethodObject"] = dtc
scores.loc["DecisionTreeClassifier", "Accuracy"] = (
    round(dtc.score(X_test, Y_test), decimal_places) * 100
)


# ---------------------------------------------------------------------------
# AutoSklearn (pre-trained, loaded from pickle)
# ---------------------------------------------------------------------------

with open("../Data/AutoSklearnClassifier.pickle", "rb") as f:
    aml = pickle.load(f)

scores.loc["AutoSklearnClassifier", "MethodObject"] = aml
scores.loc["AutoSklearnClassifier", "Accuracy"] = (
    round(aml.score(X_test, Y_test), decimal_places) * 100
)


# ---------------------------------------------------------------------------
# Least-squares exponential boundary
# ---------------------------------------------------------------------------

lsq = lambda x: 1.58069274e-01 + 1.58133724e-01 * numpy.exp(-7.20809020e-05 * x)
MC["Prediction_lsq"] = numpy.where(MC.PSP > lsq(MC.Luminosity), 1, 0)

scores.loc["LeastSquareScipy", "MethodObject"] = lsq
scores.loc["LeastSquareScipy", "Accuracy"] = (
    round(accuracy_score(MC.Particle, MC.Prediction_lsq), decimal_places) * 100
)


# ---------------------------------------------------------------------------
# Neural network regressor (pre-trained, loaded from pickle)
# ---------------------------------------------------------------------------

with open("../Data/NeuralNetworkRegression.pickle", "rb") as f:
    nnr = pickle.load(f)

scores.loc["NeuralNetworkRegression", "MethodObject"] = nnr
Y_pred_nnr = nnr.predict(X_test)
scores.loc["NeuralNetworkRegression", "Accuracy"] = (
    round(accuracy_score(Y_pred_nnr, Y_test), decimal_places) * 100
)


# ---------------------------------------------------------------------------
# F1 scores — predictions on the full MC dataset
# ---------------------------------------------------------------------------

MC["Prediction_knn"] = knn.predict(MC[["Luminosity", "PSP"]])
MC["Prediction_dtc"] = dtc.predict(MC[["Luminosity", "PSP"]])
MC["Prediction_aml"] = aml.predict(MC[["Luminosity", "PSP"]])
MC["Prediction_nnr"] = nnr.predict(MC[["Luminosity", "PSP"]])

scores.loc["KNeighborsClassifier", "F1"] = f1_score(MC.Particle, MC.Prediction_knn)
scores.loc["DecisionTreeClassifier", "F1"] = f1_score(MC.Particle, MC.Prediction_dtc)
scores.loc["AutoSklearnClassifier", "F1"] = f1_score(MC.Particle, MC.Prediction_aml)
scores.loc["LeastSquareScipy", "F1"] = f1_score(MC.Particle, MC.Prediction_lsq)
scores.loc["NeuralNetworkRegression", "F1"] = f1_score(MC.Particle, MC.Prediction_nnr)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

pandas.set_option("display.max_colwidth", None)
scores.drop(index=["NeuralNetworkRegression"], inplace=True)
print(scores.sort_values(by=["Accuracy"], ascending=False))
