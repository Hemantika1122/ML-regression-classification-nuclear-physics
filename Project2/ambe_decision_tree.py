#!/usr/bin/env python3
"""
AmBe source neutron/gamma discrimination using decision tree classifiers.

Loads MC_AmBe.df and NFS_AmBe.df, then performs a grid search over
DecisionTreeClassifier hyperparameters (max_depth, min_samples_split,
min_samples_leaf) to find the best-performing configuration. Results are
visualised with 3-D and 2-D scatter plots of accuracy over the parameter grid.
"""

import itertools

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
    MC[["Luminosity", "PSP"]], MC.Particle, random_state=2
)


# ---------------------------------------------------------------------------
# Hyperparameter grid search
# ---------------------------------------------------------------------------

def compare_accuracy(X_train, Y_train, **kwargs):
    """Grid-search DecisionTreeClassifier hyperparameters and plot accuracy.

    Trains a decision tree for every combination of the provided keyword
    arguments and produces a 4-panel scatter figure with accuracy encoded
    as colour.  Prints the best-found configuration.

    Parameters:
        X_train: Feature matrix used for fitting and internal validation.
        Y_train: Target labels corresponding to X_train.
        **kwargs: Hyperparameter names mapped to lists of values to try.
            Supported keys: ``max_depth``, ``min_samples_split``,
            ``min_samples_leaf``.
    """
    results = {
        "accuracy": [],
        "max_depth": [],
        "min_samples_split": [],
        "min_samples_leaf": [],
    }

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, Y_train, random_state=2, test_size=0.1, train_size=0.3
    )

    for params in tqdm(list(itertools.product(*kwargs.values()))):
        # Use defaults for any hyperparameter not included in kwargs
        max_depth_i = (
            None
            if "max_depth" not in kwargs
            else params[list(kwargs.keys()).index("max_depth")]
        )
        min_samples_split_i = (
            2
            if "min_samples_split" not in kwargs
            else params[list(kwargs.keys()).index("min_samples_split")]
        )
        min_samples_leaf_i = (
            1
            if "min_samples_leaf" not in kwargs
            else params[list(kwargs.keys()).index("min_samples_leaf")]
        )

        dtc = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=max_depth_i,
            min_samples_split=min_samples_split_i,
            min_samples_leaf=min_samples_leaf_i,
        )
        dtc.fit(X_tr, y_tr)

        results["accuracy"].append(dtc.score(X_val, y_val) * 100)
        results["max_depth"].append(max_depth_i)
        results["min_samples_split"].append(min_samples_split_i)
        results["min_samples_leaf"].append(min_samples_leaf_i)

    fig = plt.figure(figsize=(18, 12))

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.scatter(
        results["max_depth"],
        results["min_samples_split"],
        results["min_samples_leaf"],
        c=results["accuracy"],
        cmap=plt.hot(),
    )
    ax1.set_xlabel("Max. depth")
    ax1.set_ylabel("Min. samples split")
    ax1.set_zlabel("Min. samples leaf")

    ax2 = fig.add_subplot(2, 2, 2)
    img2 = ax2.scatter(
        results["max_depth"],
        results["min_samples_split"],
        c=results["accuracy"],
        cmap=plt.hot(),
    )
    ax2.set_xlabel("Max. depth")
    ax2.set_ylabel("Min. samples split")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.scatter(
        results["max_depth"],
        results["min_samples_leaf"],
        c=results["accuracy"],
        cmap=plt.hot(),
    )
    ax3.set_xlabel("Max. depth")
    ax3.set_ylabel("Min. samples leaf")

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.scatter(
        results["min_samples_split"],
        results["min_samples_leaf"],
        c=results["accuracy"],
        cmap=plt.hot(),
    )
    ax4.set_xlabel("Min. samples split")
    ax4.set_ylabel("Min. samples leaf")

    fig.colorbar(img2, pad=0.2, label="Accuracy (%)")
    fig.tight_layout(pad=5)
    plt.savefig("Accuracy.png", dpi=500)

    max_acc = max(results["accuracy"])
    pos_max = results["accuracy"].index(max_acc)
    print(
        "Max accuracy:\n"
        f"\tAccuracy: {max_acc:.2f}%\n"
        f"\tMax. depth: {results['max_depth'][pos_max]}\n"
        f"\tMin. samples split: {results['min_samples_split'][pos_max]}\n"
        f"\tMin. samples leaf: {results['min_samples_leaf'][pos_max]}"
    )


# Coarse grid search
compare_accuracy(
    MC[["Luminosity", "PSP"]],
    MC.Particle,
    max_depth=[1, 5, 8, 9, 10],
    min_samples_leaf=[1, 2, 3, 5, 10, 20],
    min_samples_split=[0.1, 0.25, 0.5, 0.75, 0.95, 2, 5, 10],
)

# Fine grid search around the best region
compare_accuracy(
    MC[["Luminosity", "PSP"]],
    MC.Particle,
    max_depth=[10, 11],
    min_samples_leaf=[19, 20, 21],
    min_samples_split=[0.95, 2, 3],
)

compare_accuracy(
    MC[["Luminosity", "PSP"]],
    MC.Particle,
    max_depth=[11, 12, 13],
    min_samples_leaf=[21, 22, 23],
    min_samples_split=[2],
)


# ---------------------------------------------------------------------------
# Train selected decision trees
# ---------------------------------------------------------------------------

# Depth-unrestricted baseline
dtc = DecisionTreeClassifier(criterion="entropy")
dtc.fit(X_train, Y_train)

# Shallow tree (depth 1) for interpretability
dtc1 = DecisionTreeClassifier(criterion="entropy", max_depth=1)
dtc1.fit(X_train, Y_train)

# Best configuration from grid search
dtc2 = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=11,
    min_samples_leaf=21,
    min_samples_split=2,
)
dtc2.fit(X_train, Y_train)
print(export_text(dtc))

# Additional depths for visual comparison
dtc4 = DecisionTreeClassifier(criterion="entropy", max_depth=4)
dtc4.fit(X_train, Y_train)

dtc5 = DecisionTreeClassifier(criterion="entropy", max_depth=5)
dtc5.fit(X_train, Y_train)


# ---------------------------------------------------------------------------
# Visualisation — decision boundaries on MC and NFS data
# ---------------------------------------------------------------------------

fig, axs = plt.subplots(3, 2, figsize=(15, 15))
axs[0][0].set_title("Monte Carlo simulation")
axs[0][1].set_title("Measurements with AmBe at NFS")

for line, tree in enumerate([dtc1, dtc, dtc2]):
    score = round(tree.score(X_test, Y_test) * 100, 2)

    axs[line][0].hist2d(
        MC.Luminosity, MC.PSP, range=[[5000, 67000], [0, 0.6]], bins=[1000, 1000]
    )
    axs[line][1].hist2d(
        NFS.Luminosity, NFS.PSP, range=[[5000, 67000], [0, 0.6]], bins=[1000, 1000]
    )

    y_pred = numpy.reshape(tree.predict(grid), feature_1.shape)
    display = DecisionBoundaryDisplay(xx0=feature_1, xx1=feature_2, response=y_pred)
    display.plot(ax=axs[line][0], alpha=0.25)
    display.plot(ax=axs[line][1], alpha=0.25)

    axs[line][0].plot([], [], " ", label=f"Accuracy: {score}%")
    axs[line][0].legend(loc="upper right")

for ax in axs.flat:
    ax.set(xlabel="Luminosity [channel]", ylabel="Pulse Shape Parameter")
    ax.label_outer()

fig.tight_layout()
fig.savefig("f1.png")
plt.show()
