#!/usr/bin/env python3
"""
Credit card default prediction using a Keras neural network and logistic regression.

Reads the UCI credit-card default dataset, trains a three-layer sigmoid
neural network, evaluates it with a cumulative gain chart and area ratio,
and compares performance against logistic regression at multiple regularisation
strengths (C = 0.001, 1, 100).
"""

import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scikitplot as skplt
import tensorflow as tf
from IPython.display import display
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

df = pd.read_excel("default of credit card clients.xls", header=[0, 1], index_col=0)

X = df.iloc[:, 0:23]
y = df.iloc[:, 23]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)  # transform only — do not refit on test data


# ---------------------------------------------------------------------------
# Keras neural network
# ---------------------------------------------------------------------------

our_model = tf.keras.Sequential(
    [
        tf.keras.layers.Dense(40, activation="sigmoid", input_dim=X.shape[1]),
        tf.keras.layers.Dense(20, activation="sigmoid"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]
)
our_model.compile(loss="binary_crossentropy", optimizer="adam")
print(our_model.summary())

our_model.fit(X_train, y_train, epochs=10, batch_size=16)

probas = our_model.predict(X_test)
y_pred = np.c_[1 - probas, probas]


# ---------------------------------------------------------------------------
# Cumulative gain chart
# ---------------------------------------------------------------------------

def best_gain_curve(defaults: int, total: int) -> tuple:
    """Compute the ideal (best-possible) cumulative gain curve.

    Parameters:
        defaults: Number of positive cases in the test set.
        total: Total number of test samples.

    Returns:
        Tuple of (abscissa, gain) arrays for the ideal curve.
    """
    x = np.linspace(0, 1, total)
    y1 = np.linspace(0, 1, defaults)
    y2 = np.ones(total - defaults)
    return x, np.concatenate([y1, y2])


skplt.metrics.plot_cumulative_gain(y_test, y_pred)
defaults = int(sum(y_test))
total = len(y_test)
x, best = best_gain_curve(defaults, total)
plt.plot(x, best)
plt.show()

skplt.metrics.plot_lift_curve(y_test, y_pred)


# ---------------------------------------------------------------------------
# Area ratio (Gini coefficient)
# ---------------------------------------------------------------------------

score = y_pred[:, 1]
pos = pd.get_dummies(y_test).to_numpy()[:, 1]
npos = np.sum(pos)
index = np.argsort(score)[::-1]
gain = np.cumsum(pos[index]) / npos
n = y_test.shape[0]
abscissa = np.arange(1, n + 1) / n

area_model = metrics.auc(abscissa, gain) - metrics.auc(abscissa, abscissa)
area_best = metrics.auc(abscissa, best) - metrics.auc(abscissa, abscissa)
print(f"Neural network area ratio: {area_model / area_best:.4f}")


# ---------------------------------------------------------------------------
# Logistic regression comparison
# ---------------------------------------------------------------------------

np.random.seed(2)
random.seed(2)

df2 = pd.read_excel(
    "default of credit card clients.xls", header=1, skiprows=0, index_col=0
)
df2.rename(
    columns={"default payment next month": "defaultPaymentNextMonth"}, inplace=True
)

X2 = df2.loc[:, df2.columns != "defaultPaymentNextMonth"]
y2 = df2.loc[:, df2.columns == "defaultPaymentNextMonth"]

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2)

sc = StandardScaler()
X2_train = sc.fit_transform(X2_train)
X2_test = sc.transform(X2_test)  # transform only — do not refit on test data

logreg = LogisticRegression(C=1, random_state=42).fit(X2_train, y2_train)
logreg0001 = LogisticRegression(C=0.001, random_state=42).fit(X2_train, y2_train)
logreg100 = LogisticRegression(C=100, random_state=42).fit(X2_train, y2_train)

print(f"C=1    — train: {logreg.score(X2_train, y2_train):.3f}, test: {logreg.score(X2_test, y2_test):.3f}")
print(f"C=0.001 — train: {logreg0001.score(X2_train, y2_train):.3f}, test: {logreg0001.score(X2_test, y2_test):.3f}")
print(f"C=100  — train: {logreg100.score(X2_train, y2_train):.3f}, test: {logreg100.score(X2_test, y2_test):.3f}")


# Coefficient magnitude plot across regularisation strengths
lrn = LogisticRegression(solver="lbfgs", max_iter=500)
model_lrn = lrn.fit(X2_train, np.array(y2_train).ravel())

credit_features = list(X2.columns)
plt.figure(figsize=(8, 6))
plt.plot(logreg.coef_.T, "o", label="C=1")
plt.plot(logreg100.coef_.T, "^", label="C=100")
plt.plot(logreg0001.coef_.T, "v", label="C=0.001")
plt.xticks(range(X2.shape[1]), credit_features, rotation=90)
plt.hlines(0, 0, X2.shape[1])
plt.ylim(-5, 5)
plt.xlabel("Feature")
plt.ylabel("Coefficient magnitude")
plt.legend()
plt.savefig("log_coef.png")


# Cumulative gain and area ratio for logistic regression
probas_lrn = model_lrn.predict_proba(X2_test)
test_y = np.array(y2_test).ravel()
indices = np.argsort(probas_lrn[:, 0])
test_y_sorted = test_y[indices]

skplt.metrics.plot_cumulative_gain(test_y, probas_lrn)
defaults2 = int(sum(test_y == 1))
total2 = len(test_y)
x2, best2 = best_gain_curve(defaults2, total2)
plt.plot(x2, best2)
plt.show()

npos2 = np.sum(test_y)
cpos2 = np.cumsum(test_y_sorted)
logclas = cpos2 / npos2
abscissa2 = np.arange(1, total2 + 1) / total2

area_log = metrics.auc(abscissa2, logclas) - metrics.auc(abscissa2, abscissa2)
area_best2 = metrics.auc(abscissa2, best2) - metrics.auc(abscissa2, abscissa2)
print(f"Logistic regression area ratio: {area_log / area_best2:.4f}")
