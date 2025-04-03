#!/usr/bin/env python3
"""
AmBe logistic regression classifier using the custom FFNN from neural_network.py.

Loads the Wisconsin breast-cancer dataset as a stand-in to verify that the
FFNN logistic regression setup works, then demonstrates the equivalent
configuration for AmBe data (Luminosity, PSP → Particle).
"""

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from neural_network import FFNN, sigmoid, CostLogReg, Adam

# ---------------------------------------------------------------------------
# Data preparation (Wisconsin breast cancer as integration check)
# ---------------------------------------------------------------------------

wisconsin = load_breast_cancer()
X = wisconsin.data
target = wisconsin.target.reshape(-1, 1)

X_train, X_val, t_train, t_val = train_test_split(X, target)

scaler = MinMaxScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_val = scaler.transform(X_val)

# ---------------------------------------------------------------------------
# Logistic regression FFNN
# ---------------------------------------------------------------------------

input_nodes = X_train.shape[1]
output_nodes = 1

logistic_regression = FFNN(
    (input_nodes, output_nodes),
    output_func=sigmoid,
    cost_func=CostLogReg,
    seed=2023,
)
logistic_regression.reset_weights()

scheduler = Adam(eta=1e-3, rho=0.9, rho2=0.999)
scores = logistic_regression.fit(
    X_train, t_train, scheduler, epochs=500, X_val=X_val, t_val=t_val
)
