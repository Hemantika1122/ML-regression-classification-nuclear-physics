"""
Stochastic gradient descent for linear regression on the California housing dataset.

Implements SGD from scratch with per-sample weight updates, then cross-checks
the result against scikit-learn's SGDRegressor.
"""

import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


def predict_single(weights: np.ndarray, x: np.ndarray, bias: float) -> float:
    """Linear prediction for a single sample."""
    return float(weights @ x + bias)


def grad_weights_single(x: np.ndarray, y_true: float, y_pred: float,
                        n: int) -> np.ndarray:
    """Per-sample gradient of MSE w.r.t. weights, scaled by 1/n."""
    return (2 / n) * (-x * (y_true - y_pred))


def grad_bias_single(y_true: float, y_pred: float, n: int) -> float:
    """Per-sample gradient of MSE w.r.t. bias, scaled by 1/n."""
    return (2 / n) * (-(y_true - y_pred))


def sgd(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.001,
    n_epochs: int = 2000,
) -> tuple[np.ndarray, float, list]:
    """
    Stochastic gradient descent with random sample selection each step.

    In each epoch, one update is performed per training sample with a
    randomly drawn sample (with replacement).

    Parameters
    ----------
    X : np.ndarray of shape (n, p)
        Standardised feature matrix.
    y : np.ndarray of shape (n,)
        Target values.
    learning_rate : float
        Step size.
    n_epochs : int
        Number of passes over the dataset.

    Returns
    -------
    weights : np.ndarray
    bias : float
    loss_history : list of float
        Per-epoch loss on the last sampled point.
    """
    n = len(X)
    weights = np.random.randn(X.shape[1])
    bias = 0.0
    loss_history = []

    for _ in tqdm(range(n_epochs), desc="SGD"):
        for _ in range(n):
            idx = random.randint(0, n - 1)
            y_pred = predict_single(weights, X[idx], bias)
            weights = weights - learning_rate * grad_weights_single(
                X[idx], y[idx], y_pred, n
            )
            bias = bias - learning_rate * grad_bias_single(y[idx], y_pred, n)

        # Epoch-level loss recorded on the last sampled point
        loss_history.append((y[idx] - y_pred) ** 2)

    return weights, bias, loss_history


def main() -> None:
    data = fetch_california_housing()
    X_raw, y = data.data, data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    weights, bias, loss_history = sgd(X, y)
    print(f"\nCustom SGD bias:    {bias:.4f}")

    sk_model = SGDRegressor(
        alpha=0, learning_rate="constant", eta0=0.001, max_iter=2000, tol=None
    )
    sk_model.fit(X, y)
    print(f"sklearn SGD bias:   {sk_model.intercept_[0]:.4f}")

    y_pred_all = np.array([predict_single(weights, X[i], bias) for i in range(len(X))])
    results = pd.DataFrame({
        "y_actual":    np.round(y[:10], 2),
        "y_predicted": np.round(y_pred_all[:10], 1),
    })
    print("\nFirst 10 predictions:")
    print(results.to_string(index=False))

    plt.plot(np.arange(1, len(loss_history)), loss_history[1:])
    plt.xlabel("Epoch")
    plt.ylabel("Loss (last sample)")
    plt.title("SGD Training Loss")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
