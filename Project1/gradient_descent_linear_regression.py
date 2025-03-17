"""
Batch gradient descent for linear regression on the California housing dataset.

Implements gradient descent from scratch and compares the converged weights
with scikit-learn's SGDRegressor.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler


def predict(weights: np.ndarray, X: np.ndarray, bias: float) -> np.ndarray:
    """Linear prediction: ŷ = X @ weights + bias."""
    return X @ weights + bias


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    n = len(y_true)
    return (1 / n) * np.sum((y_true - y_pred) ** 2)


def grad_weights(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Gradient of MSE w.r.t. the weight vector."""
    return (2 / len(y_true)) * (X.T @ (y_pred - y_true))


def grad_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Gradient of MSE w.r.t. the bias scalar."""
    return (2 / len(y_true)) * np.sum(y_pred - y_true)


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.001,
    n_epochs: int = 2000,
) -> tuple[np.ndarray, float, list]:
    """
    Minimise MSE by batch gradient descent.

    Parameters
    ----------
    X : np.ndarray of shape (n, p)
        Standardised feature matrix.
    y : np.ndarray of shape (n,)
        Target values.
    learning_rate : float
        Step size per epoch.
    n_epochs : int
        Number of full-data passes.

    Returns
    -------
    weights : np.ndarray
    bias : float
    loss_history : list of float
    """
    weights = np.random.randn(X.shape[1])
    bias = 0.0
    loss_history = []

    for _ in range(n_epochs):
        y_pred = predict(weights, X, bias)
        weights = weights - learning_rate * grad_weights(X, y, y_pred)
        bias = bias - learning_rate * grad_bias(y, y_pred)
        loss_history.append(mse_loss(y, y_pred))

    return weights, bias, loss_history


def main() -> None:
    data = fetch_california_housing()
    X_raw, y = data.data, data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    weights, bias, loss_history = gradient_descent(X, y)
    print(f"Bias:       {bias:.4f}")
    print(f"Final MSE:  {loss_history[-1]:.4f}")

    # Compare with scikit-learn
    sk_model = SGDRegressor(
        alpha=0.001, learning_rate="constant", eta0=0.001, max_iter=2000, tol=None
    )
    sk_model.fit(X, y)
    y_pred_sk = sk_model.predict(X)
    print(f"sklearn MSE: {mse_loss(y, y_pred_sk):.4f}")

    results = pd.DataFrame({
        "y_actual":    np.round(y[:10], 2),
        "y_predicted": np.round(predict(weights, X[:10], bias), 2),
    })
    print("\nFirst 10 predictions:")
    print(results.to_string(index=False))

    plt.plot(range(1, len(loss_history)), loss_history[1:])
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Batch Gradient Descent — Training Loss")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
