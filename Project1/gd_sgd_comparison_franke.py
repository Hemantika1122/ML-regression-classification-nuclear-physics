"""
Batch gradient descent vs. stochastic gradient descent on the Franke function.

Generates noisy Franke function data, fits a linear model f(x,y) = θ₀ + θ₁x + θ₂y
with both GD and SGD, then compares training cost curves and test-set MSE.

A secondary experiment tunes the learning rate for batch GD to find the
value that minimises the final training cost.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error


# ---------------------------------------------------------------------------
# Franke function
# ---------------------------------------------------------------------------

def franke_function(x: np.ndarray, y: np.ndarray, noise: float = 0.0) -> np.ndarray:
    """
    Evaluate the Franke function, optionally adding Gaussian noise.

    Parameters
    ----------
    x, y : array-like
        Input coordinates on [0, 1].
    noise : float
        Standard deviation of additive Gaussian noise (0 = no noise).

    Returns
    -------
    np.ndarray
    """
    t1 = 0.75 * np.exp(-(0.25 * (9*x - 2)**2) - 0.25 * ((9*y - 2)**2))
    t2 = 0.75 * np.exp(-((9*x + 1)**2) / 49.0 - 0.1 * (9*y + 1))
    t3 = 0.50 * np.exp(-(9*x - 7)**2 / 4.0 - 0.25 * ((9*y - 3)**2))
    t4 = -0.20 * np.exp(-(9*x - 4)**2 - (9*y - 7)**2)
    out = t1 + t2 + t3 + t4
    if noise > 0:
        out = out + np.random.randn(*np.shape(x)) * noise
    return out


# ---------------------------------------------------------------------------
# Cost and gradient for linear model  ẑ = θ₀ + θ₁x + θ₂y
# ---------------------------------------------------------------------------

def _cost(theta0: float, theta1: float, theta2: float,
          x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """MSE of linear model on (x, y) → z."""
    h = theta0 + theta1 * x + theta2 * y
    return float(np.mean((h - z) ** 2))


# ---------------------------------------------------------------------------
# Batch gradient descent
# ---------------------------------------------------------------------------

def gradient_descent(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    theta0: float = 0.0, theta1: float = 0.0, theta2: float = 0.0,
    alpha: float = 0.1,
    n_iterations: int = 1000,
) -> tuple[float, float, float, np.ndarray]:
    """
    Batch gradient descent for the linear model ẑ = θ₀ + θ₁x + θ₂y.

    Parameters
    ----------
    x, y, z : np.ndarray of shape (n,)
        Training data.
    theta0, theta1, theta2 : float
        Initial parameter values.
    alpha : float
        Learning rate.
    n_iterations : int
        Number of full-data passes.

    Returns
    -------
    theta0, theta1, theta2 : float
        Converged parameters.
    cost_history : np.ndarray of shape (n_iterations,)
    """
    m = len(x)
    cost_history = np.zeros(n_iterations)

    for i in range(n_iterations):
        h = theta0 + theta1 * x + theta2 * y
        theta0 -= alpha / m * np.sum(h - z)
        theta1 -= alpha / m * np.sum((h - z) * x)
        theta2 -= alpha / m * np.sum((h - z) * y)
        cost_history[i] = _cost(theta0, theta1, theta2, x, y, z)

    return theta0, theta1, theta2, cost_history


# ---------------------------------------------------------------------------
# Stochastic gradient descent
# ---------------------------------------------------------------------------

def stochastic_gradient_descent(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    theta0: float = 0.0, theta1: float = 0.0, theta2: float = 0.0,
    alpha: float = 0.1,
    n_iterations: int = 1000,
) -> tuple[float, float, float, np.ndarray]:
    """
    Stochastic gradient descent for the linear model ẑ = θ₀ + θ₁x + θ₂y.

    Iterates over every sample in order within each epoch.

    Parameters
    ----------
    x, y, z : np.ndarray of shape (n,)
        Training data.
    theta0, theta1, theta2 : float
        Initial parameter values.
    alpha : float
        Learning rate.
    n_iterations : int
        Number of epochs (full passes through the data).

    Returns
    -------
    theta0, theta1, theta2 : float
        Converged parameters.
    cost_history : np.ndarray of shape (n_iterations,)
    """
    m = len(x)
    cost_history = np.zeros(n_iterations)

    for i in range(n_iterations):
        for j in range(m):
            h = theta0 + theta1 * x[j] + theta2 * y[j]
            theta0 -= alpha * (h - z[j])
            theta1 -= alpha * (h - z[j]) * x[j]
            theta2 -= alpha * (h - z[j]) * y[j]
        cost_history[i] = _cost(theta0, theta1, theta2, x, y, z)

    return theta0, theta1, theta2, cost_history


# ---------------------------------------------------------------------------
# Learning-rate tuning for batch GD
# ---------------------------------------------------------------------------

def tune_learning_rate(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    learning_rates: list,
    n_iterations: int = 1000,
) -> None:
    """
    Run batch GD for each learning rate and plot the cost curve.

    Parameters
    ----------
    x, y, z : np.ndarray
        Training data with bias column already appended.
    learning_rates : list of float
        Candidate learning rates to compare.
    n_iterations : int
        Maximum iterations per run.
    """
    # Reuse vector-form GD here (design-matrix formulation)
    def _gd_vector(X_mat: np.ndarray, z_vec: np.ndarray,
                   lr: float, iters: int):
        w = np.zeros(X_mat.shape[1])
        costs = []
        for _ in range(iters):
            z_pred = X_mat @ w
            w = w - lr * (X_mat.T @ (z_pred - z_vec)) / len(z_vec)
            costs.append(float(np.mean((z_pred - z_vec) ** 2)))
        return costs

    X_mat = np.column_stack([x, y, np.ones_like(x)])
    best_lr, best_final = None, float("inf")

    plt.figure()
    for lr in learning_rates:
        costs = _gd_vector(X_mat, z, lr, n_iterations)
        plt.plot(costs, label=f"α={lr}")
        if costs[-1] < best_final:
            best_final, best_lr = costs[-1], lr

    plt.xlabel("Iteration")
    plt.ylabel("Cost (MSE)")
    plt.title("Batch GD — Cost vs. Iteration for Different Learning Rates")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"Best learning rate: {best_lr}  (final cost = {best_final:.6f})")


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main() -> None:
    np.random.seed(0)
    n_samples = 1000

    x = np.random.rand(n_samples)
    y = np.random.rand(n_samples)
    z = franke_function(x, y, noise=0.1)

    # Train/test split (80 / 20)
    x_train, y_train, z_train = x[:800], y[:800], z[:800]
    x_test,  y_test,  z_test  = x[800:], y[800:], z[800:]

    alpha = 0.1
    n_iter = 1000

    # Batch GD
    t0, t1, t2, cost_gd = gradient_descent(
        x_train, y_train, z_train, alpha=alpha, n_iterations=n_iter
    )
    # SGD (starting from GD's converged point to enable fair comparison)
    t0s, t1s, t2s, cost_sgd = stochastic_gradient_descent(
        x_train, y_train, z_train, alpha=alpha, n_iterations=n_iter
    )

    # Cost curves
    plt.figure()
    plt.plot(cost_gd,  label="Batch GD")
    plt.plot(cost_sgd, label="SGD")
    plt.xlabel("Iteration / Epoch")
    plt.ylabel("MSE")
    plt.title("GD vs. SGD — Training Cost")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Test-set evaluation (using SGD parameters, which ran last)
    z_pred_gd  = t0  + t1  * x_test + t2  * y_test
    z_pred_sgd = t0s + t1s * x_test + t2s * y_test
    print(f"Test MSE — Batch GD:  {mean_squared_error(z_test, z_pred_gd):.6f}")
    print(f"Test MSE — SGD:       {mean_squared_error(z_test, z_pred_sgd):.6f}")

    # Learning-rate sensitivity
    tune_learning_rate(
        x_train, y_train, z_train,
        learning_rates=[0.01, 0.02, 0.05, 0.1, 0.5],
        n_iterations=500,
    )


if __name__ == "__main__":
    main()
