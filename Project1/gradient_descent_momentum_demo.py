"""
Gradient descent with and without momentum on a cubic polynomial.

Demonstrates convergence on  y = x³ - 3x² + 7  by comparing plain gradient
descent with the momentum variant.  Both optimisers seek the local minimum
near x = 2.
"""

import matplotlib.pyplot as plt
import numpy as np


def _f(x: float) -> float:
    return x**3 - 3.0 * x**2 + 7.0


def _df(x: float) -> float:
    return 3.0 * x**2 - 6.0 * x


def gradient_descent(x_start: float, learning_rate: float,
                     precision: float = 1e-8) -> tuple[list, list]:
    """
    Plain gradient descent until successive steps are within *precision*.

    Parameters
    ----------
    x_start : float
        Starting point for the search.
    learning_rate : float
        Step size (η).
    precision : float
        Convergence tolerance on |x_new - x_prev|.

    Returns
    -------
    x_path, y_path : lists
        Coordinates of the optimisation trajectory.
    """
    x_prev = x_start - 1.0      # ensure the while condition fires at least once
    x_curr = x_start
    x_path, y_path = [x_curr], [_f(x_curr)]

    while abs(x_curr - x_prev) > precision:
        x_prev = x_curr
        x_curr = x_prev - learning_rate * _df(x_prev)
        x_path.append(x_curr)
        y_path.append(_f(x_curr))

    print(f"[GD]       minimum at x = {x_curr:.6f}  ({len(x_path)} steps)")
    return x_path, y_path


def gradient_descent_momentum(x_start: float, learning_rate: float,
                               momentum: float,
                               precision: float = 1e-8) -> tuple[list, list]:
    """
    Gradient descent with momentum.

    The velocity is accumulated as:
        v_{t+1} = η · ∇f(x_t) + β · v_t
        x_{t+1} = x_t - v_{t+1}

    Parameters
    ----------
    x_start : float
        Starting point.
    learning_rate : float
        Step size (η).
    momentum : float
        Momentum coefficient (β), typically in [0, 1).
    precision : float
        Convergence tolerance.

    Returns
    -------
    x_path, y_path : lists
        Coordinates of the optimisation trajectory.
    """
    x_prev = x_start - 1.0
    x_curr = x_start
    velocity = 0.0
    x_path, y_path = [x_curr], [_f(x_curr)]

    while abs(x_curr - x_prev) > precision:
        x_prev = x_curr
        velocity = learning_rate * _df(x_prev) + momentum * velocity
        x_curr = x_prev - velocity
        x_path.append(x_curr)
        y_path.append(_f(x_curr))

    print(f"[GD+Mom]   minimum at x = {x_curr:.6f}  ({len(x_path)} steps)")
    return x_path, y_path


def main() -> None:
    x_grid = np.linspace(-1, 3, 500)
    y_grid = _f(x_grid)

    x_path, y_path = gradient_descent(x_start=0.5, learning_rate=0.009)
    x_mom_path, y_mom_path = gradient_descent_momentum(
        x_start=0.5, learning_rate=0.009, momentum=0.3
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, xp, yp, title in [
        (ax1, x_path, y_path, "Gradient Descent"),
        (ax2, x_mom_path, y_mom_path, "Gradient Descent with Momentum"),
    ]:
        ax.plot(x_grid, y_grid, color="red", label="f(x)")
        ax.plot(xp, yp, color="green", lw=0.8)
        ax.scatter(xp, yp, s=10, color="green", zorder=3, label="Path")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
