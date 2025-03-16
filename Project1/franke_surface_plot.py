"""
Franke function 3-D surface visualisation.

Evaluates and plots the Franke function over [0, 1]², a standard benchmark
surface used in regression and interpolation studies.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def franke_function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Evaluate the Franke function.

    The function is a weighted sum of four Gaussian-shaped terms:
        f(x,y) = 0.75·g1 + 0.75·g2 + 0.5·g3 - 0.2·g4

    Parameters
    ----------
    x, y : array-like
        Input coordinates on [0, 1].

    Returns
    -------
    np.ndarray
        Function values at every (x, y) point.
    """
    t1 = 0.75 * np.exp(-(0.25 * (9*x - 2)**2) - 0.25 * (9*y - 2)**2)
    t2 = 0.75 * np.exp(-((9*x + 1)**2) / 49.0 - 0.1 * (9*y + 1))
    t3 = 0.50 * np.exp(-(9*x - 7)**2 / 4.0 - 0.25 * (9*y - 3)**2)
    t4 = -0.20 * np.exp(-(9*x - 4)**2 - (9*y - 7)**2)
    return t1 + t2 + t3 + t4


def main() -> None:
    x = np.arange(0, 1, 0.05)
    y = np.arange(0, 1, 0.05)
    x, y = np.meshgrid(x, y)
    z = franke_function(x, y)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(x, y, z, cmap=matplotlib.cm.coolwarm,
                           linewidth=0, antialiased=False)
    fig.colorbar(surf, shrink=0.5, aspect=5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x, y)")
    ax.set_title("Franke Function")
    plt.show()


if __name__ == "__main__":
    main()
