"""
OLS, Lasso, and Ridge regression on the Franke function with k-fold
cross-validation and regularisation strength tuning.

For each method the script:
    1. Fits a degree-5 polynomial model on a dense grid.
    2. Visualises the predicted surface.
    3. Evaluates with k-fold cross-validation at several regularisation
       strengths (Lasso and Ridge) or with the manual OLS k-fold.
    4. Performs a scikit-learn cross-val sweep over a log-spaced alpha grid
       for both penalised methods and plots R² and MSE vs alpha.
"""

from matplotlib import cm
from matplotlib.ticker import FormatStrFormatter, LinearLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection
import matplotlib.pyplot as plt
import numpy as np
from sklearn import linear_model
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import PolynomialFeatures


# ---------------------------------------------------------------------------
# Franke function
# ---------------------------------------------------------------------------

def franke_function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate the Franke function on arrays or a grid."""
    t1 = 0.75 * np.exp(-(0.25 * (9*x - 2)**2) - 0.25 * (9*y - 2)**2)
    t2 = 0.75 * np.exp(-((9*x + 1)**2) / 49.0 - 0.1 * (9*y + 1))
    t3 = 0.50 * np.exp(-(9*x - 7)**2 / 4.0 - 0.25 * (9*y - 3)**2)
    t4 = -0.20 * np.exp(-(9*x - 4)**2 - (9*y - 7)**2)
    return t1 + t2 + t3 + t4


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def make_meshgrid(x_vec: np.ndarray, y_vec: np.ndarray) -> tuple:
    """Return (x_grid, y_grid, z_grid) for the Franke function."""
    x_grid, y_grid = np.meshgrid(x_vec, y_vec)
    return x_grid, y_grid, franke_function(x_grid, y_grid)


def flatten_grid(x_grid, y_grid, z_grid) -> tuple:
    """Flatten 2-D mesh arrays to (n, 1) column vectors."""
    x = x_grid.reshape(-1, 1)
    y = y_grid.reshape(-1, 1)
    z = z_grid.reshape(-1, 1)
    return x, y, z, x.shape[0]


# ---------------------------------------------------------------------------
# Design matrix and OLS
# ---------------------------------------------------------------------------

def design_matrix_poly5(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Degree-5 polynomial design matrix (21 columns)."""
    return np.c_[
        np.ones(x.shape),
        x, y,
        x**2, x*y, y**2,
        x**3, x**2*y, x*y**2, y**3,
        x**4, x**3*y, x**2*y**2, x*y**3, y**4,
        x**5, x**4*y, x**3*y**2, x**2*y**3, x*y**4, y**5,
    ]


def ols_beta(X_design: np.ndarray, z: np.ndarray) -> np.ndarray:
    """OLS estimator: β = (XᵀX)⁻¹ Xᵀz."""
    return np.linalg.inv(X_design.T @ X_design) @ X_design.T @ z


def ridge_beta(X_design: np.ndarray, z: np.ndarray,
               lambda_r: float = 0.5) -> np.ndarray:
    """Ridge estimator: β = (XᵀX + λI)⁻¹ Xᵀz."""
    I = np.identity(X_design.shape[1])
    return np.linalg.inv(X_design.T @ X_design + lambda_r * I) @ X_design.T @ z


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_mse(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """Mean squared error: (1/n) Σ (z_i - ẑ_i)²."""
    return float(np.mean((z_true - z_pred) ** 2))


def compute_r2(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """R² coefficient of determination."""
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - z_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def beta_confidence_interval(
    X_design: np.ndarray, z_true: np.ndarray, z_pred: np.ndarray, p: int = 5
) -> tuple:
    """1-σ confidence intervals for OLS coefficients."""
    beta = ols_beta(X_design, z_true)
    N = z_true.size
    sigma2 = (1 / (N - (p - 1))) * np.sum((z_true - z_pred) ** 2)
    cov_beta = np.linalg.inv(X_design.T @ X_design) * sigma2
    std_errors = np.sqrt(np.diag(cov_beta)).reshape(-1, 1)
    intervals = np.c_[beta - std_errors, beta + std_errors]
    return beta, std_errors, intervals


# ---------------------------------------------------------------------------
# Surface plot
# ---------------------------------------------------------------------------

def plot_surface(x_grid, y_grid, z_grid,
                 title: str = "", save_path: str = None) -> None:
    """Draw a labelled 3-D surface."""
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(x_grid, y_grid, z_grid, cmap=cm.gnuplot,
                           linewidth=0, antialiased=False)
    ax.set_zlim(-0.10, 1.40)
    ax.zaxis.set_major_locator(LinearLocator(10))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z — Franke Function")
    if title:
        ax.set_title(title)
    fig.colorbar(surf, shrink=0.7, aspect=6).ax.set_title("Level")
    if save_path:
        plt.savefig(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# k-fold cross-validation helpers
# ---------------------------------------------------------------------------

def _kfold_penalised(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                     k: int, alpha: float, method: str) -> tuple:
    """
    k-fold CV for Lasso or Ridge using sklearn.

    Parameters
    ----------
    x, y, z : np.ndarray of shape (n, 1)
    k : int
        Number of folds.
    alpha : float
        Regularisation strength.
    method : str
        ``"lasso"`` or ``"ridge"``.

    Returns
    -------
    mean_mse, mean_r2 : float
    """
    data = np.concatenate([x, y, z], axis=1)
    np.random.shuffle(data)
    folds = np.array_split(data, k)
    poly = PolynomialFeatures(degree=10)

    mse_total, r2_total = 0.0, 0.0

    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        test  = folds[i]

        X_tr = poly.fit_transform(np.c_[train[:, 0], train[:, 1]])
        X_te = poly.transform(np.c_[test[:, 0],  test[:, 1]])

        if method == "lasso":
            model = linear_model.Lasso(alpha=alpha, max_iter=10_000)
        else:
            model = linear_model.Ridge(alpha=alpha)

        model.fit(X_tr, train[:, 2])
        z_pred = model.predict(X_te)

        n_te = len(test[:, 2])
        mse_total += (1 / n_te) * np.sum((test[:, 2] - z_pred) ** 2)
        z_mean = test[:, 2].mean()
        r2_total += 1 - (np.sum(test[:, 2] - z_pred)**2 /
                         np.sum((test[:, 2] - z_mean)**2))

    return mse_total / k, r2_total / k


def k_fold_lasso(x, y, z, k, alpha):
    """k-fold CV for Lasso regression."""
    return _kfold_penalised(x, y, z, k, alpha, "lasso")


def k_fold_ridge(x, y, z, k, alpha):
    """k-fold CV for Ridge regression."""
    return _kfold_penalised(x, y, z, k, alpha, "ridge")


# ---------------------------------------------------------------------------
# sklearn cross-val alpha sweep
# ---------------------------------------------------------------------------

def sklearn_alpha_sweep(X_feat: np.ndarray, z_vec: np.ndarray,
                        alphas: np.ndarray, method: str,
                        cv: int = 5) -> tuple:
    """
    Cross-validate over a range of regularisation strengths using sklearn.

    Parameters
    ----------
    X_feat : np.ndarray
        Polynomial feature matrix.
    z_vec : np.ndarray
        Target values.
    alphas : np.ndarray
        Log-spaced alpha values to sweep.
    method : str
        ``"lasso"`` or ``"ridge"``.
    cv : int
        Number of CV folds.

    Returns
    -------
    r2_scores, mse_scores : lists
    """
    r2_scores, mse_scores = [], []
    for alpha in alphas:
        if method == "lasso":
            m = Lasso(alpha=alpha, max_iter=10_000)
        else:
            m = Ridge(alpha=alpha)
        r2_scores.append(np.mean(
            cross_val_score(m, X_feat, z_vec, cv=cv, scoring="r2")
        ))
        mse_scores.append(np.mean(
            cross_val_score(m, X_feat, z_vec, cv=cv,
                            scoring="neg_mean_squared_error")
        ))
    return r2_scores, mse_scores


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    x_vec = np.arange(0, 1, 0.005)
    y_vec = np.arange(0, 1, 0.005)
    n_grid = x_vec.size

    x_grid, y_grid, z_grid = make_meshgrid(x_vec, y_vec)
    plot_surface(x_grid, y_grid, z_grid, "Franke Function", "FrankeFunction.png")

    x, y, z, N = flatten_grid(x_grid, y_grid, z_grid)

    # --- OLS -----------------------------------------------------------------
    X_ols = design_matrix_poly5(x, y)
    beta_ols = ols_beta(X_ols, z)
    z_pred_ols = X_ols @ beta_ols

    print("OLS metrics:")
    print(f"  MSE = {compute_mse(z, z_pred_ols):.6f}")
    print(f"  R²  = {compute_r2(z, z_pred_ols):.6f}")

    _, std_err, ci = beta_confidence_interval(X_ols, z, z_pred_ols)
    print(f"  β std. errors (first 5): {std_err[:5].ravel()}")

    plot_surface(x_grid, y_grid, z_pred_ols.reshape(n_grid, n_grid),
                 "OLS Prediction (degree 5)", "FrankeFunction_OLS.png")

    # --- Lasso (no resampling baseline) --------------------------------------
    x_base = np.arange(0, 1, 0.05)
    y_base = np.arange(0, 1, 0.05)
    x_b_grid, y_b_grid = np.meshgrid(x_base, y_base)
    z_b       = franke_function(x_b_grid, y_b_grid)
    z_b_noisy = z_b + 0.01 * np.random.normal(0, 1, z_b.shape)

    poly5 = PolynomialFeatures(degree=5)
    X_b   = poly5.fit_transform(np.c_[x_b_grid.ravel(), y_b_grid.ravel()])

    lasso_base = Lasso(alpha=1e-5, max_iter=10_000)
    lasso_base.fit(X_b, z_b_noisy.ravel())
    z_lasso_pred = lasso_base.predict(X_b)

    print(f"\nLasso (α=1e-5, no resampling):")
    print(f"  MSE = {mean_squared_error(z_b_noisy.ravel(), z_lasso_pred):.6f}")
    print(f"  R²  = {r2_score(z_b_noisy.ravel(), z_lasso_pred):.6f}")

    plot_surface(x_b_grid, y_b_grid,
                 z_lasso_pred.reshape(20, 20),
                 "Lasso Prediction (α=1e-5)", "FrankeFunction_Lasso.png")

    # Lasso k-fold at several alpha values
    print("\nLasso k-fold CV (k=4):")
    for alpha in [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]:
        mse_l, r2_l = k_fold_lasso(x, y, z, k=4, alpha=alpha)
        print(f"  α={alpha:.0e}  MSE={mse_l:.6f}  R²={r2_l:.6f}")

    # --- Ridge (no resampling baseline) --------------------------------------
    ridge_base = Ridge(alpha=10.0)
    ridge_base.fit(X_b, z_b_noisy.ravel())
    z_ridge_pred = ridge_base.predict(X_b)

    print(f"\nRidge (α=10, no resampling):")
    print(f"  MSE = {mean_squared_error(z_b_noisy.ravel(), z_ridge_pred):.6f}")
    print(f"  R²  = {r2_score(z_b_noisy.ravel(), z_ridge_pred):.6f}")

    plot_surface(x_b_grid, y_b_grid,
                 z_ridge_pred.reshape(20, 20),
                 "Ridge Prediction (α=10)", "FrankeFunction_Ridge.png")

    # Ridge k-fold at several alpha values
    print("\nRidge k-fold CV (k=4):")
    for alpha in [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]:
        mse_r, r2_r = k_fold_ridge(x, y, z, k=4, alpha=alpha)
        print(f"  α={alpha:.0e}  MSE={mse_r:.6f}  R²={r2_r:.6f}")

    # --- sklearn alpha sweep (Lasso and Ridge) --------------------------------
    x_rand, y_rand = (a.reshape(-1, 1)
                      for a in np.meshgrid(*np.random.rand(2, 100)))
    X_rand = PolynomialFeatures(degree=5, include_bias=False).fit_transform(
        np.c_[x_rand, y_rand]
    )
    z_rand = (franke_function(x_rand.ravel(), y_rand.ravel()) +
              0.01 * np.random.randn(len(x_rand)))

    alphas = np.logspace(-8, 2, 50)

    for method_name, method_key in [("Lasso", "lasso"), ("Ridge", "ridge")]:
        r2s, mses = sklearn_alpha_sweep(X_rand, z_rand, alphas, method_key)
        print(f"\n{method_name} CV sweep — best R²: {max(r2s):.4f}  "
              f"best MSE: {min(np.abs(mses)):.6f}")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.semilogx(alphas, r2s)
        ax1.set_xlabel("α"); ax1.set_ylabel("R²")
        ax1.set_title(f"{method_name} CV — R² vs α (degree 5)")
        ax2.semilogx(alphas, np.abs(mses))
        ax2.set_xlabel("α"); ax2.set_ylabel("MSE")
        ax2.set_title(f"{method_name} CV — MSE vs α (degree 5)")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
