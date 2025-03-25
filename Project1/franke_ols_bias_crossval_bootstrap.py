"""
OLS regression on the Franke function with bias-variance analysis,
k-fold cross-validation (manual and sklearn), and bootstrap resampling.

The script fits a degree-5 polynomial OLS model to noisy Franke function
data, then compares three validation strategies:
    - No resampling (in-sample evaluation)
    - k-fold cross-validation using sklearn's KFold
    - Bootstrap resampling
"""

from matplotlib import cm
from matplotlib.ticker import FormatStrFormatter, LinearLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import PolynomialFeatures


# ---------------------------------------------------------------------------
# Franke function
# ---------------------------------------------------------------------------

def franke_function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Evaluate the Franke function.

    Standard test surface: weighted sum of four Gaussians over [0, 1]².
    """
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
    """
    Flatten 2-D mesh arrays to column vectors.

    Returns
    -------
    x, y, z : np.ndarray of shape (n, 1)
    n : int
        Number of data points.
    """
    x = x_grid.reshape(-1, 1)
    y = y_grid.reshape(-1, 1)
    z = z_grid.reshape(-1, 1)
    return x, y, z, x.shape[0]


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------

def design_matrix_poly5(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Build the degree-5 polynomial design matrix for two variables.

    Columns: [1, x, y, x², xy, y², x³, ..., y⁵]  (21 terms total)
    """
    return np.c_[
        np.ones(x.shape),
        x, y,
        x**2, x*y, y**2,
        x**3, x**2*y, x*y**2, y**3,
        x**4, x**3*y, x**2*y**2, x*y**3, y**4,
        x**5, x**4*y, x**3*y**2, x**2*y**3, x*y**4, y**5,
    ]


# ---------------------------------------------------------------------------
# OLS solver
# ---------------------------------------------------------------------------

def ols_beta(X_design: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Ordinary least-squares estimator: β = (XᵀX)⁻¹ Xᵀz."""
    return np.linalg.inv(X_design.T @ X_design) @ X_design.T @ z


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_mse(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """Mean squared error: (1/n) Σ (z_i - ẑ_i)²."""
    n = z_true.size
    return float((1 / n) * np.sum((z_true - z_pred) ** 2))


def compute_r2(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    z_mean = z_true.mean()
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - z_mean) ** 2)
    return float(1 - ss_res / ss_tot)


def beta_confidence_interval(
    X_design: np.ndarray, z_true: np.ndarray, z_pred: np.ndarray, p: int = 5
) -> tuple:
    """
    Compute OLS coefficient standard errors and 1-σ confidence intervals.

    Parameters
    ----------
    X_design : np.ndarray of shape (N, q)
    z_true, z_pred : np.ndarray of shape (N,) or (N, 1)
    p : int
        Number of predictors (excluding intercept), used in the df correction.

    Returns
    -------
    beta : np.ndarray
        OLS coefficients.
    std_errors : np.ndarray
        Standard error per coefficient.
    intervals : np.ndarray of shape (q, 2)
        [β - σ,  β + σ] for each coefficient.
    """
    beta = ols_beta(X_design, z_true)
    N = z_true.size
    sigma2 = (1 / (N - (p - 1))) * np.sum((z_true - z_pred) ** 2)
    cov_beta = np.linalg.inv(X_design.T @ X_design) * sigma2
    std_errors = np.sqrt(np.diag(cov_beta)).reshape(-1, 1)
    intervals = np.c_[beta - std_errors, beta + std_errors]
    return beta, std_errors, intervals


# ---------------------------------------------------------------------------
# Surface plot helper
# ---------------------------------------------------------------------------

def plot_surface(x_grid, y_grid, z_grid,
                 title: str = "", save_path: str = None) -> None:
    """Draw a 3-D surface with a colour bar."""
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(x_grid, y_grid, z_grid, cmap=cm.gnuplot,
                           linewidth=0, antialiased=False)
    ax.set_zlim(-0.10, 1.40)
    ax.zaxis.set_major_locator(LinearLocator(10))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z — Franke Function")
    if title:
        ax.set_title(title)
    fig.colorbar(surf, shrink=0.7, aspect=6).ax.set_title("Level")
    if save_path:
        plt.savefig(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    # Grid resolution
    x_vec = np.arange(0, 1, 0.005)
    y_vec = np.arange(0, 1, 0.005)
    n_grid = x_vec.size        # side length of the square grid

    # --- Generate and visualise the true surface -----------------------------
    x_grid, y_grid, z_grid = make_meshgrid(x_vec, y_vec)
    plot_surface(x_grid, y_grid, z_grid, "Franke Function", "FrankeFunction.png")

    # Flatten to column vectors
    x, y, z, N = flatten_grid(x_grid, y_grid, z_grid)

    # --- OLS fit (degree-5 polynomial) ---------------------------------------
    X_design = design_matrix_poly5(x, y)
    beta = ols_beta(X_design, z)
    z_pred = X_design @ beta

    print("OLS metrics (full data):")
    print(f"  MSE = {compute_mse(z, z_pred):.6f}")
    print(f"  R²  = {compute_r2(z, z_pred):.6f}")

    _, std_errors, ci = beta_confidence_interval(X_design, z, z_pred)
    print(f"  β std. errors:\n{std_errors.T}")

    # Visualise OLS prediction
    plot_surface(x_grid, y_grid, z_pred.reshape(n_grid, n_grid),
                 "OLS Prediction (degree 5)", "FrankeFunction_OLS.png")

    # --- sklearn k-fold cross-validation (degree-5 polynomial) --------------
    noise_sigma = 1.0
    x_kf = np.arange(0, 1, 0.05)
    y_kf = np.arange(0, 1, 0.05)
    x_kf_grid, y_kf_grid = np.meshgrid(x_kf, y_kf)
    z_kf = franke_function(x_kf_grid, y_kf_grid)
    z_kf_noisy = z_kf + 0.01 * np.random.normal(0, noise_sigma, z_kf.shape)

    poly = PolynomialFeatures(degree=5)
    X_kf = poly.fit_transform(np.c_[x_kf_grid.ravel(), y_kf_grid.ravel()])
    beta_kf = np.linalg.inv(X_kf.T @ X_kf) @ X_kf.T @ z_kf_noisy.ravel()
    z_kf_pred = (X_kf @ beta_kf).reshape(20, 20)
    cov_beta_kf = noise_sigma**2 * np.linalg.inv(X_kf.T @ X_kf)

    print("\nNo-resampling baseline (20×20 grid with noise):")
    print(f"  MSE = {mean_squared_error(z_kf_noisy, z_kf_pred):.6f}")
    print(f"  R²  = {r2_score(z_kf_noisy, z_kf_pred):.6f}")

    # sklearn KFold on the 1-D x/y arrays
    xx = np.arange(0, 1, 0.005)
    yy = np.arange(0, 1, 0.005)
    kf = KFold(n_splits=5, shuffle=True)

    mse_folds, r2_folds, var_folds = [], [], []

    for train_idx, test_idx in kf.split(xx):
        x_tr, x_te = xx[train_idx], xx[test_idx]
        y_tr, y_te = yy[train_idx], yy[test_idx]

        X_tr = poly.fit_transform(np.c_[x_tr, y_tr])
        z_tr = franke_function(x_tr, y_tr) + 0.01 * np.random.normal(
            0, noise_sigma, len(x_tr)
        )
        beta_tr = np.linalg.pinv(X_tr.T @ X_tr) @ X_tr.T @ z_tr

        X_te = poly.fit_transform(np.c_[x_te, y_te])
        z_te = franke_function(x_te, y_te)
        z_te_pred = X_te @ beta_tr

        mse_folds.append(mean_squared_error(z_te, z_te_pred))
        r2_folds.append(r2_score(z_te, z_te_pred))
        cov_fold = noise_sigma**2 * np.linalg.pinv(X_tr.T @ X_tr)
        var_folds.append(cov_fold[np.diag_indices(len(cov_fold))])

    mse_cv    = np.mean(mse_folds)
    r2_cv     = np.mean(r2_folds)
    var_cv    = np.mean(var_folds, axis=0)

    print(f"\nk-fold CV (k=5):")
    print(f"  MSE = {mse_cv:.6f}")
    print(f"  R²  = {r2_cv:.6f}")

    # --- Bootstrap resampling ------------------------------------------------
    n_pts = 100
    x_bs = np.linspace(0, 1, n_pts).reshape(-1, 1)
    y_bs = np.linspace(0, 1, n_pts).reshape(-1, 1)
    n_bootstrap = 20

    mse_bs_all = np.zeros(n_bootstrap)
    r2_bs_all  = np.zeros(n_bootstrap)
    var_bs_all = np.zeros((X_kf.shape[1], n_bootstrap))

    for i in range(n_bootstrap):
        x_tr, x_te, y_tr, y_te = train_test_split(x_bs, y_bs, test_size=0.3)

        X_tr_bs = poly.fit_transform(np.c_[x_tr, y_tr])
        z_tr_bs = franke_function(x_tr.ravel(), y_tr.ravel())
        z_tr_bs += np.random.normal(0, noise_sigma, z_tr_bs.shape)

        X_te_bs = poly.fit_transform(np.c_[x_te, y_te])
        z_te_bs = franke_function(x_te.ravel(), y_te.ravel())
        z_te_bs += np.random.normal(0, noise_sigma, z_te_bs.shape)

        beta_bs = np.linalg.pinv(X_tr_bs.T @ X_tr_bs) @ X_tr_bs.T @ z_tr_bs
        z_te_pred_bs = X_te_bs @ beta_bs

        cov_bs = noise_sigma**2 * np.linalg.pinv(X_tr_bs.T @ X_tr_bs)
        var_bs_all[:, i] = cov_bs[np.diag_indices(len(cov_bs))]
        mse_bs_all[i] = mean_squared_error(z_te_bs, z_te_pred_bs)
        r2_bs_all[i]  = r2_score(z_te_bs, z_te_pred_bs)

    mse_bootstrap = np.mean(mse_bs_all)
    r2_bootstrap  = np.mean(r2_bs_all)
    var_bootstrap = np.mean(var_bs_all, axis=1)

    print(f"\nBootstrap (n={n_bootstrap}):")
    print(f"  MSE = {mse_bootstrap:.6f}")
    print(f"  R²  = {r2_bootstrap:.6f}")

    # --- Summary -------------------------------------------------------------
    print("\n=== Validation method comparison ===")
    print(f"{'Method':<22}  {'MSE':>10}  {'R²':>8}")
    print(f"{'No resampling':<22}  {mean_squared_error(z_kf_noisy, z_kf_pred):>10.6f}  "
          f"{r2_score(z_kf_noisy, z_kf_pred):>8.4f}")
    print(f"{'k-fold CV (k=5)':<22}  {mse_cv:>10.6f}  {r2_cv:>8.4f}")
    print(f"{'Bootstrap':<22}  {mse_bootstrap:>10.6f}  {r2_bootstrap:>8.4f}")

    print("\nβ variance — no resampling: ", cov_beta_kf[np.diag_indices(len(cov_beta_kf))])
    print("β variance — k-fold CV:     ", var_cv)
    print("β variance — bootstrap:     ", var_bootstrap)


if __name__ == "__main__":
    main()
