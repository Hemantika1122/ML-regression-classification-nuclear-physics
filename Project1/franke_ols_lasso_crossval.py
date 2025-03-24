"""
OLS and Lasso regression on the Franke function with k-fold cross-validation.

Fits a degree-5 polynomial model to Franke function data using OLS (manual
implementation) and Lasso (scikit-learn), comparing performance across a
range of regularisation strengths via k-fold cross-validation.
"""

from matplotlib import cm
from matplotlib.ticker import FormatStrFormatter, LinearLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection
import matplotlib.pyplot as plt
import numpy as np
from sklearn import linear_model
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import PolynomialFeatures


# ---------------------------------------------------------------------------
# Franke function
# ---------------------------------------------------------------------------

def franke_function(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Evaluate the Franke function on a grid or arrays."""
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
    """Flatten 2-D mesh arrays to (n,1) column vectors."""
    x = x_grid.reshape(-1, 1)
    y = y_grid.reshape(-1, 1)
    z = z_grid.reshape(-1, 1)
    return x, y, z, x.shape[0]


# ---------------------------------------------------------------------------
# Design matrix and OLS
# ---------------------------------------------------------------------------

def design_matrix_poly5(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Degree-5 polynomial design matrix — 21 columns."""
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


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_mse(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """Mean squared error."""
    return float(np.mean((z_true - z_pred) ** 2))


def compute_r2(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    """R² score."""
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - z_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def beta_confidence_interval(
    X_design: np.ndarray, z_true: np.ndarray, z_pred: np.ndarray, p: int = 5
) -> tuple:
    """OLS coefficient standard errors and 1-σ intervals."""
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
# k-fold cross-validation (OLS, manual)
# ---------------------------------------------------------------------------

def k_fold_ols(x: np.ndarray, y: np.ndarray, z: np.ndarray,
               k: int = 5) -> tuple:
    """
    Manual k-fold cross-validation for OLS regression.

    Parameters
    ----------
    x, y, z : np.ndarray of shape (n, 1)
        Flattened coordinate and target arrays.
    k : int
        Number of folds.

    Returns
    -------
    mean_mse, mean_r2, mean_variance : float
    """
    data = np.concatenate([x, y, z], axis=1)
    data_xy = data[:, :2]
    data_z  = data[:, 2]

    # Hold out 25 % as a fixed validation set for bias estimation
    xy_tr, xy_val, z_tr_full, z_val = train_test_split(
        data_xy, data_z, test_size=0.25
    )
    X_val = design_matrix_poly5(xy_val[:, 0], xy_val[:, 1])

    np.random.shuffle(xy_tr)
    folds_xy = np.array_split(xy_tr, k)
    folds_z  = np.array_split(z_tr_full[:len(xy_tr)], k)

    mse_total, r2_total, var_total = 0.0, 0.0, 0.0

    for i in range(k):
        train_xy = np.concatenate([folds_xy[j] for j in range(k) if j != i])
        train_z  = np.concatenate([folds_z[j]  for j in range(k) if j != i])
        test_xy  = folds_xy[i]
        test_z   = folds_z[i]

        X_tr  = design_matrix_poly5(train_xy[:, 0], train_xy[:, 1])
        X_te  = design_matrix_poly5(test_xy[:, 0],  test_xy[:, 1])
        beta  = ols_beta(X_tr, train_z)

        z_pred_te  = X_te @ beta
        z_pred_val = X_val @ beta

        mse_total += compute_mse(test_z, z_pred_te)
        r2_total  += compute_r2(test_z, z_pred_te)
        var_total += np.var(z_pred_val)

    return mse_total / k, r2_total / k, var_total / k


# ---------------------------------------------------------------------------
# k-fold cross-validation (Lasso, sklearn)
# ---------------------------------------------------------------------------

def k_fold_lasso(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                 k: int, alpha: float) -> tuple:
    """
    k-fold cross-validation for Lasso regression.

    Parameters
    ----------
    x, y, z : np.ndarray of shape (n, 1)
    k : int
        Number of folds.
    alpha : float
        Lasso regularisation strength.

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

        lasso = linear_model.Lasso(alpha=alpha, max_iter=10_000)
        lasso.fit(X_tr, train[:, 2])
        z_pred = lasso.predict(X_te)

        n_te = len(test[:, 2])
        mse_total += (1 / n_te) * np.sum((test[:, 2] - z_pred) ** 2)
        z_mean = test[:, 2].mean()
        r2_total += 1 - (np.sum(test[:, 2] - z_pred)**2 /
                         np.sum((test[:, 2] - z_mean)**2))

    return mse_total / k, r2_total / k


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    x_vec = np.arange(0, 1, 0.005)
    y_vec = np.arange(0, 1, 0.005)
    n_grid = x_vec.size

    # --- True surface --------------------------------------------------------
    x_grid, y_grid, z_grid = make_meshgrid(x_vec, y_vec)
    plot_surface(x_grid, y_grid, z_grid, "Franke Function", "FrankeFunction.png")

    x, y, z, N = flatten_grid(x_grid, y_grid, z_grid)

    # --- OLS -----------------------------------------------------------------
    X_design = design_matrix_poly5(x, y)
    beta_ols  = ols_beta(X_design, z)
    z_pred_ols = X_design @ beta_ols

    print("OLS metrics:")
    print(f"  MSE = {compute_mse(z, z_pred_ols):.6f}")
    print(f"  R²  = {compute_r2(z, z_pred_ols):.6f}")

    plot_surface(x_grid, y_grid, z_pred_ols.reshape(n_grid, n_grid),
                 "OLS Prediction (degree 5)", "FrankeFunction_OLS.png")

    _, std_errors, ci = beta_confidence_interval(X_design, z, z_pred_ols)
    print(f"  β std. errors (first 5): {std_errors[:5].ravel()}")

    # OLS k-fold CV
    mse_cv, r2_cv, var_cv = k_fold_ols(x, y, z, k=3)
    print(f"\nOLS k-fold CV (k=3):  MSE={mse_cv:.6f}  R²={r2_cv:.6f}  var={var_cv:.6f}")

    # --- Lasso baseline (no resampling) --------------------------------------
    x_ls = np.arange(0, 1, 0.05)
    y_ls = np.arange(0, 1, 0.05)
    x_ls_grid, y_ls_grid = np.meshgrid(x_ls, y_ls)
    z_ls = franke_function(x_ls_grid, y_ls_grid)
    z_ls_noisy = z_ls + 0.01 * np.random.normal(0, 1, z_ls.shape)

    poly5 = PolynomialFeatures(degree=5)
    X_ls  = poly5.fit_transform(np.c_[x_ls_grid.ravel(), y_ls_grid.ravel()])

    lasso_base = Lasso(alpha=1e-5, max_iter=10_000)
    lasso_base.fit(X_ls, z_ls_noisy.ravel())
    z_lasso_pred = lasso_base.predict(X_ls)

    print(f"\nLasso (α=1e-5, no resampling):")
    print(f"  MSE = {mean_squared_error(z_ls_noisy.ravel(), z_lasso_pred):.6f}")
    print(f"  R²  = {r2_score(z_ls_noisy.ravel(), z_lasso_pred):.6f}")

    plot_surface(x_ls_grid, y_ls_grid,
                 z_lasso_pred.reshape(20, 20),
                 "Lasso Prediction (α=1e-5)", "FrankeFunction_Lasso.png")

    # Lasso k-fold CV sweep over alpha
    mse_cv_lasso, r2_cv_lasso = k_fold_lasso(x, y, z, k=4, alpha=1e-5)
    print(f"\nLasso k-fold CV (k=4, α=1e-5):  MSE={mse_cv_lasso:.6f}  R²={r2_cv_lasso:.6f}")

    # --- Lasso sklearn cross-val over alpha range ----------------------------
    x_rand, y_rand = (a.reshape(-1, 1)
                      for a in np.meshgrid(*np.random.rand(2, 100)))
    X_rand = PolynomialFeatures(degree=5, include_bias=False).fit_transform(
        np.c_[x_rand, y_rand]
    )
    z_rand = franke_function(x_rand, y_rand, noise=0.01) if False else (
        franke_function(x_rand.ravel(), y_rand.ravel()) +
        0.01 * np.random.randn(len(x_rand))
    )

    alphas = np.logspace(-8, 2, 50)
    r2_scores, mse_scores = [], []

    for alpha in alphas:
        model = Lasso(alpha=alpha, max_iter=10_000)
        r2_scores.append(np.mean(cross_val_score(model, X_rand, z_rand, cv=5, scoring="r2")))
        mse_scores.append(np.mean(cross_val_score(
            model, X_rand, z_rand, cv=5, scoring="neg_mean_squared_error"
        )))

    print(f"\nLasso CV sweep — best R²:  {max(r2_scores):.4f}")
    print(f"Lasso CV sweep — best MSE: {min(np.abs(mse_scores)):.6f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.semilogx(alphas, r2_scores)
    ax1.set_xlabel("α"); ax1.set_ylabel("R²"); ax1.set_title("Lasso CV — R² vs α")
    ax2.semilogx(alphas, np.abs(mse_scores))
    ax2.set_xlabel("α"); ax2.set_ylabel("MSE"); ax2.set_title("Lasso CV — MSE vs α")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
