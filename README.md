# ML Regression & Classification for Nuclear Physics

End-to-end machine learning applied to real experimental nuclear physics data from the **AmBe (Americium-Beryllium) neutron source** and the **NFS (Neutron For Science) facility at GANIL**. The repository is structured into two projects — the first building a rigorous regression and optimisation foundation from scratch, the second applying and benchmarking classification algorithms on neutron/gamma pulse shape discrimination (PSD).

---

## Project 1 — Regression, Optimisation & Statistical Learning

> *From gradient descent fundamentals to bias-variance analysis on real detector data.*

### Goals
- Implement and benchmark regression methods **from scratch** (no high-level solver calls)
- Understand the interplay between model complexity, regularisation, and generalisation
- Apply statistical learning tools (cross-validation, bootstrap) to quantify uncertainty
- Perform exploratory analysis and curve fitting on real NFS and AmBe experimental datasets

### Methods implemented

| Method | Details |
|---|---|
| OLS Linear Regression | Normal equation + gradient descent |
| Ridge Regression | L2 regularisation, λ grid search |
| Lasso Regression | L1 regularisation via scikit-learn coordinate descent |
| Batch Gradient Descent | Manual implementation with tunable learning rate |
| Stochastic Gradient Descent | Mini-batch SGD with shuffling |
| Momentum GD | Exponential moving average of gradients |
| k-Fold Cross-Validation | MSE estimation as a function of polynomial degree |
| Bootstrap Resampling | Bias-variance decomposition |

### Benchmark surface — Franke Function
All regression methods are first validated on the **Franke function**, a standard 2D benchmark surface in numerical analysis, allowing clean comparison of MSE, bias, and variance across methods and polynomial degrees.

### Real data analysis
- **NFS data (`nfs_eda.py`)** — Exploratory analysis of neutron beam measurements: distribution inspection, feature correlation, and data quality assessment before modelling.
- **AmBe Gaussian fit (`ambe_gaussian_fit.py`)** — Least-squares fitting of a Gaussian + complementary error function model to the AmBe energy spectrum to extract peak position and resolution parameters.
- **AmBe PSD pipeline (`ambe_psd_pipeline.py`)** — Full pulse shape discrimination pipeline: signal processing, feature extraction (Luminosity, PSP), and preparation of labelled neutron/gamma datasets consumed by Project 2.

### Key results
- Demonstrated that Ridge and Lasso regularisation reduce test MSE significantly vs plain OLS at high polynomial degrees, consistent with bias-variance theory.
- Bootstrap decomposition confirmed that model variance dominates at degree ≥ 6 on the Franke function.
- Gaussian fit to the AmBe spectrum yielded sub-percent relative uncertainty on peak position using the `uncertainties` package.

---

## Project 2 — Neural Network & Classifier Benchmarking for Neutron/Gamma Discrimination

> *Custom FFNN built from scratch, benchmarked against KNN, Decision Trees, and AutoML on real detector physics data.*

### Goals
- Build a **Feed-Forward Neural Network entirely from scratch** in NumPy (no PyTorch/Keras for the core model)
- Support arbitrary depth, activation functions, cost functions, and optimisation schedulers
- Apply the FFNN and competing classifiers to the physically meaningful task of **neutron/gamma particle discrimination**
- Validate on real NFS experimental data after training on Monte Carlo simulation

### FFNN architecture (`neural_network.py`)

Built without any deep learning framework. Every component is hand-implemented:

**Optimisation schedulers**

| Scheduler | Key feature |
|---|---|
| Constant | Fixed learning rate η |
| Momentum | Exponential smoothing of gradient history |
| Adagrad | Per-parameter adaptive learning rate |
| AdagradMomentum | Adagrad + momentum combined |
| RMSprop | Leaky gradient squared average |
| Adam | First + second moment estimates with bias correction |

**Activation functions:** `sigmoid`, `ReLU`, `Leaky ReLU`, `softmax`, `identity`

**Cost functions:** OLS (regression), Binary Cross-Entropy / Logistic (binary classification), Categorical Cross-Entropy (multiclass)

**Backpropagation:** Reverse-mode automatic differentiation via `autograd`, supporting both binary and softmax output layers.

The network supports **regression**, **binary classification**, and **multiclass classification** through the same unified interface — demonstrated on the Franke function, Wisconsin Breast Cancer, and MNIST digits respectively.

### AmBe neutron/gamma discrimination pipeline

**Data generation (`ambe_mc_generation.py`)**
Reads raw ROOT detector files, fits energy-dependent double-Gaussian PSP distributions per luminosity slice, and samples a synthetic Monte Carlo dataset (`MC_AmBe.df`) that reproduces the measured neutron and gamma distributions — enabling large-scale classifier training without access to proprietary raw data.

**Classification experiments**

| Script | Classifier | Notes |
|---|---|---|
| `ambe_logistic.py` | Logistic regression (FFNN, 0 hidden layers) | Baseline |
| `ambe_nn_binary.py` | FFNN — 2 hidden layers, ReLU + sigmoid | Accuracy curves over epochs |
| `ambe_nn_classification.py` | FFNN trained on MC, tested on real NFS data | Simulation → real data transfer |
| `ambe_nn_mc.py` | FFNN on MC-only data | Ablation: MC-only performance |
| `ambe_knn.py` | K-Nearest Neighbours | k sweep 1–101 |
| `ambe_radius_neighbors.py` | Radius Neighbours | Radius sweep 0.1–0.95 |
| `ambe_decision_tree.py` | Decision Tree | Grid search: depth, min_samples |
| `ambe_autosklearn.py` | AutoSklearn (4h budget) | Full dataset |
| `ambe_autosklearn_reduced.py` | AutoSklearn (8h budget) | Reduced dataset |
| `ambe_comparison.py` | All classifiers side-by-side | Accuracy + F1 summary |

**Real data fitting (`ambe_nn_realdata.py`, `ambe_fitting.py`)**
Fits a double-Gaussian separation boundary on both MC and real NFS datasets, then trains a Keras regression network on the boundary curve — bridging simulation-derived features to actual detector signals.

### Generalisation to financial data
**`credit_card_nn.py`** applies the same neural network methodology to the **UCI credit card default dataset**, demonstrating that the classification pipeline is domain-agnostic. A three-layer Keras network is benchmarked against logistic regression at multiple regularisation strengths, evaluated with cumulative gain curves and area ratio metrics.

---

## Repository structure

```
├── Project1/
│   ├── franke_surface_plot.py              # Franke function 3D visualisation
│   ├── gradient_descent_linear_regression.py
│   ├── sgd_linear_regression.py
│   ├── gradient_descent_momentum_demo.py
│   ├── gd_sgd_comparison_franke.py
│   ├── franke_ols_lasso_ridge_regression.py
│   ├── franke_ols_lasso_crossval.py
│   ├── franke_ols_bias_crossval_bootstrap.py
│   ├── nfs_eda.py
│   ├── ambe_gaussian_fit.py
│   └── ambe_psd_pipeline.py
│
├── Project2/
│   ├── neural_network.py                   # FFNN from scratch (core library)
│   ├── ambe_mc_generation.py               # Monte Carlo dataset generation
│   ├── ambe_logistic.py
│   ├── ambe_nn_binary.py
│   ├── ambe_nn_classification.py
│   ├── ambe_nn_mc.py
│   ├── ambe_nn_realdata.py
│   ├── ambe_knn.py
│   ├── ambe_radius_neighbors.py
│   ├── ambe_decision_tree.py
│   ├── ambe_autosklearn.py
│   ├── ambe_autosklearn_reduced.py
│   ├── ambe_fitting.py
│   ├── credit_card_nn.py
│   └── ambe_comparison.py
│
└── Data/
    ├── NFS_AmBe.csv                        # Real NFS experimental measurements
    ├── NFS_acc.csv / NFS_acc.txt           # NFS acceptance data
    └── default_of_credit_card_clients.xls  # UCI credit card dataset
```

---

## Tech stack

`numpy` · `autograd` · `scikit-learn` · `keras` · `uproot` · `pandas` · `scipy` · `matplotlib` · `uncertainties` · `auto-sklearn`

---

## Key skills demonstrated

- Implementing backpropagation and gradient-based optimisers **from mathematical first principles**
- Applying ML to **real experimental physics data** with non-trivial signal/background separation
- Bridging **simulation to real data** (MC → NFS transfer)
- Rigorous model evaluation: cross-validation, bootstrap, confusion matrix, F1, cumulative gain
- Automated machine learning (AutoSklearn) and comparison against hand-tuned baselines
- Domain-agnostic pipeline design validated on both physics and financial datasets
