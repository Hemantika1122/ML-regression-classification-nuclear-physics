#!/usr/bin/env python3
"""
AmBe source neutron/gamma discrimination using a custom feed-forward neural
network trained on Monte Carlo simulation data (MC_AmBe.df).

Loads pre-processed MC and NFS datasets, scales features, and fits a logistic
regression FFNN to distinguish neutrons (Particle=1) from gammas (Particle=0).
"""

import math
import sys
import warnings
from copy import copy
from typing import Callable

import autograd.numpy as np
from autograd import grad, elementwise_grad
import pandas
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import resample

warnings.simplefilter("error")


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------

class Scheduler:
    """Abstract base class for gradient-descent schedulers."""

    def __init__(self, eta: float):
        self.eta = eta

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reset(self):
        pass


class Constant(Scheduler):
    """Fixed learning rate; no adaptive behaviour."""

    def __init__(self, eta: float):
        super().__init__(eta)

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        return self.eta * gradient

    def reset(self):
        pass


class Momentum(Scheduler):
    """SGD with momentum."""

    def __init__(self, eta: float, momentum: float):
        super().__init__(eta)
        self.momentum = momentum
        self.change = 0

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        self.change = self.momentum * self.change + self.eta * gradient
        return self.change

    def reset(self):
        pass


class Adagrad(Scheduler):
    """Adaptive Gradient Algorithm."""

    def __init__(self, eta: float):
        super().__init__(eta)
        self.G_t = None

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        delta = 1e-8  # avoid division by zero
        if self.G_t is None:
            self.G_t = np.zeros((gradient.shape[0], gradient.shape[0]))
        self.G_t += gradient @ gradient.T
        G_t_inverse = 1 / (
            delta + np.sqrt(np.reshape(np.diagonal(self.G_t), (self.G_t.shape[0], 1)))
        )
        return self.eta * gradient * G_t_inverse

    def reset(self):
        self.G_t = None


class AdagradMomentum(Scheduler):
    """Adagrad combined with momentum."""

    def __init__(self, eta: float, momentum: float):
        super().__init__(eta)
        self.G_t = None
        self.momentum = momentum
        self.change = 0

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        delta = 1e-8  # avoid division by zero
        if self.G_t is None:
            self.G_t = np.zeros((gradient.shape[0], gradient.shape[0]))
        self.G_t += gradient @ gradient.T
        G_t_inverse = 1 / (
            delta + np.sqrt(np.reshape(np.diagonal(self.G_t), (self.G_t.shape[0], 1)))
        )
        self.change = self.change * self.momentum + self.eta * gradient * G_t_inverse
        return self.change

    def reset(self):
        self.G_t = None


class RMS_prop(Scheduler):
    """Root Mean Square Propagation (RMSProp)."""

    def __init__(self, eta: float, rho: float):
        super().__init__(eta)
        self.rho = rho
        self.second = 0.0

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        delta = 1e-8  # avoid division by zero
        self.second = self.rho * self.second + (1 - self.rho) * gradient * gradient
        return self.eta * gradient / (np.sqrt(self.second + delta))

    def reset(self):
        self.second = 0.0


class Adam(Scheduler):
    """Adaptive Moment Estimation (Adam)."""

    def __init__(self, eta: float, rho: float, rho2: float):
        super().__init__(eta)
        self.rho = rho
        self.rho2 = rho2
        self.moment = 0
        self.second = 0
        self.n_epochs = 1

    def update_change(self, gradient: np.ndarray) -> np.ndarray:
        delta = 1e-8  # avoid division by zero
        self.moment = self.rho * self.moment + (1 - self.rho) * gradient
        self.second = self.rho2 * self.second + (1 - self.rho2) * gradient * gradient
        moment_corrected = self.moment / (1 - self.rho ** self.n_epochs)
        second_corrected = self.second / (1 - self.rho2 ** self.n_epochs)
        return self.eta * moment_corrected / (np.sqrt(second_corrected + delta))

    def reset(self):
        self.n_epochs += 1
        self.moment = 0
        self.second = 0


# ---------------------------------------------------------------------------
# Cost functions
# ---------------------------------------------------------------------------

def CostOLS(target: np.ndarray) -> Callable:
    """Mean squared error cost function."""
    def func(X):
        return (1.0 / target.shape[0]) * np.sum((target - X) ** 2)
    return func


def CostLogReg(target: np.ndarray) -> Callable:
    """Binary cross-entropy cost function."""
    def func(X):
        return -(1.0 / target.shape[0]) * np.sum(
            (target * np.log(X + 10e-10)) + ((1 - target) * np.log(1 - X + 10e-10))
        )
    return func


def CostCrossEntropy(target: np.ndarray) -> Callable:
    """Categorical cross-entropy cost function."""
    def func(X):
        return -(1.0 / target.size) * np.sum(target * np.log(X + 10e-10))
    return func


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def identity(X: np.ndarray) -> np.ndarray:
    """Identity (linear) activation."""
    return X


def sigmoid(X: np.ndarray) -> np.ndarray:
    """Sigmoid activation."""
    try:
        return 1.0 / (1 + np.exp(-X))
    except FloatingPointError:
        return np.where(X > np.zeros(X.shape), np.ones(X.shape), np.zeros(X.shape))


def softmax(X: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    X = X - np.max(X, axis=-1, keepdims=True)
    delta = 10e-10
    return np.exp(X) / (np.sum(np.exp(X), axis=-1, keepdims=True) + delta)


def RELU(X: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation."""
    return np.where(X > np.zeros(X.shape), X, np.zeros(X.shape))


def LRELU(X: np.ndarray) -> np.ndarray:
    """Leaky ReLU activation."""
    delta = 10e-4
    return np.where(X > np.zeros(X.shape), X, delta * X)


def derivate(func: Callable) -> Callable:
    """Return the derivative of an activation function.

    Uses closed-form derivatives for RELU and LRELU; falls back to
    automatic differentiation for everything else.
    """
    if func.__name__ == "RELU":
        def func(X):
            return np.where(X > 0, 1, 0)
        return func

    elif func.__name__ == "LRELU":
        def func(X):
            delta = 10e-4
            return np.where(X > 0, 1, delta)
        return func

    else:
        return elementwise_grad(func)


# ---------------------------------------------------------------------------
# Feed-forward neural network
# ---------------------------------------------------------------------------

class FFNN:
    """Feed-forward neural network for regression and classification.

    Attributes:
        dimensions (tuple[int]): Node counts per layer, from input to output.
        hidden_func (Callable): Activation applied to hidden layers.
        output_func (Callable): Activation applied to the output layer.
        cost_func (Callable): Cost function; also determines classifier vs regressor.
        seed (int | None): Random seed for reproducibility.
    """

    def __init__(
        self,
        dimensions: tuple[int],
        hidden_func: Callable = sigmoid,
        output_func: Callable = lambda x: x,
        cost_func: Callable = CostOLS,
        seed: int = None,
    ):
        self.dimensions = dimensions
        self.hidden_func = hidden_func
        self.output_func = output_func
        self.cost_func = cost_func
        self.seed = seed
        self.weights = list()
        self.schedulers_weight = list()
        self.schedulers_bias = list()
        self.a_matrices = list()
        self.z_matrices = list()
        self.classification = None

        self.reset_weights()
        self._set_classification()

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        scheduler: Scheduler,
        batches: int = 1,
        epochs: int = 100,
        lam: float = 0,
        X_val: np.ndarray = None,
        t_val: np.ndarray = None,
    ) -> dict:
        """Train the network using feed-forward and backpropagation.

        Parameters:
            X: Training design matrix, shape (n, p).
            t: Training targets, shape (n, 1).
            scheduler: Gradient-descent scheduler instance.
            batches: Number of mini-batches per epoch.
            epochs: Number of training epochs.
            lam: L2 regularisation strength.
            X_val: Optional validation design matrix.
            t_val: Optional validation targets.

        Returns:
            scores (dict): Training and validation errors/accuracies per epoch.
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        val_set = X_val is not None and t_val is not None

        train_errors = np.full(epochs, np.nan)
        val_errors = np.full(epochs, np.nan)
        train_accs = np.full(epochs, np.nan)
        val_accs = np.full(epochs, np.nan)

        self.schedulers_weight = list()
        self.schedulers_bias = list()

        batch_size = X.shape[0] // batches
        X, t = resample(X, t)

        cost_function_train = self.cost_func(t)
        if val_set:
            cost_function_val = self.cost_func(t_val)

        for i in range(len(self.weights)):
            self.schedulers_weight.append(copy(scheduler))
            self.schedulers_bias.append(copy(scheduler))

        print(f"{scheduler.__class__.__name__}: Eta={scheduler.eta}, Lambda={lam}")

        try:
            for e in range(epochs):
                for i in range(batches):
                    if i == batches - 1:
                        X_batch = X[i * batch_size:, :]
                        t_batch = t[i * batch_size:, :]
                    else:
                        X_batch = X[i * batch_size: (i + 1) * batch_size, :]
                        t_batch = t[i * batch_size: (i + 1) * batch_size, :]

                    self._feedforward(X_batch)
                    self._backpropagate(X_batch, t_batch, lam)

                for sched in self.schedulers_weight:
                    sched.reset()
                for sched in self.schedulers_bias:
                    sched.reset()

                pred_train = self.predict(X)
                train_errors[e] = cost_function_train(pred_train)

                if val_set:
                    pred_val = self.predict(X_val)
                    val_errors[e] = cost_function_val(pred_val)

                if self.classification:
                    train_accs[e] = self._accuracy(self.predict(X), t)
                    if val_set:
                        val_accs[e] = self._accuracy(pred_val, t_val)

                progression = e / epochs
                print_length = self._progress_bar(
                    progression,
                    train_error=train_errors[e],
                    train_acc=train_accs[e],
                    val_error=val_errors[e],
                    val_acc=val_accs[e],
                )
        except KeyboardInterrupt:
            pass

        sys.stdout.write("\r" + " " * print_length)
        sys.stdout.flush()
        self._progress_bar(
            1,
            train_error=train_errors[e],
            train_acc=train_accs[e],
            val_error=val_errors[e],
            val_acc=val_accs[e],
        )
        sys.stdout.write("")

        scores = {"train_errors": train_errors}
        if val_set:
            scores["val_errors"] = val_errors
        if self.classification:
            scores["train_accs"] = train_accs
            if val_set:
                scores["val_accs"] = val_accs

        return scores

    def predict(self, X: np.ndarray, *, threshold: float = 0.5) -> np.ndarray:
        """Run the network forward and return predictions.

        Parameters:
            X: Design matrix, shape (n, p).
            threshold: Probability threshold for binary classifiers.

        Returns:
            Predicted values — 0/1 for classifiers, floats for regressors.
        """
        prediction = self._feedforward(X)
        if self.classification:
            return np.where(prediction > threshold, 1, 0)
        return prediction

    def reset_weights(self):
        """Re-initialise all weight matrices from a standard normal distribution."""
        if self.seed is not None:
            np.random.seed(self.seed)

        self.weights = list()
        for i in range(len(self.dimensions) - 1):
            weight_array = np.random.randn(
                self.dimensions[i] + 1, self.dimensions[i + 1]
            )
            weight_array[0, :] = np.random.randn(self.dimensions[i + 1]) * 0.01
            self.weights.append(weight_array)

    def _feedforward(self, X: np.ndarray) -> np.ndarray:
        """Compute activations layer by layer from input to output.

        Parameters:
            X: Input matrix, shape (n, p).

        Returns:
            Output activations a^L, shape (n, output_nodes).
        """
        self.a_matrices = list()
        self.z_matrices = list()

        if len(X.shape) == 1:
            X = X.reshape((1, X.shape[0]))

        # Prepend a bias column initialised to 0.01
        bias = np.ones((X.shape[0], 1)) * 0.01
        X = np.hstack([bias, X])

        a = X
        self.a_matrices.append(a)
        self.z_matrices.append(a)

        for i in range(len(self.weights)):
            if i < len(self.weights) - 1:
                z = a @ self.weights[i]
                self.z_matrices.append(z)
                a = self.hidden_func(z)
                bias = np.ones((a.shape[0], 1)) * 0.01
                a = np.hstack([bias, a])
                self.a_matrices.append(a)
            else:
                try:
                    z = a @ self.weights[i]
                    a = self.output_func(z)
                    self.a_matrices.append(a)
                    self.z_matrices.append(z)
                except Exception as OverflowError:
                    print(
                        "OverflowError in _feedforward(). "
                        "Consider lowering the learning rate or scaling the input."
                    )

        return a

    def _backpropagate(self, X: np.ndarray, t: np.ndarray, lam: float):
        """Update weights by propagating error gradients from output to input.

        Parameters:
            X: Input batch, shape (n, p).
            t: Target batch, shape (n, output_nodes).
            lam: L2 regularisation coefficient.
        """
        out_derivative = derivate(self.output_func)
        hidden_derivative = derivate(self.hidden_func)

        for i in range(len(self.weights) - 1, -1, -1):
            if i == len(self.weights) - 1:
                if self.output_func.__name__ == "softmax":
                    delta_matrix = self.a_matrices[i + 1] - t
                else:
                    cost_func_derivative = grad(self.cost_func(t))
                    delta_matrix = out_derivative(
                        self.z_matrices[i + 1]
                    ) * cost_func_derivative(self.a_matrices[i + 1])
            else:
                delta_matrix = (
                    self.weights[i + 1][1:, :] @ delta_matrix.T
                ).T * hidden_derivative(self.z_matrices[i + 1])

            gradient_weights = self.a_matrices[i][:, 1:].T @ delta_matrix
            gradient_bias = np.sum(delta_matrix, axis=0).reshape(
                1, delta_matrix.shape[1]
            )
            gradient_weights += self.weights[i][1:, :] * lam

            update_matrix = np.vstack(
                [
                    self.schedulers_bias[i].update_change(gradient_bias),
                    self.schedulers_weight[i].update_change(gradient_weights),
                ]
            )
            self.weights[i] -= update_matrix

    def _accuracy(self, prediction: np.ndarray, target: np.ndarray) -> float:
        """Fraction of correctly classified samples."""
        assert prediction.size == target.size
        return np.average(target == prediction)

    def _set_classification(self):
        """Set self.classification based on the chosen cost function."""
        self.classification = self.cost_func.__name__ in (
            "CostLogReg", "CostCrossEntropy"
        )

    def _progress_bar(self, progression: float, **kwargs) -> int:
        """Write a training progress bar to stdout."""
        bar_width = 40
        num_filled = int(progression * bar_width)
        num_empty = bar_width - num_filled
        arrow = ">" if num_filled > 0 else ""
        bar = "[" + "=" * (num_filled - 1) + arrow + "-" * num_empty + "]"
        perc_print = self._format(progression * 100, decimals=5)
        line = f"  {bar} {perc_print}% "

        for key, value in kwargs.items():
            if not np.isnan(value):
                line += f"| {key}: {self._format(value, decimals=4)} "

        sys.stdout.write("\r" + line)
        sys.stdout.flush()
        return len(line)

    def _format(self, value: float, decimals: int = 4) -> str:
        """Format a float for compact display in the progress bar."""
        if value > 0:
            v = value
        elif value < 0:
            v = -10 * value
        else:
            v = 1
        n = 1 + math.floor(math.log10(v))
        if n >= decimals - 1:
            return str(round(value))
        return f"{value:.{decimals - n - 1}f}"


# ---------------------------------------------------------------------------
# AmBe classification
# ---------------------------------------------------------------------------

MC = pandas.read_pickle("../Data/MC_AmBe.df")
NFS = pandas.read_pickle("../Data/NFS_AmBe.df")

X_train, X_test, Y_train, Y_test = train_test_split(
    MC[["Luminosity", "PSP"]],
    MC.Particle,
    random_state=2,
    test_size=0.1,
    train_size=0.3,
)

scaler = MinMaxScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

input_nodes = X_train.shape[1]
output_nodes = 1

logistic_regression = FFNN(
    (input_nodes, output_nodes),
    output_func=sigmoid,
    cost_func=CostLogReg,
    seed=20000609,
)
logistic_regression.reset_weights()

scheduler = Adam(eta=1e-3, rho=0.9, rho2=0.999)
scores = logistic_regression.fit(
    X_train, Y_train, scheduler, epochs=500, X_val=X_test, t_val=Y_test
)
