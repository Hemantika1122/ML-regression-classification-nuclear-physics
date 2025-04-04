#!/usr/bin/env python3
"""
AmBe neutron/gamma binary classification using the custom FFNN.

Loads MC_AmBe.df (Monte Carlo simulation), scales features with MinMaxScaler,
and trains both a logistic regression FFNN (no hidden layers) and a two-hidden-
layer FFNN with ReLU activations.  Accuracy curves over training epochs are
plotted for both models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import autograd.numpy as anp
from autograd import grad, elementwise_grad
import math
import sys
import warnings
from copy import copy
from typing import Callable
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.utils import resample
import scikitplot as skplt
from sklearn import metrics

warnings.simplefilter("error")


# ---------------------------------------------------------------------------
# Schedulers
# ---------------------------------------------------------------------------

class Scheduler:
    """Abstract base class for gradient-descent schedulers."""

    def __init__(self, eta: float):
        self.eta = eta

    def update_change(self, gradient):
        raise NotImplementedError

    def reset(self):
        pass


class Constant(Scheduler):
    def __init__(self, eta: float):
        super().__init__(eta)

    def update_change(self, gradient):
        return self.eta * gradient

    def reset(self):
        pass


class Momentum(Scheduler):
    def __init__(self, eta: float, momentum: float):
        super().__init__(eta)
        self.momentum = momentum
        self.change = 0

    def update_change(self, gradient):
        self.change = self.momentum * self.change + self.eta * gradient
        return self.change

    def reset(self):
        pass


class Adagrad(Scheduler):
    def __init__(self, eta: float):
        super().__init__(eta)
        self.G_t = None

    def update_change(self, gradient):
        delta = 1e-8  # avoid division by zero
        if self.G_t is None:
            self.G_t = anp.zeros((gradient.shape[0], gradient.shape[0]))
        self.G_t += gradient @ gradient.T
        G_t_inverse = 1 / (
            delta + anp.sqrt(anp.reshape(anp.diagonal(self.G_t), (self.G_t.shape[0], 1)))
        )
        return self.eta * gradient * G_t_inverse

    def reset(self):
        self.G_t = None


class AdagradMomentum(Scheduler):
    def __init__(self, eta: float, momentum: float):
        super().__init__(eta)
        self.G_t = None
        self.momentum = momentum
        self.change = 0

    def update_change(self, gradient):
        delta = 1e-8  # avoid division by zero
        if self.G_t is None:
            self.G_t = anp.zeros((gradient.shape[0], gradient.shape[0]))
        self.G_t += gradient @ gradient.T
        G_t_inverse = 1 / (
            delta + anp.sqrt(anp.reshape(anp.diagonal(self.G_t), (self.G_t.shape[0], 1)))
        )
        self.change = self.change * self.momentum + self.eta * gradient * G_t_inverse
        return self.change

    def reset(self):
        self.G_t = None


class RMS_prop(Scheduler):
    def __init__(self, eta: float, rho: float):
        super().__init__(eta)
        self.rho = rho
        self.second = 0.0

    def update_change(self, gradient):
        delta = 1e-8  # avoid division by zero
        self.second = self.rho * self.second + (1 - self.rho) * gradient * gradient
        return self.eta * gradient / (anp.sqrt(self.second + delta))

    def reset(self):
        self.second = 0.0


class Adam(Scheduler):
    def __init__(self, eta: float, rho: float, rho2: float):
        super().__init__(eta)
        self.rho = rho
        self.rho2 = rho2
        self.moment = 0
        self.second = 0
        self.n_epochs = 1

    def update_change(self, gradient):
        delta = 1e-8  # avoid division by zero
        self.moment = self.rho * self.moment + (1 - self.rho) * gradient
        self.second = self.rho2 * self.second + (1 - self.rho2) * gradient * gradient
        moment_corrected = self.moment / (1 - self.rho ** self.n_epochs)
        second_corrected = self.second / (1 - self.rho2 ** self.n_epochs)
        return self.eta * moment_corrected / (anp.sqrt(second_corrected + delta))

    def reset(self):
        self.n_epochs += 1
        self.moment = 0
        self.second = 0


# ---------------------------------------------------------------------------
# Cost functions
# ---------------------------------------------------------------------------

def CostOLS(target):
    def func(X):
        return (1.0 / target.shape[0]) * anp.sum((target - X) ** 2)
    return func


def CostLogReg(target):
    def func(X):
        return -(1.0 / target.shape[0]) * anp.sum(
            (target * anp.log(X + 10e-10)) + ((1 - target) * anp.log(1 - X + 10e-10))
        )
    return func


def CostCrossEntropy(target):
    def func(X):
        return -(1.0 / target.size) * anp.sum(target * anp.log(X + 10e-10))
    return func


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def identity(X):
    return X


def sigmoid(X):
    try:
        return 1.0 / (1 + anp.exp(-X))
    except FloatingPointError:
        return anp.where(X > anp.zeros(X.shape), anp.ones(X.shape), anp.zeros(X.shape))


def softmax(X):
    X = X - anp.max(X, axis=-1, keepdims=True)
    delta = 10e-10
    return anp.exp(X) / (anp.sum(anp.exp(X), axis=-1, keepdims=True) + delta)


def RELU(X):
    return anp.where(X > anp.zeros(X.shape), X, anp.zeros(X.shape))


def LRELU(X):
    delta = 10e-4
    return anp.where(X > anp.zeros(X.shape), X, delta * X)


def derivate(func: Callable) -> Callable:
    """Return the derivative of an activation function."""
    if func.__name__ == "RELU":
        def func(X):
            return anp.where(X > 0, 1, 0)
        return func

    elif func.__name__ == "LRELU":
        def func(X):
            delta = 10e-4
            return anp.where(X > 0, 1, delta)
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

    def fit(self, X, t, scheduler, batches=1, epochs=100, lam=0, X_val=None, t_val=None):
        """Train the network using feed-forward and backpropagation."""
        if self.seed is not None:
            anp.random.seed(self.seed)

        val_set = X_val is not None and t_val is not None

        train_errors = anp.full(epochs, anp.nan)
        val_errors = anp.full(epochs, anp.nan)
        train_accs = anp.full(epochs, anp.nan)
        val_accs = anp.full(epochs, anp.nan)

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

    def predict(self, X, *, threshold=0.5):
        """Run the network forward and return predictions."""
        prediction = self._feedforward(X)
        if self.classification:
            return anp.where(prediction > threshold, 1, 0)
        return prediction

    def reset_weights(self):
        """Re-initialise all weight matrices from a standard normal distribution."""
        if self.seed is not None:
            anp.random.seed(self.seed)

        self.weights = list()
        for i in range(len(self.dimensions) - 1):
            weight_array = anp.random.randn(
                self.dimensions[i] + 1, self.dimensions[i + 1]
            )
            weight_array[0, :] = anp.random.randn(self.dimensions[i + 1]) * 0.01
            self.weights.append(weight_array)

    def _feedforward(self, X):
        """Compute activations layer by layer from input to output."""
        self.a_matrices = list()
        self.z_matrices = list()

        if len(X.shape) == 1:
            X = X.reshape((1, X.shape[0]))

        bias = anp.ones((X.shape[0], 1)) * 0.01
        X = anp.hstack([bias, X])

        a = X
        self.a_matrices.append(a)
        self.z_matrices.append(a)

        for i in range(len(self.weights)):
            if i < len(self.weights) - 1:
                z = a @ self.weights[i]
                self.z_matrices.append(z)
                a = self.hidden_func(z)
                bias = anp.ones((a.shape[0], 1)) * 0.01
                a = anp.hstack([bias, a])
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

    def _backpropagate(self, X, t, lam):
        """Update weights by propagating error gradients from output to input."""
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
            gradient_bias = anp.sum(delta_matrix, axis=0).reshape(
                1, delta_matrix.shape[1]
            )
            gradient_weights += self.weights[i][1:, :] * lam

            update_matrix = anp.vstack(
                [
                    self.schedulers_bias[i].update_change(gradient_bias),
                    self.schedulers_weight[i].update_change(gradient_weights),
                ]
            )
            self.weights[i] -= update_matrix

    def _accuracy(self, prediction, target):
        """Fraction of correctly classified samples."""
        assert prediction.size == target.size
        return anp.average(target == prediction)

    def _set_classification(self):
        """Set self.classification based on the chosen cost function."""
        self.classification = self.cost_func.__name__ in (
            "CostLogReg", "CostCrossEntropy"
        )

    def _progress_bar(self, progression, **kwargs):
        """Write a training progress bar to stdout."""
        bar_width = 40
        num_filled = int(progression * bar_width)
        num_empty = bar_width - num_filled
        arrow = ">" if num_filled > 0 else ""
        bar = "[" + "=" * (num_filled - 1) + arrow + "-" * num_empty + "]"
        perc_print = self._format(progression * 100, decimals=5)
        line = f"  {bar} {perc_print}% "

        for key, value in kwargs.items():
            if not anp.isnan(value):
                line += f"| {key}: {self._format(value, decimals=4)} "

        sys.stdout.write("\r" + line)
        sys.stdout.flush()
        return len(line)

    def _format(self, value, decimals=4):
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
# AmBe binary classification
# ---------------------------------------------------------------------------

MC = pd.read_pickle("../Data/MC_AmBe.df")
NFS = pd.read_pickle("../Data/NFS_AmBe.df")

target = MC.Particle.to_numpy().reshape(-1, 1)
X_train, X_val, t_train, t_val = train_test_split(
    MC[["Luminosity", "PSP"]],
    target,
    random_state=2,
    test_size=0.05,
    train_size=0.2,
)

scaler = MinMaxScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_val = scaler.transform(X_val)

# -- Logistic regression (no hidden layers) --
input_nodes = X_train.shape[1]

logistic_regression = FFNN(
    (input_nodes, 1), output_func=sigmoid, cost_func=CostLogReg, seed=2023
)
logistic_regression.reset_weights()

scheduler = Adam(eta=1e-3, rho=0.9, rho2=0.999)
scores = logistic_regression.fit(
    X_train, t_train, scheduler, epochs=500, X_val=X_val, t_val=t_val
)

# -- Two-hidden-layer FFNN --
neural_network = FFNN(
    (input_nodes, 100, 30, 1),
    hidden_func=RELU,
    output_func=sigmoid,
    cost_func=CostLogReg,
    seed=2023,
)
neural_network.reset_weights()

scheduler = Adam(eta=1e-4, rho=0.9, rho2=0.999)
scores = neural_network.fit(
    X_train, t_train, scheduler, batches=10, epochs=300, X_val=X_val, t_val=t_val
)

plt.plot(scores["train_accs"], label="training")
plt.plot(scores["val_accs"], label="validation")
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.legend()
plt.show()
