"""A small feedforward network built only with NumPy.

This implementation is intentionally independent of PyTorch and exists for
educational purposes. It demonstrates forward propagation, backpropagation,
and stochastic gradient descent from first principles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Task = Literal["classification", "regression"]
ActivationName = Literal["relu", "sigmoid", "tanh"]


def _activation(name: ActivationName, x: FloatArray, *, derivative: bool = False) -> FloatArray:
    if name == "relu":
        if derivative:
            return (x > 0).astype(np.float64)
        return np.maximum(0.0, x)
    if name == "sigmoid":
        if derivative:
            s = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
            return s * (1.0 - s)
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
    if name == "tanh":
        if derivative:
            return 1.0 - np.tanh(x) ** 2
        return np.tanh(x)
    raise ValueError(f"unsupported activation: {name}")


def _softmax(x: FloatArray) -> FloatArray:
    shifted = x - np.max(x, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _softmax_cross_entropy_grad(probs: FloatArray, y: FloatArray) -> FloatArray:
    batch = y.shape[0]
    grad = probs.copy()
    grad[np.arange(batch), y.astype(np.int64)] -= 1.0
    return grad / batch


@dataclass(slots=True)
class Layer:
    weights: FloatArray
    biases: FloatArray

    def params(self) -> tuple[FloatArray, FloatArray]:
        return self.weights, self.biases


@dataclass(slots=True)
class NumPyFeedForwardNetwork:
    """Educational NumPy network with one hidden-stack of identical activations."""

    layers: list[Layer]
    activation: ActivationName
    task: Task
    output_activation: Literal["softmax", "sigmoid", "none"] = "none"
    learning_rate: float = 1e-3

    @classmethod
    def build(
        cls,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        output_dim: int,
        *,
        activation: ActivationName = "relu",
        task: Task = "classification",
        output_activation: Literal["softmax", "sigmoid", "none"] | None = None,
        seed: int = 42,
        learning_rate: float = 1e-3,
    ) -> NumPyFeedForwardNetwork:
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive")
        if any(width <= 0 for width in hidden_dims):
            raise ValueError("hidden layer widths must be positive")
        if output_activation is None:
            output_activation = "softmax" if task == "classification" else "none"
        if task == "regression" and output_activation != "none":
            raise ValueError("regression uses a linear output activation")
        rng = np.random.default_rng(seed)
        layers: list[Layer] = []
        previous = input_dim
        for width in hidden_dims:
            scale = np.sqrt(2.0 / previous)
            weights = rng.normal(0.0, scale, size=(previous, width))
            biases = np.zeros(width, dtype=np.float64)
            layers.append(Layer(weights, biases))
            previous = width
        scale = np.sqrt(1.0 / previous)
        weights = rng.normal(0.0, scale, size=(previous, output_dim))
        biases = np.zeros(output_dim, dtype=np.float64)
        layers.append(Layer(weights, biases))
        return cls(
            layers=layers,
            activation=activation,
            task=task,
            output_activation=output_activation,
            learning_rate=learning_rate,
        )

    def _forward(self, x: FloatArray) -> tuple[list[FloatArray], list[FloatArray]]:
        activations = [x]
        pre_activations: list[FloatArray] = []
        current = x
        for index, layer in enumerate(self.layers):
            pre = current @ layer.weights + layer.biases
            pre_activations.append(pre)
            is_output = index == len(self.layers) - 1
            if is_output:
                if self.output_activation == "softmax":
                    current = _softmax(pre)
                elif self.output_activation == "sigmoid":
                    current = _activation("sigmoid", pre)
                else:
                    current = pre
            else:
                current = _activation(self.activation, pre)
            activations.append(current)
        return activations, pre_activations

    def predict(self, x: FloatArray) -> FloatArray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        activations, _ = self._forward(x)
        outputs = activations[-1]
        if self.task == "classification":
            if outputs.shape[1] == 1:
                return (outputs >= 0.5).astype(np.float64).ravel()
            return outputs.argmax(axis=1).astype(np.float64)
        return outputs.ravel()

    def _loss_grad(self, outputs: FloatArray, y: FloatArray) -> FloatArray:
        if self.task == "classification":
            if outputs.shape[1] == 1:
                return (outputs - y.reshape(-1, 1)) / y.shape[0]
            return _softmax_cross_entropy_grad(outputs, y)
        return 2.0 * (outputs - y.reshape(-1, outputs.shape[1])) / y.shape[0]

    def fit_step(self, x: FloatArray, y: FloatArray) -> float:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 1:
            raise ValueError("x must be 2D and y must be 1D")
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must contain the same number of samples")
        activations, pre_activations = self._forward(x)
        outputs = activations[-1]
        if self.task == "classification" and outputs.shape[1] == 1:
            loss = float(np.mean((outputs.ravel() - y) ** 2))
        elif self.task == "classification":
            eps = 1e-12
            probs = np.clip(outputs[np.arange(x.shape[0]), y.astype(np.int64)], eps, 1.0)
            loss = float(-np.mean(np.log(probs)))
        else:
            loss = float(np.mean((outputs - y.reshape(-1, 1)) ** 2))
        grad = self._loss_grad(outputs, y)
        for index in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[index]
            activation_in = activations[index]
            weight_grad = activation_in.T @ grad
            bias_grad = np.sum(grad, axis=0)
            layer.weights -= self.learning_rate * weight_grad
            layer.biases -= self.learning_rate * bias_grad
            if index > 0:
                pre = pre_activations[index - 1]
                grad = (grad @ layer.weights.T) * _activation(self.activation, pre, derivative=True)
        return loss

    def fit(
        self,
        x: FloatArray,
        y: FloatArray,
        *,
        epochs: int = 100,
        batch_size: int = 32,
        seed: int | None = None,
    ) -> list[float]:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rng = np.random.default_rng(seed if seed is not None else 0)
        losses: list[float] = []
        sample_count = x.shape[0]
        for epoch in range(epochs):
            order = rng.permutation(sample_count)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, sample_count, batch_size):
                batch_idx = order[start : start + batch_size]
                epoch_loss += self.fit_step(x[batch_idx], y[batch_idx])
                batches += 1
            losses.append(epoch_loss / max(batches, 1))
        return losses
