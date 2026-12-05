"""Small, transparent neural-network engine used by the NeuralLab API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


ACTIVATIONS = {"relu", "sigmoid", "tanh", "linear"}
LOSSES = {"mse", "bce"}


def activation(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        clipped = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    if name == "tanh":
        return np.tanh(z)
    if name == "linear":
        return z
    raise ValueError(f"Unsupported activation: {name}")


def activation_derivative(name: str, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a**2
    if name == "linear":
        return np.ones_like(z)
    raise ValueError(f"Unsupported activation: {name}")


@dataclass
class UpdateRecord:
    before: np.ndarray
    gradient: np.ndarray
    after: np.ndarray


class NeuralNetwork:
    """A fully-connected feedforward network using batch-first public arrays."""

    def __init__(
        self,
        layer_sizes: list[int],
        activations: list[str],
        loss_name: str = "bce",
        seed: int = 7,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("A network needs an input and an output layer")
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("One activation is required for every trainable layer")
        if any(size < 1 for size in layer_sizes):
            raise ValueError("Layer sizes must be positive")
        if any(name not in ACTIVATIONS for name in activations):
            raise ValueError(f"Activations must be one of {sorted(ACTIVATIONS)}")
        if loss_name not in LOSSES:
            raise ValueError(f"Loss must be one of {sorted(LOSSES)}")
        if loss_name == "bce" and activations[-1] != "sigmoid":
            raise ValueError("Binary cross-entropy requires a sigmoid output")
        if loss_name == "mse" and activations[-1] not in {"linear", "sigmoid"}:
            raise ValueError("MSE output must be linear or sigmoid")

        self.layer_sizes = list(layer_sizes)
        self.activations = list(activations)
        self.loss_name = loss_name
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for index, (fan_in, fan_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            name = activations[index]
            scale = np.sqrt(2.0 / fan_in) if name == "relu" else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_out, fan_in)))
            self.biases.append(np.zeros((fan_out, 1), dtype=float))

        self.latest_gradients = [np.zeros_like(weight) for weight in self.weights]
        self.latest_bias_gradients = [np.zeros_like(bias) for bias in self.biases]
        self.last_updates = [
            UpdateRecord(weight.copy(), np.zeros_like(weight), weight.copy())
            for weight in self.weights
        ]
        self.last_bias_updates = [
            UpdateRecord(bias.copy(), np.zeros_like(bias), bias.copy())
            for bias in self.biases
        ]
        self.cache_activations: list[np.ndarray] = []
        self.cache_zs: list[np.ndarray] = []

    def forward(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.layer_sizes[0]:
            raise ValueError(f"Expected {self.layer_sizes[0]} input features, got {X.shape[1]}")
        a = X.T
        activations_cache = [a]
        zs: list[np.ndarray] = []
        for weight, bias, name in zip(self.weights, self.biases, self.activations):
            z = weight @ a + bias
            a = activation(name, z)
            zs.append(z)
            activations_cache.append(a)
        self.cache_activations = activations_cache
        self.cache_zs = zs
        return a.T

    def loss(self, y_true: np.ndarray, y_pred: np.ndarray | None = None) -> float:
        y = np.asarray(y_true, dtype=float)
        if y_pred is None:
            if not self.cache_activations:
                raise RuntimeError("Call forward before evaluating a cached loss")
            y_pred = self.cache_activations[-1].T
        p = np.asarray(y_pred, dtype=float)
        if y.shape != p.shape:
            raise ValueError(f"Target shape {y.shape} does not match prediction shape {p.shape}")
        if self.loss_name == "mse":
            return float(np.mean((p - y) ** 2))
        clipped = np.clip(p, 1e-9, 1.0 - 1e-9)
        return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))

    def backward(self, y_true: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self.cache_activations:
            raise RuntimeError("Call forward before backward")
        y = np.asarray(y_true, dtype=float).T
        output = self.cache_activations[-1]
        if y.shape != output.shape:
            raise ValueError(f"Target shape {y.shape[::-1]} does not match output shape {output.shape[::-1]}")
        batch_size = y.shape[1]
        output_size = y.shape[0]
        if self.loss_name == "bce" and self.activations[-1] == "sigmoid":
            delta = (output - y) / output_size
        else:
            d_loss = 2.0 * (output - y) / output_size if self.loss_name == "mse" else (
                -(y / np.clip(output, 1e-9, 1.0 - 1e-9) - (1.0 - y) / np.clip(1.0 - output, 1e-9, 1.0)) / output_size
            )
            delta = d_loss * activation_derivative(self.activations[-1], self.cache_zs[-1], output)

        gradients_w = [np.zeros_like(weight) for weight in self.weights]
        gradients_b = [np.zeros_like(bias) for bias in self.biases]
        for layer in range(len(self.weights) - 1, -1, -1):
            gradients_w[layer] = (delta @ self.cache_activations[layer].T) / batch_size
            gradients_b[layer] = np.mean(delta, axis=1, keepdims=True)
            if layer > 0:
                previous_a = self.cache_activations[layer]
                delta = (self.weights[layer].T @ delta) * activation_derivative(
                    self.activations[layer - 1], self.cache_zs[layer - 1], previous_a
                )

        self.latest_gradients = [gradient.copy() for gradient in gradients_w]
        self.latest_bias_gradients = [gradient.copy() for gradient in gradients_b]
        return gradients_w, gradients_b

    def apply_gradients(
        self,
        gradients_w: list[np.ndarray],
        gradients_b: list[np.ndarray],
        learning_rate: float,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        for index in range(len(self.weights)):
            before_w = self.weights[index].copy()
            before_b = self.biases[index].copy()
            self.weights[index] -= learning_rate * gradients_w[index]
            self.biases[index] -= learning_rate * gradients_b[index]
            self.last_updates[index] = UpdateRecord(
                before_w, gradients_w[index].copy(), self.weights[index].copy()
            )
            self.last_bias_updates[index] = UpdateRecord(
                before_b, gradients_b[index].copy(), self.biases[index].copy()
            )

    def train_batch(self, X: np.ndarray, y: np.ndarray, learning_rate: float) -> float:
        predictions = self.forward(X)
        loss = self.loss(y, predictions)
        gradients_w, gradients_b = self.backward(y)
        self.apply_gradients(gradients_w, gradients_b, learning_rate)
        return loss

    def snapshot(self, sample_index: int = 0) -> dict[str, Any]:
        if not self.cache_activations:
            raise RuntimeError("Call forward before making a snapshot")
        index = min(max(sample_index, 0), self.cache_activations[0].shape[1] - 1)
        return {
            "layer_sizes": self.layer_sizes,
            "activations": [layer[:, index].tolist() for layer in self.cache_activations],
            "weights": [weight.tolist() for weight in self.weights],
            "biases": [bias[:, 0].tolist() for bias in self.biases],
            "latest_gradients": [gradient.tolist() for gradient in self.latest_gradients],
            "latest_bias_gradients": [gradient[:, 0].tolist() for gradient in self.latest_bias_gradients],
            "updates": [
                {
                    "before": update.before.tolist(),
                    "gradient": update.gradient.tolist(),
                    "after": update.after.tolist(),
                }
                for update in self.last_updates
            ],
            "bias_updates": [
                {
                    "before": update.before[:, 0].tolist(),
                    "gradient": update.gradient[:, 0].tolist(),
                    "after": update.after[:, 0].tolist(),
                }
                for update in self.last_bias_updates
            ],
            "activation_functions": ["input", *self.activations],
            "loss_name": self.loss_name,
        }


def gradient_check(seed: int = 13) -> dict[str, float | bool]:
    """Compare analytical gradients to finite differences on a small BCE network."""
    network = NeuralNetwork([2, 3, 1], ["tanh", "sigmoid"], "bce", seed=seed)
    X = np.array([[0.2, -0.7], [0.4, 0.9], [-0.6, 0.1]], dtype=float)
    y = np.array([[1.0], [0.0], [1.0]], dtype=float)
    network.forward(X)
    analytic_w, analytic_b = network.backward(y)
    epsilon = 1e-5
    numeric: list[np.ndarray] = []
    numeric_b: list[np.ndarray] = []
    for layer, weight in enumerate(network.weights):
        estimate = np.zeros_like(weight)
        for index in np.ndindex(weight.shape):
            original = weight[index]
            weight[index] = original + epsilon
            plus = network.loss(y, network.forward(X))
            weight[index] = original - epsilon
            minus = network.loss(y, network.forward(X))
            weight[index] = original
            estimate[index] = (plus - minus) / (2.0 * epsilon)
        numeric.append(estimate)
        bias_estimate = np.zeros_like(network.biases[layer])
        for index in np.ndindex(network.biases[layer].shape):
            original = network.biases[layer][index]
            network.biases[layer][index] = original + epsilon
            plus = network.loss(y, network.forward(X))
            network.biases[layer][index] = original - epsilon
            minus = network.loss(y, network.forward(X))
            network.biases[layer][index] = original
            bias_estimate[index] = (plus - minus) / (2.0 * epsilon)
        numeric_b.append(bias_estimate)

    analytical_flat = np.concatenate([item.ravel() for item in analytic_w + analytic_b])
    numeric_flat = np.concatenate([item.ravel() for item in numeric + numeric_b])
    numerator = float(np.max(np.abs(analytical_flat - numeric_flat)))
    denominator = max(1e-12, float(np.max(np.abs(analytical_flat) + np.abs(numeric_flat))))
    relative_error = numerator / denominator
    return {"relative_error": relative_error, "passed": relative_error < 1e-6}
