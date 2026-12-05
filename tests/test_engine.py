import numpy as np

from backend.datasets import make_dataset
from backend.engine import NeuralNetwork, gradient_check


def test_gradient_check_is_tight():
    result = gradient_check()
    assert result["passed"] is True
    assert result["relative_error"] < 1e-6


def test_xor_learning():
    X, y, _ = make_dataset("xor", seed=7)
    network = NeuralNetwork([2, 4, 4, 1], ["tanh", "tanh", "sigmoid"], "bce", seed=7)
    initial = network.loss(y, network.forward(X))
    for _ in range(2500):
        network.train_batch(X, y, learning_rate=1.0)
    final = network.loss(y, network.forward(X))
    predictions = (network.forward(X) > 0.5).astype(int)
    assert final < initial * 0.1
    assert np.array_equal(predictions, y.astype(int))


def test_loss_reduces_on_controlled_dataset():
    X, y, _ = make_dataset("or", seed=7)
    network = NeuralNetwork([2, 3, 1], ["tanh", "sigmoid"], "bce", seed=2)
    initial = network.loss(y, network.forward(X))
    for _ in range(100):
        network.train_batch(X, y, learning_rate=0.7)
    final = network.loss(y, network.forward(X))
    assert final < initial


def test_linear_regression_learning():
    X, y, _ = make_dataset("linear", seed=7)
    network = NeuralNetwork([1, 1], ["linear"], "mse", seed=11)
    initial = network.loss(y, network.forward(X))
    for _ in range(350):
        network.train_batch(X, y, learning_rate=0.08)
    final = network.loss(y, network.forward(X))
    assert final < initial * 0.05
    prediction = network.forward(np.array([[0.8]]))[0, 0]
    assert abs(prediction - 1.3) < 0.18
