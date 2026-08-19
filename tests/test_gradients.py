"""Numerical gradient checking.

This is the standard way to verify a hand-written backprop implementation:
perturb each parameter by +-eps, measure the change in loss, and compare
that finite-difference estimate against the analytic gradient produced by
backward(). If they agree to ~1e-6, backprop is almost certainly correct.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backprop import Dense, NeuralNetwork, ReLU, Tanh, Softmax, MSELoss, CrossEntropyLoss


def numerical_gradient(net, x, y, eps=1e-5):
    grads = []
    for param, _ in net.flat_params():
        grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + eps
            loss_plus = net.loss.forward(net.forward(x), y)

            param[idx] = orig - eps
            loss_minus = net.loss.forward(net.forward(x), y)

            param[idx] = orig
            grad[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
        grads.append(grad)
    return grads


def analytic_gradient(net, x, y):
    pred = net.forward(x)
    net.loss.forward(pred, y)
    net.backward()
    return [grad.copy() for _, grad in net.flat_params()]


def check(net, x, y, name):
    num_grads = numerical_gradient(net, x, y)
    ana_grads = analytic_gradient(net, x, y)
    max_err = 0.0
    for ng, ag in zip(num_grads, ana_grads):
        denom = np.maximum(1e-8, np.abs(ng) + np.abs(ag))
        rel_err = np.max(np.abs(ng - ag) / denom)
        max_err = max(max_err, rel_err)
    status = "OK" if max_err < 1e-4 else "FAIL"
    print(f"[{status}] {name}: max relative error = {max_err:.3e}")
    assert max_err < 1e-4, f"{name} gradient check failed (err={max_err:.3e})"


def test_mse_relu_network():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4))
    y = rng.normal(size=(5, 3))
    net = NeuralNetwork(
        [Dense(4, 6, seed=1), ReLU(), Dense(6, 3, seed=2)],
        MSELoss(),
    )
    check(net, x, y, "MSE + ReLU network")


def test_mse_tanh_network():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 3))
    y = rng.normal(size=(4, 2))
    net = NeuralNetwork(
        [Dense(3, 5, seed=3), Tanh(), Dense(5, 2, seed=4), Tanh()],
        MSELoss(),
    )
    check(net, x, y, "MSE + Tanh network")


def test_cross_entropy_network():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(6, 4))
    labels = rng.integers(0, 3, size=6)
    y = np.eye(3)[labels]
    net = NeuralNetwork(
        [Dense(4, 8, seed=5), ReLU(), Dense(8, 3, seed=6)],
        CrossEntropyLoss(),
    )
    check(net, x, y, "CrossEntropy (fused softmax) network")


def test_softmax_layer_standalone():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 4))
    y = rng.normal(size=(5, 3))
    net = NeuralNetwork(
        [Dense(4, 3, seed=7), Softmax()],
        MSELoss(),
    )
    check(net, x, y, "Standalone Softmax layer + MSE")


if __name__ == "__main__":
    test_mse_relu_network()
    test_mse_tanh_network()
    test_cross_entropy_network()
    test_softmax_layer_standalone()
    print("\nAll gradient checks passed.")
