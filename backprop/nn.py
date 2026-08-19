"""Dense (fully-connected) layer and a NeuralNetwork container that
chains layers together and drives forward / backward / gradient-descent
update manually -- no autograd anywhere in this file.
"""
import numpy as np


class Dense:
    """y = x @ W + b

    Forward caches the input `x` because the backward pass needs it to
    compute dL/dW = x^T @ dL/dy. This caching of forward activations for
    reuse in the backward pass is the core trick that makes
    backpropagation efficient (each layer visited exactly twice: once
    forward, once backward).
    """

    def __init__(self, n_in, n_out, seed=None):
        rng = np.random.default_rng(seed)
        # He/Glorot-ish init: keeps activation variance roughly stable
        # across layers so gradients neither vanish nor explode early on.
        limit = np.sqrt(2.0 / n_in)
        self.W = rng.normal(0.0, limit, size=(n_in, n_out))
        self.b = np.zeros((1, n_out))
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, grad_output):
        """grad_output = dL/dy, shape (batch, n_out).

        Returns dL/dx, shape (batch, n_in), so the previous layer can
        keep applying the chain rule further back through the network.
        """
        self.dW = self._x.T @ grad_output
        self.db = np.sum(grad_output, axis=0, keepdims=True)
        grad_input = grad_output @ self.W.T
        return grad_input

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class NeuralNetwork:
    def __init__(self, layers, loss):
        self.layers = layers
        self.loss = loss

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self):
        """Runs the chain rule backwards through every layer, starting
        from dL/d(output) supplied by the loss function.
        """
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def step(self, lr):
        for layer in self.layers:
            for param, grad in layer.params():
                param -= lr * grad

    def zero_grad(self):
        for layer in self.layers:
            for param, grad in layer.params():
                grad[...] = 0.0

    def train_step(self, x, y, lr):
        pred = self.forward(x)
        loss_value = self.loss.forward(pred, y)
        self.backward()
        self.step(lr)
        return loss_value

    def predict(self, x):
        return self.forward(x)

    def flat_params(self):
        """Flat list of (param_array, grad_array) pairs across all
        layers, used by the numerical gradient checker.
        """
        out = []
        for layer in self.layers:
            out.extend(layer.params())
        return out
