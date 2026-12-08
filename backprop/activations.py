"""Activation functions as layers.

Every layer implements forward(x) -> y and backward(grad_y) -> grad_x,
where grad_y = dL/dy is handed down from the layer above and backward
returns dL/dx = dL/dy * dy/dx (the chain rule), which is what
backpropagation is passing around.
"""
import numpy as np


class Activation:
    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad_output):
        raise NotImplementedError

    def params(self):
        return []


class ReLU(Activation):
    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_output):
        return grad_output * self._mask


class Sigmoid(Activation):
    def forward(self, x):
        # 1 / (1 + exp(-x)) overflows exp() for large negative x. Only ever exponentiate -|x| (<= 0):
        # for x >= 0 use 1 / (1 + e^-x); for x < 0 use the equal form e^x / (1 + e^x).
        e = np.exp(-np.abs(x))
        self._out = np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
        return self._out

    def backward(self, grad_output):
        return grad_output * self._out * (1.0 - self._out)


class Tanh(Activation):
    def forward(self, x):
        self._out = np.tanh(x)
        return self._out

    def backward(self, grad_output):
        return grad_output * (1.0 - self._out ** 2)


class Softmax(Activation):
    """Row-wise softmax. Typically paired with CrossEntropyLoss, which
    fuses the softmax + cross-entropy gradient for numerical stability
    (see losses.py). backward() here implements the general Jacobian
    for completeness / standalone use.
    """

    def forward(self, x):
        shifted = x - np.max(x, axis=1, keepdims=True)
        exp = np.exp(shifted)
        self._out = exp / np.sum(exp, axis=1, keepdims=True)
        return self._out

    def backward(self, grad_output):
        out = self._out
        # For each sample, grad_x = (diag(out) - out outer out) @ grad_output
        dot = np.sum(grad_output * out, axis=1, keepdims=True)
        return out * (grad_output - dot)
