"""Loss functions. Each exposes forward(pred, target) -> scalar and
backward() -> dL/dpred, evaluated at the last forward() call.
"""
import numpy as np


class MSELoss:
    def forward(self, pred, target):
        self._pred = pred
        self._target = target
        return np.mean(np.sum((pred - target) ** 2, axis=1))

    def backward(self):
        n = self._pred.shape[0]
        return 2.0 * (self._pred - self._target) / n


class CrossEntropyLoss:
    """Expects `pred` to be raw logits (pre-softmax) and `target` to be
    one-hot rows. Fuses softmax + cross-entropy so the backward pass is
    the simple, numerically stable (softmax(logits) - target) / n,
    instead of chaining through Softmax.backward() separately.
    """

    def forward(self, logits, target):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        self._probs = probs
        self._target = target
        n = logits.shape[0]
        log_likelihood = -np.sum(target * np.log(probs + 1e-12), axis=1)
        return np.mean(log_likelihood)

    def backward(self):
        n = self._probs.shape[0]
        return (self._probs - self._target) / n
