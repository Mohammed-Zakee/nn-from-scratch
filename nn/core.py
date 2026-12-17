"""A small multilayer perceptron written in pure NumPy.

Every forward and backward pass is written by hand so the maths is visible:
no autograd, no deep-learning framework.
"""
from __future__ import annotations

import numpy as np


class Dense:
    """Fully connected layer: y = x @ W + b."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        # He initialisation keeps activations at a sensible scale for ReLU/tanh.
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.dW = self._x.T @ grad_out
        self.db = grad_out.sum(axis=0)
        return grad_out @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class Tanh:
    def forward(self, x):
        self._y = np.tanh(x)
        return self._y

    def backward(self, grad_out):
        return grad_out * (1.0 - self._y ** 2)

    def params(self):
        return []


class ReLU:
    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_out):
        return grad_out * self._mask

    def params(self):
        return []


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray):
    """Mean cross-entropy loss and its gradient with respect to the logits."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    return loss, grad / n


class MLP:
    def __init__(self, sizes: list[int], activation: str = "tanh", seed: int = 0):
        rng = np.random.default_rng(seed)
        act = {"tanh": Tanh, "relu": ReLU}[activation]
        self.layers = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.layers.append(Dense(a, b, rng))
            if i < len(sizes) - 2:
                self.layers.append(act())

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    # Flat parameter vectors make the loss-landscape maths simple.
    def get_flat(self) -> np.ndarray:
        return np.concatenate([p.ravel() for p, _ in self.params()])

    def set_flat(self, flat: np.ndarray) -> None:
        i = 0
        for p, _ in self.params():
            p[...] = flat[i:i + p.size].reshape(p.shape)
            i += p.size

    def loss(self, x, y) -> float:
        return softmax_cross_entropy(self.forward(x), y)[0]

    def predict(self, x):
        return self.forward(x).argmax(axis=1)


class SGD:
    """Gradient descent with optional momentum."""

    def __init__(self, model: MLP, lr: float = 0.1, momentum: float = 0.9):
        self.model, self.lr, self.momentum = model, lr, momentum
        self.velocity = [np.zeros_like(p) for p, _ in model.params()]

    def step(self):
        for v, (p, g) in zip(self.velocity, self.model.params()):
            v *= self.momentum
            v -= self.lr * g
            p += v


def train(model: MLP, x, y, epochs=300, lr=0.1, momentum=0.9, batch_size=None, seed=0):
    """Train and return the loss history and a parameter snapshot per epoch."""
    rng = np.random.default_rng(seed)
    opt = SGD(model, lr, momentum)
    history, snapshots = [], [model.get_flat().copy()]
    n = len(x)
    bs = batch_size or n
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            loss, grad = softmax_cross_entropy(model.forward(x[idx]), y[idx])
            model.backward(grad)
            opt.step()
        history.append(model.loss(x, y))
        snapshots.append(model.get_flat().copy())
    return np.array(history), np.array(snapshots)
