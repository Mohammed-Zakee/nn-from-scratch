import numpy as np

from nn import MLP, moons, softmax_cross_entropy, spirals, train


def numerical_grad(model, x, y, eps=1e-5):
    flat = model.get_flat()
    grad = np.zeros_like(flat)
    for i in range(len(flat)):
        for sign in (1, -1):
            f = flat.copy(); f[i] += sign * eps
            model.set_flat(f)
            grad[i] += sign * model.loss(x, y)
    model.set_flat(flat)
    return grad / (2 * eps)


def analytic_grad(model, x, y):
    _, g = softmax_cross_entropy(model.forward(x), y)
    model.backward(g)
    return np.concatenate([d.ravel() for _, d in model.params()])


def test_backprop_matches_numerical_gradient_tanh():
    x, y = spirals(n_per_class=5)
    model = MLP([2, 6, 3], "tanh", seed=1)
    a, n = analytic_grad(model, x, y), numerical_grad(model, x, y)
    assert np.max(np.abs(a - n)) / (np.max(np.abs(n)) + 1e-12) < 1e-5


def test_backprop_matches_numerical_gradient_relu():
    x, y = moons(n=12)
    model = MLP([2, 5, 4, 2], "relu", seed=2)
    a, n = analytic_grad(model, x, y), numerical_grad(model, x, y)
    assert np.max(np.abs(a - n)) / (np.max(np.abs(n)) + 1e-12) < 1e-4


def test_training_learns_moons():
    x, y = moons()
    model = MLP([2, 16, 16, 2], "tanh", seed=0)
    hist, snaps = train(model, x, y, epochs=300, lr=0.3)
    assert hist[-1] < hist[0] / 3
    assert (model.predict(x) == y).mean() > 0.95
    assert snaps.shape[0] == 301


def test_flat_roundtrip():
    model = MLP([2, 4, 3])
    flat = model.get_flat() + 1.0
    model.set_flat(flat)
    assert np.allclose(model.get_flat(), flat)
