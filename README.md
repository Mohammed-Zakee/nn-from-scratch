# Neural Network from Scratch (NumPy only)

[![Tests](https://github.com/Mohammed-Zakee/nn-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/Mohammed-Zakee/nn-from-scratch/actions/workflows/tests.yml)

A small multilayer perceptron written in plain NumPy, with every forward and backward pass done by hand, plus a picture of the **loss landscape** and the **path gradient descent takes through it**.

The goal is to show the maths behind training, not just how to call a library: there's no PyTorch, no TensorFlow and no autograd anywhere in this repo.

![Loss landscape](assets/loss_landscape.png)

| Decision boundary | Training loss |
| --- | --- |
| ![Decision boundary](assets/decision_boundary.png) | ![Loss curve](assets/loss_curve.png) |

## What's inside

| Part | File | What it does |
| --- | --- | --- |
| Layers | `nn/core.py` | `Dense`, `Tanh` and `ReLU` layers, each with a hand-written `forward` and `backward` |
| Loss | `nn/core.py` | Numerically stable softmax cross-entropy and its gradient |
| Optimiser | `nn/core.py` | SGD with momentum |
| Data | `nn/data.py` | Two-moons and three-arm spiral datasets that a linear model can't separate |
| Landscape | `nn/landscape.py` | PCA of the weight snapshots, a 2D loss grid and the projected training path |
| Script | `train.py` | Trains the model and writes the three plots to `assets/` |
| Tests | `tests/test_nn.py` | Checks backprop against numerical gradients, and checks that training works |

## How it works

### 1. Forward and backward pass

For a dense layer `y = xW + b`, the gradients are

```
dL/dW = xᵀ · dL/dy      dL/db = Σ dL/dy      dL/dx = dL/dy · Wᵀ
```

`tanh` passes back `dL/dy · (1 − y²)`, and `ReLU` passes the gradient only where its input was positive. Softmax and cross-entropy are combined, so the gradient on the logits is simply `softmax(z) − onehot(y)`, divided by the batch size.

### 2. Proving the gradients are right

`tests/test_nn.py` compares every analytic gradient with a central finite difference,

```
∂L/∂θᵢ ≈ (L(θ + εeᵢ) − L(θ − εeᵢ)) / 2ε
```

for both activations. The relative error is below 10⁻⁵, so the backward pass is correct.

### 3. Drawing the loss landscape

A network with 1,251 parameters has a 1,251-dimensional loss surface, so we can only look at a 2D slice. A random slice usually misses the training path entirely. Instead, the weights are saved after every epoch, and PCA finds the two directions along which training moved the most (the approach in Li et al., 2018, *Visualizing the Loss Landscape of Neural Nets*). The loss is evaluated on a grid in that plane, and the saved weights are projected onto it.

On the spirals dataset, the first direction explains about 96% of the movement, so the 2D picture is a faithful view of what gradient descent did: it curves around the high-loss region, then slides down into the valley.

## Results

Default run (`python train.py`): three-arm spirals, 450 points, network `2 → 32 → 32 → 3` with tanh, 600 full-batch epochs, learning rate 0.3, momentum 0.9.

| Metric | Value |
| --- | --- |
| Final training loss | 0.0012 |
| Training accuracy | 100% |
| Held-out accuracy (fresh 450-point sample, different seed) | 99.6% |
| Parameters | 1,251 |
| Runtime | about 2 seconds on a laptop CPU |

> Training accuracy alone only shows that the network and optimiser work, so `train.py` also scores a fresh sample drawn from the same distribution with a different seed (99.6% on spirals, 98.8% on moons). It's still a toy dataset: the point is the maths, not the benchmark.

## Getting started

```bash
git clone https://github.com/Mohammed-Zakee/nn-from-scratch.git
cd nn-from-scratch
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                                   # spirals, writes assets/*.png
python train.py --dataset moons --hidden 16 16    # two moons
python train.py --activation relu --lr 0.1        # try ReLU
python -m pytest -q                               # gradient checks and training test
```

### Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--dataset` | `spirals` | `spirals` or `moons` |
| `--hidden` | `32 32` | Hidden layer sizes |
| `--activation` | `tanh` | `tanh` or `relu` |
| `--epochs` | `600` | Training epochs |
| `--lr` | `0.3` | Learning rate |
| `--momentum` | `0.9` | Momentum (0 gives plain gradient descent) |
| `--out` | `assets` | Folder for the plots |

## Ideas for extending it

- Add a held-out test split and L2 regularisation, and watch the landscape flatten.
- Implement Adam and compare its path with momentum SGD on the same slice.
- Try mini-batches (`batch_size` in `train()`) to see a noisier path.

## Tech

Python 3.10+, NumPy, Matplotlib, pytest.

## License

MIT, see [LICENSE](LICENSE).

---

Built by **Mohammed Zakee (Zakee Nowfal)**, AI undergraduate at SLIIT · [Portfolio](https://mohammed-zakee.github.io/Portfolio/) · [LinkedIn](https://www.linkedin.com/in/mohammed-zakee/)
