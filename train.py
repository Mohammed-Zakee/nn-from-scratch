"""Train the network, then plot the decision boundary, loss curve and landscape.

    python train.py                 # spirals, 3 classes
    python train.py --dataset moons --hidden 16 16 --epochs 400
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nn import MLP, loss_grid, moons, pca_directions, project_path, spirals, train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["spirals", "moons"], default="spirals")
    p.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    p.add_argument("--activation", choices=["tanh", "relu"], default="tanh")
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--out", default="assets")
    args = p.parse_args()

    x, y = spirals() if args.dataset == "spirals" else moons()
    classes = int(y.max()) + 1
    model = MLP([2, *args.hidden, classes], args.activation, seed=0)
    history, snaps = train(model, x, y, args.epochs, args.lr, args.momentum)
    acc = (model.predict(x) == y).mean()
    # A fresh sample from the same distribution (different seed) shows whether the model generalises.
    xt, yt = spirals(seed=1) if args.dataset == "spirals" else moons(seed=1)
    test_acc = (model.predict(xt) == yt).mean()
    print(f"final loss {history[-1]:.4f}  train accuracy {acc:.1%}  held-out accuracy {test_acc:.1%}  "
          f"parameters {snaps.shape[1]}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # 1. Decision boundary
    xx, yy = np.meshgrid(np.linspace(x[:, 0].min() - .3, x[:, 0].max() + .3, 300),
                         np.linspace(x[:, 1].min() - .3, x[:, 1].max() + .3, 300))
    zz = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.contourf(xx, yy, zz, alpha=.25, cmap="viridis")
    ax.scatter(x[:, 0], x[:, 1], c=y, s=12, cmap="viridis", edgecolor="k", linewidth=.3)
    ax.set_title(f"Decision boundary ({acc:.1%} train accuracy)")
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out / "decision_boundary.png", dpi=130, bbox_inches="tight")

    # 2. Loss curve
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    ax.set_title("Training loss")
    fig.savefig(out / "loss_curve.png", dpi=130, bbox_inches="tight")

    # 3. Landscape + optimiser path
    origin, d1, d2, explained = pca_directions(snaps)
    path = project_path(snaps, origin, d1, d2)
    pad = 0.25 * np.ptp(path, axis=0) + 1e-3
    xlim = (path[:, 0].min() - pad[0], path[:, 0].max() + pad[0])
    ylim = (path[:, 1].min() - pad[1], path[:, 1].max() + pad[1])
    a, b, grid = loss_grid(model, x, y, origin, d1, d2, xlim, ylim, steps=45)
    fig, ax = plt.subplots(figsize=(6, 5))
    cs = ax.contourf(a, b, np.log(grid), levels=30, cmap="magma")
    fig.colorbar(cs, label="log loss")
    ax.plot(path[:, 0], path[:, 1], "w.-", ms=2, lw=1)
    ax.plot(*path[0], "co", label="start"); ax.plot(*path[-1], "y*", ms=14, label="end")
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of movement)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%} of movement)")
    ax.set_title("Loss landscape and gradient-descent path"); ax.legend()
    fig.savefig(out / "loss_landscape.png", dpi=130, bbox_inches="tight")
    print(f"plots written to {out}/")


if __name__ == "__main__":
    main()
