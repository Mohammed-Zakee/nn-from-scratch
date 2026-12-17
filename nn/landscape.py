"""Loss-landscape slice and the optimiser's path through it.

The landscape is a 2D slice of a very high-dimensional surface. We pick the two
directions along which training moved the most (PCA of the parameter
snapshots), so the path drawn on the slice is a faithful projection of what
gradient descent actually did (Li et al., 2018, "Visualizing the Loss
Landscape of Neural Nets").
"""
import numpy as np


def pca_directions(snapshots: np.ndarray):
    """Top two principal directions of (snapshot - final weights)."""
    final = snapshots[-1]
    diffs = snapshots - final
    _, s, vt = np.linalg.svd(diffs, full_matrices=False)
    explained = (s ** 2) / (s ** 2).sum()
    return final, vt[0], vt[1], explained[:2]


def project_path(snapshots, origin, d1, d2):
    diffs = snapshots - origin
    return np.c_[diffs @ d1, diffs @ d2]


def loss_grid(model, x, y, origin, d1, d2, xlim, ylim, steps=41):
    """Evaluate the loss on a grid in the plane origin + a*d1 + b*d2."""
    a_vals = np.linspace(*xlim, steps)
    b_vals = np.linspace(*ylim, steps)
    grid = np.empty((steps, steps))
    saved = model.get_flat().copy()
    for i, b in enumerate(b_vals):
        for j, a in enumerate(a_vals):
            model.set_flat(origin + a * d1 + b * d2)
            grid[i, j] = model.loss(x, y)
    model.set_flat(saved)
    return a_vals, b_vals, grid
