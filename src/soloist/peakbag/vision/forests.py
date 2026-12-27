"""Two trained forests that judge echelle images. They are stored as plain arrays in models.npz.

Workflow: Level 0. ridges.py gives them the features of echelle.find.

rank  gradient-boosted trees: how likely a ridge is the radial one
d02   extremely randomized trees: δν02 of a ridge, in units of Δν

They were trained on the features of 1,406 Kepler stars with published patterns. A change of these features needs a new training.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

FIELDS = "children", "feature", "threshold", "value", "roots", "depth", "bias"


class Forest:
    """All trees in one table of nodes, which are followed in parallel. The children of a leaf point back to the leaf."""

    def __init__(self, arrays, name):
        for field in FIELDS:
            setattr(self, field, arrays[f"{name}_{field}"])

    def predict(self, x):
        """One value per row of x: the sum of boosted trees with their bias, or the mean of independent ones."""
        x = np.asarray(x)
        node = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        row = np.arange(len(x))[:, None]
        for _ in range(int(self.depth)):
            right = x[row, self.feature[node]] > self.threshold[node]
            node = self.children[node, right.astype(int)]
        value = self.value[node][:, :, 0]
        if self.bias.size:
            # Match the order of the sum in the training code.
            return np.add.accumulate(np.column_stack([np.full(len(x), self.bias.item()), value]), axis=1)[:, -1]
        return value.mean(axis=1)


def read(path):
    """Read both forests from a file."""
    with np.load(path, allow_pickle=False) as arrays:
        return {name: Forest(arrays, name) for name in ("rank", "d02")}


@lru_cache(maxsize=1)
def forests():
    """The forests that come with the package."""
    return read(Path(__file__).with_name("models.npz"))
