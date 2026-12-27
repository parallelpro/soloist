"""The folded spectrum and its ridges: the mean over the radial orders as a function of the phase ν/Δν mod 1.

Workflow: stage collapse. collapse.py fits this model at every trial Δν.

Every degree is one ridge. Summed over many orders it is a Lorentzian that repeats with the period 1,

    L(φ) = 1 / (1 + sin²(π (φ - φ_l)) / sinh²(π w_l / 2)),

with peak 1 and full width w_l. The folded spectrum is 1 + Σ h_l L_l. The ridge of l = 0 is at ε, that of l = 2 at ε - δν02 and
that of l = 1 at ε + 1/2 - δν01.

theta holds the parameters in the order of NAMES, for one fit or for rows of fits. Distances and widths are in units of Δν.
"""

import numpy as np

NAMES = ["eps", "d02", "d01", "ln_h0", "ln_h1", "ln_h2", "ln_w0", "ln_w1", "ln_w2"]
DIPOLES = [2, 4, 7]  # the parameters of the l = 1 ridge
CENTRES = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, -1.0], [1.0, -1.0, 0.0]])  # of l = 0, 1, 2 by the first three parameters


def fold(nu, snr, dnu, n_bins):
    """Mean of the spectrum, and number of points, in every bin of phase. One row for every Δν."""
    dnu = np.atleast_1d(dnu)
    phase = nu / dnu[:, None] % 1
    at = np.minimum((phase * n_bins).astype(int), n_bins - 1) + n_bins * np.arange(len(dnu))[:, None]
    count = np.bincount(at.ravel(), minlength=len(dnu) * n_bins).reshape(-1, n_bins)
    total = np.bincount(at.ravel(), np.broadcast_to(snr, at.shape).ravel(), len(dnu) * n_bins).reshape(-1, n_bins)
    return total / np.maximum(count, 1), count


def phases(n_bins):
    """Centres of the bins of phase."""
    return (np.arange(n_bins) + 0.5) / n_bins


def centres(theta):
    """Phases of the ridges of l = 0, 1 and 2."""
    return theta[..., :3] @ CENTRES.T + (0.0, 0.5, 0.0)


def ridges(theta, phase, slopes=False):
    """The model of the folded spectrum at these phases. With slopes also its derivatives, in the last axis."""
    place, height, width = centres(theta)[..., None], np.exp(theta[..., 3:6, None]), np.pi / 2 * np.exp(theta[..., 6:, None])
    # sin and cos of π (φ - φ_l) from those of the phases, which are the same for all fits.
    s, c, s0, c0 = np.sin(np.pi * phase), np.cos(np.pi * phase), np.sin(np.pi * place), np.cos(np.pi * place)
    sine, cosine, a = s * c0 - c * s0, c * c0 + s * s0, np.sinh(width) ** 2
    square = sine**2
    one = 1 / (a + square)
    ridge = height * a * one
    mean = 1 + ridge.sum(axis=-2)
    if not slopes:
        return mean
    moved = 2 * np.pi * ridge * one * sine * cosine
    wider = height * square * one**2 * width * np.sinh(2 * width)
    return mean, np.concatenate([moved.swapaxes(-1, -2) @ CENTRES, ridge.swapaxes(-1, -2), wider.swapaxes(-1, -2)], axis=-1)
