"""The score that decides between the models of a star, with the positions of faint modes averaged out.

Workflow: stage peakbag. refine.py calls it for every converged fit and gives the score to competition.py.

Why the score of the optimizer is not enough: a Laplace approximation takes every mode to have one position with a Gaussian
around it. But a mode that the spectrum does not show sits on some noise peak, one of many. Its narrow Gaussian there covers
almost none of the positions that are as good, and this costs it 1-3 in ln K. A model with dozens of invisible gravity modes
then loses to one without them, for no reason in the data. An example are mixed quadrupoles with a vanishing coupling, which
describe the same spectrum as acoustic ones. They lose 10-27 with the Laplace score, and at most 2 with this one, in seven of
eight subgiants.
"""

import numpy as np

from . import scatter
from .inference import inverse_root

FAINT = 12.0  # gain in ln L of a mode below which its position is averaged
REACH = 4.0  # of the average, in standard deviations of the scatter of the modes
FINEST = 2 * REACH / 3000  # step of the average, for very narrow modes
BATCH = 64  # positions at a time


def score(model, fit):
    """ln of the evidence of a converged fit, on its chart."""
    x, faint = fit["x"], fit["gain"] < FAINT
    F = model.information(x, np.where(faint, 0.0, 1.0))[2]
    scatter.precision_at_solution(model, x, F, scatter.coordinates(model))
    volume = model.prior.log_volume + np.log(np.diag(inverse_root(F))).sum()
    return float(fit["loglike"] - model.prior.loss(x) + volume + _averages(model, fit, faint).sum())


class Multiplet:
    """One mode at every position that its scatter allows, with the rest of the model held fixed.

    A position r is given in standard deviations from the pattern.
    """

    def __init__(self, model, f, power, width, sigma, placed=0.0):
        """f, power and width (without the resolution) are those of the components when the mode is at the position `placed`."""
        self.f, self.width, self.sigma, self.placed = f, width + model.res, sigma, placed
        self.height = 2 / np.pi * power / self.width
        reach = (REACH + abs(placed)) * sigma + 15 * self.width.max()
        self.bins = slice(*np.searchsorted(model.freq, [f.min() - reach, f.max() + reach]))
        self.nu, self.y = model.freq[self.bins], model.snr[self.bins]
        self.step = np.clip(0.35 * self.width.min() / sigma, FINEST, 0.1)
        self.r = np.arange(-REACH, REACH + self.step, self.step)

    def spectrum(self, r):
        """The mode in its bins, for one position or a column of positions."""
        return sum(h / (1 + ((self.nu - f - self.sigma * (r - self.placed)) * 2 / w) ** 2)
                   for f, h, w in zip(self.f, self.height, self.width, strict=True))

    def likelihood(self, rest, r):
        """ln L of its bins at the positions r, on top of the rest of the model."""
        out = np.empty(len(r))
        for a in range(0, len(r), BATCH):
            mu = rest + self.spectrum(r[a : a + BATCH, None])
            out[a : a + BATCH] = -np.sum(np.log(mu) + self.y / mu, axis=1)
        return out

    def average(self, gain):
        """ln of the average of exp(gain) over the positions."""
        exponent = gain - 0.5 * self.r**2
        top = exponent.max()
        return top + np.log(np.exp(exponent - top).sum() * self.step / np.sqrt(2 * np.pi))


def _averages(model, fit, faint):
    """For every faint mode by itself: ln of its likelihood averaged over the positions, relative to that at the fitted position."""
    (f, power, width), _, ds = model.state(fit["x"], True)
    background = np.exp(model.B @ fit["x"][model.bg])
    placed, shift = fit["x"][model.residuals][: model.n], ds[model.global_count, 0]
    out = np.zeros(model.n)
    for j in np.flatnonzero(faint):
        c = np.flatnonzero(model.i == j)
        if not (sigma := abs(shift[c]).max()) > 0:
            continue
        mode = Multiplet(model, f[c], np.exp(power[c]), np.exp(width[c]), sigma, placed[j])
        if len(mode.nu) < 3:
            continue
        here = mode.spectrum(placed[j])
        rest = np.maximum(fit["mu"][mode.bins] - here, 0.5 * background[mode.bins])
        gain = mode.likelihood(rest, mode.r) - mode.likelihood(rest, placed[j : j + 1])
        out[j] = mode.average(gain) + 0.5 * placed[j] ** 2
    return out
