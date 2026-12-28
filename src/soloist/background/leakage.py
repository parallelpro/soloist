"""Power that the gaps of a light curve move from one frequency to another.

Workflow: stage background. fit.py adds this leakage to the model of the spectrum.

The observed spectrum is the true one, S, convolved with the spectral window W of the observations:

    leakage(ν) = ∫ ½ [W(|ν - g|) + W(ν + g)] S(g) dg.

The main lobe, |ν - g| < MAIN_LOBE / T, is left out: it is the spectrum itself. The granulation is steep, so below νmax of
about 5 μHz the power leaked from the lowest frequencies is a large part of the background.

The signal is taken as linear between the nodes of a logarithmic grid, and W is integrated exactly over each piece. Taking W
only at the nodes would not work: its peak of a few μHz is narrower than their distance, and the leakage would ripple with ν.

A light curve that went through soloist.lightcurves.filters.highpass has its spectrum multiplied by H²(ν), before the window acts.
The fit takes the spectrum divided by H², from the frequency where H² reaches HP_MIN. What leaks from g to ν then has the
factor H²(g) / H²(ν). On the time stamps of three TESS stars (σ = 2 d) H² is right within 12% at 0.9-4 μHz and within 2% above.
Below 0.7 μHz it is far too small. In synthetic spectra with νmax = 2 μHz, a fit that ignores the filter finds νmax 7-10% too
high, and this one is right within 1.4%.
"""

import numpy as np

from ..lightcurves.filters import highpass_transfer

GRID = 1e-3, 400  # lowest frequency in μHz and number of nodes of the signal
OUT = 300  # nodes of the leakage, which varies slowly and is interpolated between them
MAIN_LOBE = 20.0  # in units of the resolution
FINE = 20000  # steps in the integral of W
HP_MIN = 0.25  # smallest H² by which a spectrum is divided


def divided(nu, power, sigma_d):
    """Divide the effect of a high-pass filter of σ = sigma_d days out of a spectrum.

    Also returns the lowest frequency that can be fitted (1.08 μHz for σ = 2 d).
    """
    lowest = np.sqrt(-np.log(1 - np.sqrt(HP_MIN)) / (2 * np.pi**2)) / (sigma_d * 86400e-6)
    return power / np.maximum(highpass_transfer(nu, sigma_d), HP_MIN), float(lowest)


class Leakage:
    """The leakage into every frequency, as a linear function of the signal on a grid.

    lowest is the first frequency (μHz) where the leakage is wanted. window holds the frequencies and values of W, highpass the σ
    of the filter in days.
    """

    def __init__(self, lowest, window, resolution, nyquist, highpass=None):
        self.grid = np.geomspace(GRID[0], nyquist, GRID[1])
        self.nodes = np.geomspace(lowest, nyquist, OUT)
        self.kernel = _integrals(self.nodes, self.grid, *_cumulative(window, MAIN_LOBE * resolution, 2.5 * nyquist))
        if highpass:
            into = np.maximum(highpass_transfer(self.nodes, highpass), HP_MIN)
            self.kernel *= highpass_transfer(self.grid, highpass) / into[:, None]

    def at(self, nu):
        """A function that returns the leakage at nu for a signal on the grid (the grid is the second axis from the end)."""
        left = np.clip(np.searchsorted(self.nodes, nu, side="right") - 1, 0, OUT - 2)
        share = np.clip((nu - self.nodes[left]) / np.diff(self.nodes)[left], 0.0, 1.0)[:, None]

        def leak(signal):
            out = self.kernel @ signal
            return out[..., left, :] * (1 - share) + out[..., left + 1, :] * share

        return leak


def _cumulative(window, lowest, highest):
    """Offsets D, with ∫ W(d) dd and ∫ d W(d) dd from the edge of the main lobe to D."""
    centre, w = (np.asarray(a, float) for a in window)
    ok = np.isfinite(w) & (w > 0)
    d = np.geomspace(lowest, highest, FINE)
    W = np.exp(np.interp(np.log(d), np.log(centre[ok]), np.log(w[ok])))
    area = lambda y: np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(d))])
    return d, area(W), area(d * W)


def _integrals(nu, grid, d, C0, C1):
    """∫ ½ [W(|ν - g|) + W(ν + g)] φ(g) dg for every node, where φ is a triangle: one at the node and zero at its neighbours.

    Between two nodes the integrand is W times a linear function of the offset, so C0 and C1 of _cumulative give the integral.
    """
    x, a, b = nu[:, None], grid[:-1], grid[1:]
    scale = (len(d) - 1) / np.log(d[-1] / d[0])

    def cumulative(offset):
        i = np.clip((np.log(np.maximum(offset, d[0]) / d[0]) * scale).astype(int), 0, len(d) - 2)
        f = np.clip((offset - d[i]) / (d[i + 1] - d[i]), 0.0, 1.0)
        inside = offset >= d[0]
        return inside * (C0[i] + f * (C0[i + 1] - C0[i])), inside * (C1[i] + f * (C1[i + 1] - C1[i]))

    below, above = cumulative(abs(x - grid)), cumulative(x + grid)
    odd = np.sign(x - grid) * below[0]  # the first integral of W(|d|) is odd, the second even
    zeroth = odd[:, :-1] - odd[:, 1:] + above[0][:, 1:] - above[0][:, :-1]  # ∫ W over the piece
    # The same with the weight g: g = x - d in the first part, d - x in the second.
    first = x * (odd[:, :-1] - odd[:, 1:]) - (below[1][:, :-1] - below[1][:, 1:])
    first += above[1][:, 1:] - above[1][:, :-1] - x * (above[0][:, 1:] - above[0][:, :-1])
    K = np.zeros((len(nu), len(grid)))
    K[:, 1:] += 0.5 * (first - a * zeroth) / (b - a)
    K[:, :-1] += 0.5 * (b * zeroth - first) / (b - a)
    return K
