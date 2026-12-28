"""Fit granulation, white noise and the oscillation envelope to a spectrum, and divide the spectrum by the background.

Workflow: stage background. stage.py calls `fit_background` for every star, with the power spectrum and a starting νmax. It
gives νmax, the width of the envelope and the background, by which stage.py divides the spectrum.

The model is in granulation.py, the power leaked by the gaps of the light curve in leakage.py, the optimizer in
soloist.likelihood. The fit maximises the likelihood of a spectrum with chi-square noise of 2 degrees of freedom.

By default both granulation knees follow the fitted νmax (Kallinger et al. 2014) and the exponent is 4. This leaves 8 free
parameters. νmax has no prior, because a catalogue value usually comes from the same light curve: it is only the start.
There are hard limits instead. νmax stays in the fitted range, and the FWHM of the envelope lies between 3 bins or 0.05 νmax
and νmax.

The first of the three components of the background is fitted from two starts: with a knee far below the others, where it
describes activity and slow trends, and with one near νmax (for dwarfs far above it). The better fit is kept.

The preset dwarf is for main-sequence stars and subgiants in short cadence. These show one knee near 0.3 νmax^0.97, an
exponent of 1.4-2.7 and a slowly falling pedestal. The giant model would compensate with a very wide envelope. So the
knees and the exponent are free, the FWHM is at most 0.6 νmax, and νmax stays within 10% of its start. The start should come
from the spacing of the modes (numax_start = "locate"). The envelope alone settles 10-25% too low in one star of five, on a
shoulder of the background.

Validation. 0.12 s per star.

- 1663 Kepler red giants in long cadence without a flag, against Yu et al. (2018): νmax +0.55%, scatter 1.36%, more than 5%
  off in 68.
- Kepler short cadence, started from locate: νmax over the literature value is 1.00 with a scatter of 4% in 64 main-sequence
  stars, and 0.99 with 3% in 36 subgiants. 89 and 86% are within 10%.
- Fixed knees are rejected at p < 0.001 in 3-25% of the giants below νmax = 100 μHz and in 51% above, an exponent of 4 in
  12-33%. They stay the default, because with free ones the second component and the envelope can change places, and one
  component collapses in twice as many stars.
- The leakage matters below νmax = 5 μHz. Without it νmax is 8% too low at 1-3 μHz.

Tried and not adopted: an upper limit for the first knee, at the knee of the second component. In 26% of the red giants without
a flag it lies above, and there only the sum of the components has a meaning. With the limit the scatter of νmax against Yu et
al. (2018) in these stars rises from 1.97 to 2.08%, and 360 instead of 234 of 3,545 are more than 5% off.
"""
from dataclasses import dataclass

import numpy as np

from ..likelihood import curvature, maximize
from . import granulation as gran
from .granulation import B1, B2, DWARF, FWHM, GIANT, KNEES, NAMES, NUMAX, SIG, WHITE, C, Limits
from .leakage import Leakage

NARROWEST = 3.0, 0.05  # lowest FWHM of the envelope: in bins of the spectrum, and over νmax
PINNED = 0.02, 0.1  # widths about the start of ln νmax and ln σ/νmax, while the background settles
SETTLING = 30  # steps of that


@dataclass(frozen=True)
class Settings:
    """What is free in the fit. Widths are those of Gaussian priors, None means no prior."""

    limits: Limits = GIANT
    knees: tuple | None = KNEES  # k1, e1, k2, e2 of b = k νmax^e, or None to fit the knees
    exponent: float | None = 4.0  # or None to fit it
    first_knees: tuple = (1.0, 30.0)  # starts of b0, over its usual value of 0.1 b1
    b_prior: float = 0.1  # width in ln b of free knees
    c_prior: float = 1.2  # width of a free exponent about 4
    numax_prior: float | None = None  # width in ln νmax
    sig_prior: float | None = None  # width in ln σ/νmax
    numax_range: float | None = None  # hard bounds of νmax, as a fraction of its start
    bin_frac: float = 0.002  # widest bins over ν. 0 fits the spectrum as it is
    alias: bool = False  # add the power reflected at the Nyquist frequency


DWARFS = Settings(limits=DWARF, knees=None, exponent=None, first_knees=(1.0, 100.0), b_prior=5.0, c_prior=20.0, numax_range=0.1)


@dataclass(frozen=True)
class Fit:
    """Result of a fit: the best parameters theta (see granulation.py), their errors, -ln L, and the parameters at a limit."""

    theta: np.ndarray
    error: np.ndarray
    nll: float
    at_bound: tuple
    nyquist: float
    leakage: Leakage | None = None

    def parts(self, nu):
        """Power density of every part of the model at the frequencies nu."""
        names = "low", "gran1", "gran2", "envelope", "white"
        leak = self.leakage.at(nu)(gran.signal(self.theta, self.leakage.grid)[:, None])[:, 0] if self.leakage else np.zeros_like(nu)
        return dict(zip(names, gran.components(self.theta, nu, self.nyquist), strict=True), leak=leak)


def fit_background(nu, power, nyquist, numax_start, settings=Settings(), fmin=0.1, window=None, highpass=None):
    """Fit the background and the envelope to the spectrum above fmin (μHz), starting from νmax = numax_start.

    window holds the frequencies and values of the spectral window, or None for no leakage. If the light curve went through a
    high-pass filter of σ = highpass days, power and fmin must be those of leakage.divided.
    """
    resolution = float(np.median(np.diff(nu[:200])))
    nu, power = nu[nu > fmin], power[nu > fmin]
    leakage = Leakage(nu[0], window, resolution, nyquist, highpass) if window is not None else None
    x, y, k = rebin(nu, power, settings.bin_frac) if settings.bin_frac else (nu, power, np.ones_like(nu))
    spectrum = _Model(x, nyquist, leakage, settings.alias)

    start = np.append(gran.guess(nu, power, nyquist, numax_start), 4.0)
    start[SIG] -= start[NUMAX]
    T, constant, free = _coordinates(settings)
    low, high = _range(settings, numax_start, nu[0], 2 * nyquist if settings.alias else nu[-1])
    numax, sig = np.searchsorted(free, (NUMAX, SIG))

    def bounds(phi):
        """Lowest and highest parameters. The smallest width of the envelope depends on νmax."""
        lowest = np.tile(low[free], (len(phi), 1))
        bins = NARROWEST[0] * resolution / np.exp(np.clip(phi[:, numax], low[NUMAX], high[NUMAX]))
        lowest[:, sig] = np.minimum(np.log(np.maximum(bins, NARROWEST[1])) - FWHM, high[SIG])
        return lowest, high[free]

    def model(phi, rows):
        m, slopes = spectrum(phi @ T.T + constant)
        return m, slopes @ T

    def widths(numax, sig, c):
        w = np.full(len(NAMES), np.inf)
        w[[NUMAX, SIG, B1, B2, C]] = numax or np.inf, sig or np.inf, settings.b_prior, settings.b_prior, c
        return w[free]

    centre = start[free]
    phi = np.tile(centre, (len(settings.first_knees), 1))
    phi[:, 1] += np.log(settings.first_knees)
    phi, _ = maximize(model, phi, y, k, bounds, centre, widths(*PINNED, 0.1), SETTLING)
    final = widths(settings.numax_prior, settings.sig_prior, settings.c_prior)
    phi, nll = maximize(model, phi, y, k, bounds, centre, final)
    best = np.argmin(nll)
    lowest, highest = bounds(phi)
    phi, lowest = phi[best], lowest[best]
    try:
        root = np.linalg.inv(curvature(model, phi, y, k, centre, final))
        error = np.sqrt(np.abs(np.einsum("ij,jk,ik->i", T, root, T)))
    except np.linalg.LinAlgError:
        error = np.full(len(NAMES), np.nan)
    at_bound = tuple(NAMES[free[i]] for i in np.flatnonzero((phi - lowest < 1e-3) | (highest - phi < 1e-3)))
    return Fit(T @ phi + constant, error, float(nll[best]), at_bound, nyquist, leakage)


class _Model:
    """The model spectrum at the frequencies nu, and its derivatives, for rows of theta."""

    def __init__(self, nu, nyquist, leakage, alias):
        self.parts = [(x, gran.apodization(x, nyquist)) for x in ((nu, 2 * nyquist - nu) if alias else (nu,))]
        self.grid, self.leak = (leakage.grid, leakage.at(nu)) if leakage else (None, None)

    def __call__(self, theta):
        m, slopes = 0.0, 0.0
        for x, eta2 in self.parts:
            s, d = gran.signal(theta, x, slopes=True)
            m, slopes = m + eta2 * s, slopes + eta2[:, None] * d
        if self.leak:
            s, d = gran.signal(theta, self.grid, slopes=True)
            leaked = self.leak(np.concatenate([s[..., None], d], axis=-1))
            m, slopes = m + leaked[..., 0], slopes + leaked[..., 1:]
        slopes[..., WHITE] = white = np.exp(theta[:, [WHITE]])
        return m + white, slopes


def _coordinates(settings):
    """The matrix T, the offset t0 and the indices of the free parameters φ, with theta = T φ + t0.

    φ has ln(σ/νmax) in place of ln σ, and leaves out what is tied or fixed.
    """
    T, constant, free = np.eye(len(NAMES)), np.zeros(len(NAMES)), np.ones(len(NAMES), bool)
    T[SIG, NUMAX] = 1.0
    if settings.knees:
        k1, e1, k2, e2 = settings.knees
        T[B1, NUMAX], T[B2, NUMAX], constant[B1], constant[B2] = e1, e2, np.log(k1), np.log(k2)
        free[[B1, B2]] = False
    if settings.exponent is not None:
        constant[C], free[C] = settings.exponent, False
    return T[:, free], constant, np.flatnonzero(free)


def _range(settings, numax_start, lowest, highest):
    """Limits of all parameters, except the smallest width of the envelope."""
    low, high = np.full(len(NAMES), -np.inf), np.full(len(NAMES), np.inf)
    if around := settings.numax_range:
        lowest, highest = max(lowest, numax_start * (1 - around)), min(highest, numax_start * (1 + around))
    limits = settings.limits
    low[NUMAX], high[NUMAX], high[SIG] = np.log(lowest), np.log(highest), np.log(limits.fwhm_max) - FWHM
    low[C], high[C] = limits.c_lo, limits.c_hi
    return low, high


def rebin(nu, power, frac):
    """Average neighbouring bins in groups no wider than frac × ν. Returns ν, the power and the number of bins of each group."""
    edges = np.geomspace(nu[0], nu[-1] * (1 + 1e-12), int(np.ceil(np.log(nu[-1] / nu[0]) / np.log1p(frac))) + 1)
    _, start, n = np.unique(np.searchsorted(edges, nu, side="right"), return_index=True, return_counts=True)
    return np.add.reduceat(nu, start) / n, np.add.reduceat(power, start) / n, n.astype(float)
