"""Tell stars on the red-giant branch from stars in the red clump, by the shape of the collapsed echelle.

Workflow: stage evolution. stage.py calls `classifier(...).classify` for every star, with the `profile` of its S/B, and νmax and
Δν of the stage collapse. Nothing of the mode fit is used, so the state is independent of a period spacing measured from mixed
modes.

Method. S/B within 3.5 Δν of νmax (clipped at 100) is folded by Δν into 100 bins and divided by its maximum. Five small neural
networks turn this profile and log Δν into P(clump). They use circular convolutions, then the mean and maximum over the
phase, so the position of the ridges does not matter. The mean of the five is calibrated (isotonic). Two thresholds, with 99%
purity on validation stars, give the state. νmax is not used: it does not help, and together with Δν it encodes the mass.

There are two sets of weights, chosen by the name of the star (evolution.model = "auto"):

    kepler   trained on 4-year Kepler spectra of 5,000 giants with an APOKASC-3 state.
    tess     the same network and stars, with light curves degraded to the sampling and noise of the TESS continuous
             viewing zones. The profile comes from the mean spectrum of the yearly blocks of the light curve, because
             the long gaps blur the fold of the whole series.

Validation, kepler. 2,532 held-out stars: accuracy 98.7%. 93% get a confident state, and 99.5% of those are right. Most
uncertain stars have νmax 60-120 μHz (15% there), where the secondary clump overlaps the branch. Among all 12,577 giants with
an APOKASC-3 state, training stars included, the confident states are right in 99.4% with a good background, but only in 80-90%
with one of the flags above. This is why those stars are uncertain. With low_snr: 98%. Shorter data (398 stars): confident
states are right in 99% at 1 year, 98% at 90 d, 87% at 27 d. A Δν wrong by 1% does no harm, by 2% it makes the stars uncertain.

Validation, tess. 4,826 degraded copies of 2,413 held-out stars: accuracy 96.4%, 87% confident, 98.9% of those right. The
kepler weights reach 77% on them. For 893 observed TESS giants the confident state agrees with a published one, itself from a
neural network, in 88%.

Limits. Noise, short data and a wrong Δν all blur the narrow dipole ridge of branch stars, so errors go from the branch to the
clump. A few clump stars cannot be told from the branch in any data: the network sees the width and position of the ridges,
not the core.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf, expit

N_BINS, HALF_WIDTH, CLIP = 100, 3.5, 100.0  # fold: bins, half-window in radial orders, highest S/B
YEAR_GAP, YEAR_MIN = 100.0, 10.0  # blocks of a light curve: cut at gaps, and the shortest used [d]


class TooFewBins(ValueError):
    """The spectrum is too coarse for the fold."""


def profile(nu, snr, numax, dnu):
    """The input of the networks: mean S/B in bins of ν/Δν mod 1 around νmax, divided by its maximum."""
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)
    near = np.abs(nu - numax) < HALF_WIDTH * dnu
    if near.sum() < N_BINS:
        raise TooFewBins(f"{near.sum()} frequency bins around νmax")
    phase = (nu[near] / dnu) % 1.0
    i = np.minimum((phase * N_BINS).astype(int), N_BINS - 1)
    total = np.bincount(i, np.clip(snr[near], 0, CLIP), N_BINS)
    p = total / np.maximum(np.bincount(i, minlength=N_BINS), 1)
    if not (np.isfinite(p).all() and p.max() > 0):
        raise TooFewBins("no power around νmax")
    return (p / p.max()).astype(np.float32)


def yearly_power(time, flux, nu):
    """Mean power density (ppm²/μHz) of the yearly blocks of a light curve, weighted by their number of points.

    None if no block is long enough.
    """
    from astropy.timeseries import LombScargle

    time, flux = np.asarray(time, float), np.asarray(flux, float)
    step = np.median(np.diff(time))
    blocks = np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > YEAR_GAP) + 1)
    blocks = [i for i in blocks if len(i) * step >= YEAR_MIN]
    if not blocks:
        return None
    day = 86400e-6  # 1 μHz in cycles per day
    power = sum(
        len(i) * LombScargle(time[i], flux[i]).power(nu * day, normalization="psd", method="fast")
        * 4.0 * np.median(np.diff(time[i])) * day
        for i in blocks
    )
    return power / sum(map(len, blocks))


def gelu(x):
    """The activation function of the networks."""
    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def convolve(x, weight, bias):
    """Circular convolution of arrays with the axes star, channel, phase."""
    half = weight.shape[-1] // 2
    wide = np.concatenate([x[..., -half:], x, x[..., :half]], axis=-1)
    windows = np.lib.stride_tricks.sliding_window_view(wide, weight.shape[-1], axis=-1)
    return np.einsum("scpk,ock->sop", windows, weight, optimize=True) + bias[:, None]


class Classifier:
    """The five networks of one set of weights, with their calibration."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.n = int(arrays["n_networks"])

    def predict(self, profiles, dnu):
        """Mean and standard deviation of P(clump) over the networks."""
        x = np.atleast_2d(np.asarray(profiles, float))
        scale = (np.log10(np.atleast_1d(np.asarray(dnu, float))) - self.arrays["mean"]) / self.arrays["std"]
        out = []
        for k in range(self.n):
            layer = lambda name: (self.arrays[f"{k}_{name}_weight"], self.arrays[f"{k}_{name}_bias"])
            h = gelu(convolve(x[:, None], *layer("conv0")))
            h = gelu(convolve(h, *layer("conv1")))
            h = h.reshape(*h.shape[:2], -1, 2).max(-1)
            h = gelu(convolve(h, *layer("conv2")))
            h = np.column_stack([h.mean(-1), h.max(-1), scale])
            weight, bias = layer("dense0")
            h = gelu(h @ weight.T + bias)
            weight, bias = layer("dense1")
            out.append(expit(h @ weight.T + bias)[:, 0])
        return np.mean(out, 0), np.std(out, 0)

    def classify(self, profiles, dnu):
        """State, calibrated P(clump), and the mean and standard deviation of the networks."""
        a = self.arrays
        raw, spread = self.predict(profiles, dnu)
        p = np.interp(raw, a["calibration_x"], a["calibration_y"])
        state = np.where(p >= a["clump_above"], "RC", np.where(p <= a["branch_below"], "RGB", "uncertain"))
        return np.where(spread > a["largest_spread"], "uncertain", state), p, raw, spread


@lru_cache(maxsize=2)
def classifier(name):
    """Load the shipped weights, kepler or tess."""
    with np.load(Path(__file__).with_name("evolution.npz"), allow_pickle=False) as data:
        return Classifier({k.split("/", 1)[1]: data[k].astype(float) for k in data.files if k.startswith(name + "/")})
