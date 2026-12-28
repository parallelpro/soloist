"""Compare the model with the spectrum: likelihood, gradient and Fisher matrix.

Workflow: used in every mode fit. components.py gives the components, this module adds them up as Lorentzians on the background.
fit/inference.py maximises the result.

A bin of a power spectrum follows an exponential distribution around the mean spectrum.
"""

import numpy as np
from scipy.sparse import csr_matrix, hstack

from ...compiled import compiled
from .components import StellarModel

BLOCK = 256, 4096  # least and most bins in one product of the Fisher matrix


def profiles(delta, power, width, res, jac=True):
    """Lorentzian of integrated power and FWHM (plus the resolution). With jac also its derivatives by centre and ln width."""
    g = width + res
    t = 2 * delta / g
    shape = 1 / (1 + t * t)
    value = 2 / np.pi * power / g * shape
    if not jac:
        return value
    dt = -value * 2 * t * shape
    return value, -2 * dt / g, (-value - t * dt) * width / g


# The loops over the bins. Line c is height / (1 + t²) with t = (freq - centre) scale, in the bins lower to upper. scale is 2 / FWHM.


@compiled("lower")
def add_lines(freq, lower, upper, centre, height, scale, mean):
    """Add the lines to the spectrum in mean."""
    for lo, hi, f, h, s in zip(*(a.tolist() for a in (lower, upper, centre, height, scale)), strict=True):
        t = freq[lo:hi] - f
        t *= s
        t *= t
        t += 1.0
        mean[lo:hi] += np.divide(h, t, out=t)


@compiled("freq lower")
def compare_lines(freq, power, lower, upper, centre, height, scale, mean, score, sums) -> float:
    """-ln L of the observed power for the lines on top of the background in mean, and what its gradient needs.

    Adds the lines to mean. Writes the derivative of -ln L by the mean of every bin into score, and for every line the sums of
    score times t u², u and u² into sums, with u = 1 / (1 + t²).
    """
    lines = []
    for lo, hi, f, h, s in zip(*(a.tolist() for a in (lower, upper, centre, height, scale)), strict=True):
        t = freq[lo:hi] - f
        t *= s
        u = t * t
        u += 1.0
        np.reciprocal(u, out=u)
        mean[lo:hi] += h * u
        lines.append((t, u, slice(lo, hi)))
    ratio = power / mean
    np.divide(1 - ratio, mean, out=score)
    for c, (t, u, b) in enumerate(lines):
        y = score[b]
        second = u @ y
        u *= u
        third = u @ y
        u *= y
        sums[:, c] = t @ u, second, third
    return float(np.sum(np.log(mean)) + ratio.sum())


@compiled("lower freq")
def line_slopes(freq, mean, lower, upper, centre, scale, first, slopes):
    """Derivatives of the lines over the mean spectrum, for the bins from `first` on: t u², u and u - 2 u²."""
    t = freq - centre[:, None]
    t *= scale[:, None]
    shape = 1 / (1 + t * t)
    u = shape / mean
    for k in np.flatnonzero((lower > first) | (upper < first + len(freq))):
        u[k, : max(lower[k] - first, 0)] = u[k, max(upper[k] - first, 0) :] = 0
    shape *= u
    slopes[0], slopes[1], slopes[2] = t * shape, u, u - 2 * shape


class Likelihood(StellarModel):
    """A StellarModel with its spectrum. Every component is computed only in the bins near it."""

    prior = None  # set by the caller, see priors.PatternPrior

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Fixed support keeps the objective smooth and uses exactly the same data for every candidate.
        f = self.roots.nu[self.i]
        radius = np.maximum(0.4 * self.d, 12 * self.base_width) + np.abs(self.m) * 0.04 * self.d
        self.lower = np.searchsorted(self.freq, f - radius)
        self.upper = np.searchsorted(self.freq, f + radius)
        if np.any(self.upper <= self.lower):
            raise ValueError("a predicted mode has no bins in its profile window")

    def background(self, x):
        """The spectrum without modes, relative to the fitted background."""
        return np.exp(0.10 * x[self.bg])[self.section]

    def add(self, mean, f, lp, lw, use=slice(None)):
        """Add components with these frequencies, ln powers and ln widths to a spectrum. Returns it."""
        scale = 2 / (np.exp(lw[use]) + self.res)
        add_lines(self.freq, self.lower[use], self.upper[use], f[use], np.exp(lp[use]) * scale / np.pi, scale, mean)
        return mean

    def evaluate(self, x):
        """-ln L without the prior, and the mean spectrum."""
        mu = self.add(self.background(x), *self.state(x))
        return np.sum(np.log(mu) + self.snr / mu), mu

    def gradient(self, x):
        """-ln posterior and its gradient."""
        (f, lp, lw), _, ds = self.state(x, True)
        width = np.exp(lw)
        scale = 2 / (width + self.res)
        height = np.exp(lp) * scale / np.pi
        bg = self.background(x)
        score, partial = np.empty_like(bg), np.empty((3, len(f)))
        loss = compare_lines(self.freq, self.snr, self.lower, self.upper, f, height, scale, bg.copy(), score, partial)
        partial[2] = partial[1] - 2 * partial[2]
        partial *= height
        partial[0] *= 2 * scale
        partial[2] *= 0.5 * scale * width
        n = self.global_count
        gradient = np.empty_like(x)
        gradient[:n] = np.tensordot(ds[:n], partial, axes=2)
        for k in range(self.local_count):
            gradient[n + k * self.n : n + (k + 1) * self.n] = np.bincount(self.i, ds[n + k, k] * partial[k], minlength=self.n)
        gradient[self.bg] = 0.10 * np.bincount(self.section, bg * score)
        return loss + self.prior.loss(x), gradient + self.prior.gradient(x)

    def chain(self, ds):
        """From derivatives by frequency, ln power and ln width of all components, one after the other, to those by every parameter."""
        n, nc = self.global_count, ds.shape[-1]
        out = np.zeros((3 * nc, self.ndim))
        out[:, :n] = ds[:n].reshape(n, -1).T
        for k in range(self.local_count):
            out[k * nc + np.arange(nc), n + k * self.n + self.i] = ds[n + k, k]
        return out

    def detection(self, x):
        """What the evidence of the modes needs. design() makes the matrix."""
        state, aux, ds = self.state(x, True)
        loss, mu, F = self.information(x)
        f, lp, lw = state
        T = self.chain(ds)
        width = np.exp(lw) + self.res
        height = 2 / np.pi * np.exp(lp) / width
        bg = self.background(x)
        gain = np.zeros(self.n)
        first = np.searchsorted(self.i, np.arange(self.n + 1))
        for j in range(self.n):
            parts = range(first[j], first[j + 1])
            lo, hi = min(self.lower[c] for c in parts), max(self.upper[c] for c in parts)
            own = np.zeros(hi - lo)
            for c in parts:
                a, b = self.lower[c], self.upper[c]
                own[a - lo : b - lo] += height[c] / (1 + ((self.freq[a:b] - f[c]) * (2 / width[c])) ** 2)
            here, y = mu[lo:hi], self.snr[lo:hi]
            null = np.where(own > 0, np.maximum(bg[lo:hi], here - own), here)
            gain[j] = np.sum(np.log(null / here) + y * (1 / null - 1 / here))
        return loss, mu, F, T, state, aux, gain

    def design(self, x, state, mu):
        """The factors of the Fisher matrix bin by bin, to take a window out of a fit."""
        f, lp, lw = state
        starts = np.r_[0, np.cumsum(self.upper - self.lower)]
        bins = np.concatenate([np.arange(a, b) for a, b in zip(self.lower, self.upper, strict=True)])
        i = np.repeat(np.arange(len(f)), self.upper - self.lower)
        profile, df, dw = profiles(self.freq[bins] - f[i], np.exp(lp)[i], np.exp(lw)[i], self.res)
        parts = [csr_matrix((a / mu[bins], bins, starts), shape=(len(f), len(mu))).T for a in (df, profile, dw)]
        bg = self.background(x)
        return hstack([*parts, csr_matrix(bg[:, None] * self.B / mu[:, None])], format="csr")

    def information(self, x, weight=None):
        """-ln L, mean spectrum and expected Fisher matrix. weight scales the information of every mode.

        The bins are taken in blocks. Within one, the derivatives by the components are first added up to those by the parameters, which
        keeps the products small.
        """
        (f, lp, lw), _, ds = self.state(x, True)
        width = np.exp(lw)
        scale = 2 / (width + self.res)
        height = np.exp(lp) * scale / np.pi
        bg = self.background(x)
        mu = self.add(bg.copy(), f, lp, lw)
        loss = np.sum(np.log(mu) + self.snr / mu)
        F = self.prior.matrix(x)
        # Factors of the three derivatives of every profile that do not depend on the bin.
        ds = ds * height * np.stack((2 * scale, np.ones_like(scale), 0.5 * scale * width))
        if weight is not None:
            ds *= np.sqrt(weight)[self.i]
        chain = self.chain(ds)
        sky = (bg / mu)[:, None] * self.B
        F[self.bg, self.bg] += sky.T @ sky
        # As long as a window: few lines then reach only a part of a block.
        length = int(np.clip(np.median(self.upper - self.lower), *BLOCK))
        for first in range(0, len(bg), length):
            b = slice(first, first + length)
            use = np.flatnonzero((self.lower < first + length) & (self.upper > first))
            if not len(use):
                continue
            slopes = np.empty((3, len(use), len(mu[b])))
            line_slopes(self.freq[b], mu[b], self.lower[use], self.upper[use], f[use], scale[use], first, slopes)
            rows = chain[np.concatenate((use, use + len(f), use + 2 * len(f)))]
            to = np.flatnonzero(rows.any(axis=0))
            D = rows[:, to].T @ slopes.reshape(len(rows), -1)
            F[np.ix_(to, to)] += D @ D.T
            cross = D @ sky[b]
            F[to, self.bg] += cross
            F[self.bg, to] += cross.T
        return loss, mu, F
