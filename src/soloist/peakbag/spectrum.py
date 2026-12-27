"""Compare the model with the spectrum: likelihood, gradient and Fisher matrix.

Workflow: used in every mode fit. model.py gives the components, this module adds them up as Lorentzians on the background.
inference.py maximises the result.

A bin of a power spectrum follows an exponential distribution around the mean spectrum.
"""

from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix, hstack

from .model import StellarModel


BLOCK = 512  # bins in one product of the Fisher matrix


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


class Likelihood(StellarModel):
    """A StellarModel with its spectrum. Every component is computed only in the bins near it."""

    prior = None  # set by the caller, see priors.PatternPrior

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Fixed support keeps the objective smooth and uses exactly the same data for every candidate.
        f = self.roots.nu[self.i]
        radius = np.maximum(0.4 * self.d, 12 * self.base_width) + np.abs(self.m) * 0.04 * self.d
        lower = np.searchsorted(self.freq, f - radius)
        upper = np.searchsorted(self.freq, f + radius)
        if np.any(upper <= lower):
            raise ValueError("a predicted mode has no bins in its profile window")
        self.lower, self.upper = lower, upper
        self.starts = np.r_[0, np.cumsum(upper - lower)]
        self.bin = np.concatenate([np.arange(a, b) for a, b in zip(lower, upper, strict=True)])
        self.comp = np.repeat(np.arange(len(f)), upper - lower)
        self.local_freq = self.freq[self.bin]

    @cached_property
    def windows(self):
        """The frequencies near every component, working space for gradient(), and their place in the spectrum."""
        room = np.empty((2, self.starts[-1]))
        return [(self.freq[b], *room[:, a : a + b.stop - b.start], b)
                for a, b in zip(self.starts, map(slice, self.lower, self.upper))]

    def evaluate(self, x):
        """-ln L without the prior, and the mean spectrum."""
        f, lp, lw = self.state(x)
        i = self.comp
        profile = profiles(self.local_freq - f[i], np.exp(lp)[i], np.exp(lw)[i], self.res, jac=False)
        mu = np.exp(self.B @ x[self.bg]) + np.bincount(self.bin, profile, minlength=len(self.freq))
        return np.sum(np.log(mu) + self.snr / mu), mu

    def gradient(self, x):
        """-ln posterior and its gradient.

        With u = 1 / (1 + t²) a profile is A u, and its derivatives by centre and ln width follow from t u² and u - 2 u². Every component
        stays in the cache of the processor, and three dot products give its part of the gradient.
        """
        (f, lp, lw), _, ds = self.state(x, True)
        width = np.exp(lw)
        scale = 2 / (width + self.res)
        height = np.exp(lp) * scale / np.pi
        bg = np.exp(self.B @ x[self.bg])
        mu = bg.copy()
        for (nu, t, u, b), f0, s, h in zip(self.windows, f.tolist(), scale.tolist(), height.tolist(), strict=True):
            np.subtract(nu, f0, out=t)
            t *= s
            np.multiply(t, t, out=u)
            u += 1.0
            np.reciprocal(u, out=u)
            mu[b] += h * u
        ratio = self.snr / mu
        loss = np.sum(np.log(mu)) + ratio.sum()
        score = (1 - ratio) / mu
        partial = np.empty((3, len(f)))
        for i, (_, t, u, b) in enumerate(self.windows):
            y = score[b]
            one = u @ y
            u *= u
            two = u @ y
            u *= y
            partial[:, i] = t @ u, one, one - 2 * two
        partial *= height
        partial[0] *= 2 * scale
        partial[2] *= 0.5 * scale * width
        n = self.global_count
        gradient = np.empty_like(x)
        gradient[:n] = np.tensordot(ds[:n], partial, axes=2)
        for k in range(self.local_count):
            gradient[n + k * self.n : n + (k + 1) * self.n] = np.bincount(self.i, ds[n + k, k] * partial[k], minlength=self.n)
        gradient[self.bg] = self.B.T @ (bg * score)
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
        bg = np.exp(self.B @ x[self.bg])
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
        i = self.comp
        profile, df, dw = profiles(self.local_freq - f[i], np.exp(lp)[i], np.exp(lw)[i], self.res)
        parts = [
            csr_matrix((a / mu[self.bin], self.bin, self.starts), shape=(len(f), len(mu))).T for a in (df, profile, dw)
        ]
        bg = np.exp(self.B @ x[self.bg])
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
        bg = np.exp(self.B @ x[self.bg])
        mu = bg.copy()
        for f0, s, h, lo, hi in zip(f.tolist(), scale.tolist(), height.tolist(), self.lower.tolist(), self.upper.tolist(), strict=True):
            t = self.freq[lo:hi] - f0
            t *= s
            t *= t
            t += 1.0
            mu[lo:hi] += np.divide(h, t, out=t)
        loss = np.sum(np.log(mu) + self.snr / mu)
        F = self.prior.matrix(x)
        # Factors of the three derivatives of every profile that do not depend on the bin.
        ds = ds * height * np.stack((2 * scale, np.ones_like(scale), 0.5 * scale * width))
        if weight is not None:
            ds *= np.sqrt(weight)[self.i]
        chain = self.chain(ds)
        sky = (bg / mu)[:, None] * self.B
        F[self.bg, self.bg] += sky.T @ sky
        for first in range(0, len(bg), BLOCK):
            b = slice(first, first + BLOCK)
            use = np.flatnonzero((self.lower < first + BLOCK) & (self.upper > first))
            if not len(use):
                continue
            t = self.freq[b] - f[use, None]
            t *= scale[use, None]
            shape = 1 / (1 + t * t)
            u = shape / mu[b]
            for k in np.flatnonzero((self.lower[use] > first) | (self.upper[use] < first + u.shape[1])):
                u[k, : max(self.lower[use[k]] - first, 0)] = u[k, self.upper[use[k]] - first :] = 0
            shape *= u
            t *= shape
            rows = chain[np.concatenate((use, use + len(f), use + 2 * len(f)))]
            to = np.flatnonzero(rows.any(axis=0))
            D = rows[:, to].T @ np.vstack((t, u, u - 2 * shape))
            F[np.ix_(to, to)] += D @ D.T
            cross = D @ sky[b]
            F[to, self.bg] += cross
            F[self.bg, to] += cross.T
        return loss, mu, F
