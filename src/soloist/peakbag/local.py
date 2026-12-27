"""Compare a small window of the spectrum with and without a mode.

Workflow: evidence of the modes. detection.py builds a Window for every group of modes, with the prediction of predictive.py as
the prior, and calls `laplace` for every combination of present and absent modes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .spectrum import profiles


class Window:
    """The data around a group of modes, what the rest of the star adds there, and the prior. All hypotheses share it."""

    def __init__(self, predictor, targets, nuisance):
        m, fit = predictor.model, predictor.fit
        ids = targets + nuisance
        self.nt = len(targets)
        self.n = len(ids)
        bins, bg, self.mean, self.cov, self.posterior = predictor.window(ids)
        self.first, self.last = bins.start, bins.stop
        self.y = m.snr[bins]
        self.B = m.B[bins][:, bg]
        self.bg = np.exp(m.B[bins] @ fit["x"][m.bg])
        self.res = m.res
        idx = np.concatenate([np.flatnonzero(m.i == j) for j in ids])
        self.counts = np.array([np.count_nonzero(m.i == j) for j in ids])
        f, p, w = fit["state"][:, idx]
        lo = m.bin[m.starts[idx]]
        hi = m.bin[m.starts[idx + 1] - 1]
        grid = np.arange(self.first, self.last)
        self.delta = m.freq[bins][None, :] - f[:, None]
        self.power = np.exp(p)[:, None] * ((grid >= lo[:, None]) & (grid <= hi[:, None]))
        self.width = np.exp(w)[:, None]
        signal = profiles(self.delta, self.power, self.width, self.res, jac=False)
        self.fixed = np.maximum(0.0, fit["mu"][bins] - self.bg - signal.sum(axis=0))
        # Common normalization improves precision for small differences in log evidence.
        self.reference = np.sum(np.log(fit["mu"][bins]) + self.y / fit["mu"][bins])


class Hypothesis:
    """One combination of present and absent modes: bit j of mask says whether mode j is there. Absent modes have no parameters."""

    def __init__(self, window, mask):
        self.win = window
        active = np.array([j >= window.nt or bool(mask & 1 << j) for j in range(window.n)])
        keep = np.r_[np.repeat(active, 3), np.ones(window.B.shape[1], bool)]
        self.mean = window.mean[keep]
        self.chol = np.linalg.cholesky(window.cov[np.ix_(keep, keep)])
        self.dim = len(self.mean)
        self.k = 3 * active.sum()
        self.initial = np.linalg.solve(self.chol, -self.mean)
        comp = np.repeat(active, window.counts)
        self.delta, self.power, self.width = window.delta[comp], window.power[comp], window.width[comp]
        counts = window.counts[active]
        self.idx = np.repeat(np.arange(len(counts)), counts)
        self.starts = np.cumsum(counts) - counts

    def evaluate(self, x, grad=False):
        """ln L at x, relative to the full fit. With grad: -ln posterior, its gradient, and the derivatives of the spectrum.

        x has a standard normal prior.
        """
        w = self.win
        theta = self.mean + self.chol @ x
        bg = w.bg * np.exp(np.clip(w.B @ theta[self.k :], -50, 50)) if self.dim > self.k else w.bg
        mu = w.fixed + bg
        if self.k:
            df, dp, dw = theta[: self.k].reshape(-1, 3).T
            power, width = np.exp(np.clip([dp, dw], -60, 60))[:, self.idx, None]
            val = profiles(
                self.delta - df[self.idx, None], self.power * power, self.width * width, w.res, jac=grad
            )
            mu = mu + (val[0] if grad else val).sum(axis=0)
        loss = np.log(mu).sum() + (w.y / mu).sum() - w.reference
        if not grad:
            return -loss
        jac = np.empty((self.dim, len(mu)))
        if self.k:
            for j, v in enumerate((val[1], val[0], val[2])):
                jac[j : self.k : 3] = np.add.reduceat(v, self.starts, axis=0)
        if self.dim > self.k:
            jac[self.k :] = bg * w.B.T
        jac = self.chol.T @ (jac / mu)
        return loss + 0.5 * (x @ x), x + jac @ (1 - w.y / mu), jac


@dataclass
class Evidence:
    """ln of the evidence of a hypothesis, with its maximum, the Gaussian around it, and how the search ended."""
    logz: float
    centre: np.ndarray
    factor: np.ndarray
    status: str
    calls: int


def laplace(h):
    """The evidence of a hypothesis in the Laplace approximation, with the observed curvature. The search starts at the full fit."""
    if not h.dim:
        return Evidence(h.evaluate(h.initial), h.initial, h.chol, "ok", 1)
    eye = np.eye(h.dim)
    calls = 0

    def optimize(start):
        nonlocal calls
        jac = h.evaluate(start, True)[2]
        calls += 1
        scale = np.linalg.inv(np.linalg.cholesky(eye + jac @ jac.T)).T

        def objective(z):
            nonlocal calls
            calls += 1
            val, grad, _ = h.evaluate(start + scale @ z, True)
            return val, scale.T @ grad

        opt = minimize(
            objective,
            np.zeros(h.dim),
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1.0e-12, gtol=1.0e-5, maxiter=80),
        )
        centre = start + scale @ opt.x
        val, grad, jac = h.evaluate(centre, True)
        F = eye + jac @ jac.T
        # Central differences of the analytic gradient, scaled to the peak width.
        steps = 1.0e-4 / np.sqrt(F.diagonal())
        H = np.stack(
            [
                (h.evaluate(centre + e, True)[1] - h.evaluate(centre - e, True)[1]) / (2 * s)
                for e, s in zip(eye * steps, steps, strict=True)
            ]
        )
        calls += 1 + 2 * h.dim
        try:
            L = np.linalg.cholesky((H + H.T) / 2)
            status = "ok"
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(F)
            status = "nonpositive_curvature"
        factor = np.linalg.inv(L).T
        if np.linalg.norm(grad @ factor) > 0.03:
            status = "unconverged"
        if not np.isfinite(val) or not np.isfinite(factor).all():
            status = "nonfinite"
        # Gaussian prior normalizations cancel the Laplace volume constants.
        return val, Evidence(float(-val - np.log(L.diagonal()).sum()), centre, factor, status, calls)

    value, result = optimize(h.initial)
    prior = h.evaluate(np.zeros(h.dim))
    if result.status != "ok" or prior > -value + 0.1:
        alt, other = optimize(np.zeros(h.dim))
        if (other.status == "ok" and result.status != "ok") or (
            other.status == result.status and alt < value
        ):
            result = other
    # An absent peak can force a neighbour far from its all-present fit.
    # Refresh the scale once at that solution before flagging a failure.
    if result.status == "unconverged":
        _, retry = optimize(result.centre)
        if retry.status == "ok":
            result = retry
    result.calls = calls + 1
    return result
