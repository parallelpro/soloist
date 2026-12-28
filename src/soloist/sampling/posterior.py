"""The density that is sampled, and what a draw from it says about the star.

Workflow: stage sampling. sample.py makes a Posterior from the fit and gives its density to chains.py.
"""

import copy

import numpy as np

from ..config import SAMPLED
from ..modes.fit import scatter
from ..modes.model.regimes import Unfit
from ..modes.results import amplitude, physical_values
from .priors import PhysicalPrior

ERRORS = ValueError, ArithmeticError, np.linalg.LinAlgError
CYCLE = {"eps_g": 1.0, "helium_phase": 2 * np.pi, "convection_phase": 2 * np.pi, "buoyancy_phase": 2 * np.pi}
MODES = "fc", "amp", "gamma", "split"


class Posterior:
    """Likelihood and priors of the shared parameters and of the residuals of all modes together.

    The fit integrates the residuals out with a Gaussian approximation to find the scatter of the modes. Here they are drawn like
    everything else. What is left of assumptions is the model with its mode labels, and the fixed shape of the background.

    The sampler has its own coordinates. A residual is in units of the scatter of its kind. If the data fix the mode, this residual has
    to change whenever the scatter changes, which makes a chain slow. So it is drawn in units of the scatter of the fit, to the extent
    that the data and not the scatter decide on it: r = r' exp(-w Δ), where Δ is the change of ln(scatter) and w the part of the
    information on r that comes from the data.
    """

    def __init__(self, model, fit, priors):
        self.model = copy.copy(model)
        self.model.prior = self.prior = PhysicalPrior(model, priors)
        self.origin = fit["x"]
        if outside := self.prior.outside(self.origin):
            raise Unfit(f"the fit lies outside of the prior of {', '.join(outside)}")
        # The modes first: their positions depend on the shared parameters, and not the other way round.
        r = np.arange(model.ndim)[model.residuals]
        self.order = np.r_[r, np.setdiff1d(np.arange(model.ndim), r)]
        self.scatter, by = scatter.coordinates(model)
        share = scatter.correction(fit["F"][model.residuals, model.residuals], by)[3].diagonal()
        self.tied = share[:, None] * by  # w Δ for a unit of every coordinate of the scatter
        self.shared = model.ndim - len(r)
        self.fitted = self.values(self.origin, unwrap=False)

    def scale(self, F):
        """Inverse root of the information matrix F, upper triangular in the order of the sampler."""
        turn = np.eye(len(F))
        turn[self.model.residuals, self.scatter] = -self.origin[self.model.residuals, None] * self.tied
        F = (turn.T @ F @ turn)[np.ix_(self.order, self.order)]
        return np.linalg.inv(np.linalg.cholesky(0.5 * (F + F.T))).T

    def coordinates(self, y):
        """From the coordinates of the sampler to those of the model, along the last axis."""
        x = np.empty_like(y)
        x[..., self.order] = y
        x[..., self.model.residuals] *= np.exp(-(x[..., self.scatter] - self.origin[self.scatter]) @ self.tied.T)
        return x

    def density(self, y):
        """-ln posterior and its gradient, in the coordinates of the sampler."""
        x, r = self.coordinates(y), self.model.residuals
        if np.any(abs(x) > self.prior.limit):
            return np.inf, None
        try:
            with np.errstate(divide="ignore", invalid="ignore"):  # not finite where the prior ends
                u, g = self.model.gradient(x)
        except ERRORS:
            return np.inf, None
        if not (np.isfinite(u) and np.isfinite(g).all()):
            return np.inf, None
        change = x[self.scatter] - self.origin[self.scatter]
        g[self.scatter] += (1 - g[r] * x[r]) @ self.tied
        g[r] *= np.exp(-self.tied @ change)
        return float(u + np.sum(self.tied @ change)), g[self.order]

    def values(self, x, unwrap=True):
        """The parameters of the star by name. Phases are given within half a cycle of the fit, so that no posterior is cut in two."""
        model = self.model
        row = physical_values(model, x) | self._laws(x)
        for name in ("helium", "convection"):
            if name + "_sin" in row:
                waves = row[name + "_sin"], row[name + "_cos"]
                row[name + "_amplitude"], row[name + "_phase"] = np.hypot(*waves), np.arctan2(*waves[::-1])
        if model.spec.misaligned:
            ce, _, cosb = (float(np.squeeze(v)) for v in model.axes(x))
            row["incl_p"], row["obliquity"] = np.rad2deg(np.arccos(np.clip((ce, cosb), -1, 1)))
        row = {k: float(row[k]) for k in SAMPLED if k in row and np.isfinite(row[k])}
        if unwrap:
            for key in CYCLE.keys() & row.keys():
                row[key] -= CYCLE[key] * np.rint((row[key] - self.fitted[key]) / CYCLE[key])
        return row

    def _laws(self, x):
        """The shared laws: power, width and position of the envelope, linewidths, and the powers relative to a radial mode."""
        m, params = self.model, self.model.params

        def change(name):
            return float(np.squeeze(params.change(name, x)))

        usual = {l: np.exp(m.usual_power[l] - m.usual_power[0]) for l in m.relation.nonradial if f"visibility{l}" in params}
        return dict(power=float(np.exp(m.usual_power[0] + change("log_power"))), width=float(np.exp(m.width0 + change("log_width"))), width_slope=3 + change("width_slope"),
                    envelope_center=m.v + m.env * change("envelope_center"), envelope_width=m.env * np.exp(change("envelope_width"))
                    ) | {f"visibility{l}": usual[l] * np.exp(change(f"visibility{l}")) for l in usual}

    def modes(self, x):
        """Frequency, amplitude, linewidth and splitting of every mode, shape (quantity, mode)."""
        a = self.model.state(x, True)[1]
        split = np.where(self.model.single, np.nan, a["split"])
        return np.stack([a["fc"], amplitude(self.model, a["fc"], a["power"]), a["gamma"], split])
