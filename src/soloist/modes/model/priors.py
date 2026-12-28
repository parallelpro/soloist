"""Priors of the shared parameters.

Workflow: used in every mode fit, by components.py. The stage sampling can replace single ones (sampling/priors.py).

Every fit works in coordinates around its seed. The priors are on the physical parameters, not on the distance from the seed,
so they are the same for all fits of a star. Only the prior of the background depends on the data in the window, and that of
the frequencies on the frequency scale. The residuals of the single modes have standard normal priors.
"""

import numpy as np

from .relation import QUADRUPOLES
from .resonances import FIRST, FIRST_WIDTH

RATIO_WIDTH = 0.6  # of the coupling of the quadrupoles over that of the dipoles, in ln
PHASE_WIDTH = 0.07  # of the phase of their gravity modes less that of the dipoles, in orders


class PatternPrior:
    """The prior in the coordinates x of a model. The physical residual of every parameter is A x + b, with unit width."""

    def __init__(self, model):
        p, params = model.relation, model.params
        self.scale = np.ones(model.ndim)
        self.bias = np.zeros(model.ndim)
        self.limit = np.full(model.ndim, 10.0)
        self.log_volume = 0.0

        def normal(key, start, mean, sd, unit=1.0):
            """Mean and width of a parameter that starts at start, in units of which its step is given."""
            if key not in params:
                return
            i, step = params.index[key], params.step[key] * unit
            self.scale[i] = step / sd
            self.bias[i] = (start - mean) / sd
            self.log_volume += np.log(step / sd)

        def phase(key):
            # Unit density on one cycle. The root chart covers a local
            # neighbourhood only. Do not sum scores from overlapping charts.
            if key in params:
                self.scale[params.index[key]] = 0.0
                self.log_volume += np.log(params.step[key] * np.sqrt(2 * np.pi))

        phase("ridge")
        phase("g_phase")
        # Broad half-normal on positive large separation in microhertz.
        normal("spacing", p.d, 0, 200, unit=p.d)
        self.log_volume += np.log(2.0)
        normal("curvature", 2 * p.c / p.d, 0.003, 0.008, unit=2)
        normal("offset1", p.offset[1] - 0.5, -0.02, 0.04)
        normal("offset2", p.offset[2], -0.10, 0.04)
        normal("offset3", p.offset[3], 0.28, 0.08)
        normal("slope1", p.slope, 0, 0.01)
        normal("curv1", p.d01_curv, 0, 0.001)
        if p.resonances is not None:
            self.bias[p.resonances.indices] = p.resonances.bias
        # Order counted from the first gravity mode: phase and spacing are tied.
        self.first = None
        if p.absolute:
            self.first = [(params.index[k], params.step[k]) for k in ("g_phase", "g_spacing")], 1e6 / (p.v * p.dpi), p.eg
            self.log_volume -= np.log(FIRST_WIDTH * np.sqrt(2 * np.pi))
        if p.any_mixed:
            normal("g_spacing", np.log(p.dpi), np.log(200), 1.0)
            # Local numerical trust region, separate from the statistical
            # width. Crossing more orders requires a different root chart.
            self.limit[params.index["g_spacing"]] = 100.0
        normal("g_phase2", QUADRUPOLES[1], QUADRUPOLES[1], PHASE_WIDTH)
        for l in p.nonradial:
            if p.mixed[l]:
                if l == 2:
                    normal("coupling2", np.log(p.q[2] / p.q[1]), np.log(QUADRUPOLES[0]), RATIO_WIDTH)
                else:
                    normal(f"coupling{l}", np.log(p.q[l]), np.log((0.0, 0.18, 0.0, 0.015)[l]), 0.9)
                normal(f"q_slope{l}", p.qs if l == 1 else 0, 0, 3.0)
        # A tiny Fisher floor stabilizes the two flat phase directions when
        # the observed spectrum contains no measurable phase information.
        self.precision = np.maximum(self.scale**2, 1e-10)

    def _first(self, x):
        """The prior on the phase of the first gravity mode, for a star with few of them: residual and two derivatives."""
        ((i, a), (j, b)), periods, eps = self.first
        r = eps + a * x[i] + periods * np.expm1(-b * x[j]) - FIRST
        return i, j, r / FIRST_WIDTH, a / FIRST_WIDTH, -b * periods * np.exp(-b * x[j]) / FIRST_WIDTH

    def loss(self, x):
        """-ln prior at x, up to a constant."""
        r = self.scale * x + self.bias
        if self.first is None:
            return 0.5 * (r @ r)
        return 0.5 * (r @ r + self._first(x)[2] ** 2)

    def gradient(self, x):
        """Its gradient."""
        g = self.scale * (self.scale * x + self.bias)
        if self.first is not None:
            i, j, r, a, b = self._first(x)
            g[i] += r * a
            g[j] += r * b
        return g

    def matrix(self, x):
        """The part of the prior in the Fisher matrix."""
        out = np.diag(self.precision)
        if self.first is not None:
            i, j, _, a, b = self._first(x)
            out[np.ix_([i, j], [i, j])] += np.outer((a, b), (a, b))
        return out
