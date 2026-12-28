"""A buoyancy glitch: a sharp structure in the core makes the periods of the gravity modes oscillate.

Workflow: the effect buoyancy_glitch of the stage extensions. glitch.py does the scan and the fit.

The star needs a dense series of gravity modes. With few of them the regular fit already allows smooth departures from the regular
series, and a glitch cannot be told from these.

Validation. 16 of 16 spectra with an injected glitch are detected on the red-giant branch and 10 of 16 in the clump. On the branch
the amplitudes scatter by 0.7-1.0 of their error (9 spectra).
"""

from dataclasses import dataclass

import numpy as np

from ..modes.model.physics import PI
from .effect import not_dense
from .glitch import Glitch


@dataclass(frozen=True)
class BuoyancyGlitch(Glitch):
    """A sharp structure in the buoyancy frequency of the core."""
    name, label, terms = "buoyancy_glitch", "buoyancy", ("buoyancy",)
    locations: tuple = (0.01, 0.50)  # scanned positions, as fractions of the buoyancy radius

    def unsuitable(self, model):
        return not_dense(model)

    def push(self, model, fit):
        a, p = fit["aux"], model.relation
        use = model.l == 1
        periods = 1e6 / (a["pattern"] * p.dpi)
        grid = np.arange(*self.locations, max(0.08 / np.ptp(periods[use]), 0.0005))
        t = 2 * PI * grid[:, None] * periods
        unit = np.where(use, p.amplitude(self.label) * a["zeta"] * a["pattern"] / periods, 0.0)
        return grid, unit, np.stack((np.sin(t), np.cos(t)), axis=-1)

    def phase_rate(self, model):
        return 2 * PI * 1e6 / (model.v * model.relation.dpi)
