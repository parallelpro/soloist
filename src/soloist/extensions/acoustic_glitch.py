"""Acoustic glitches: the helium ionization zone and the base of the convection zone make the acoustic modes oscillate.

Workflow: two effects of the stage extensions, helium_glitch and convection_glitch. glitch.py does the scan and the fit.

Validation. 15 and 6 of 16 spectra with an injected helium glitch are detected on the red-giant branch and in the clump, and 29
and 16 of 30 for the convection zone. The amplitudes are 0.94-1.01 of the injected ones. The helium amplitudes scatter by 2 times
their error (9 spectra). Of 120 real branch stars 63 show helium, and 1 the convection zone beside it (12 if tested without
helium).
"""

from dataclasses import dataclass

import numpy as np

from ..modes.model.physics import PI
from ..modes.model.relation import damping
from .effect import beside
from .glitch import Glitch


@dataclass(frozen=True)
class AcousticGlitch(Glitch):
    """A sharp structure at some acoustic depth. The position is this depth in seconds."""
    depths: tuple = ()  # scanned acoustic depths, as fractions of the acoustic radius

    def push(self, model, fit):
        a, p = fit["aux"], model.relation
        grid = 0.5e6 / p.d * np.arange(*self.depths, 0.01)
        t = 4e-6 * PI * grid[:, None] * a["pattern"]
        unit = p.amplitude(self.label) * damping(self.label, a["pattern"] / model.v) * (1 - a["zeta"])
        return grid, unit, np.stack((np.sin(t), np.cos(t)), axis=-1)

    def phase_rate(self, model):
        return 4e-6 * PI * model.v

    def values(self, model, fit, candidate):
        found = super().values(model, fit, candidate)
        return found | dict(fraction=2e-6 * found["position"] * candidate.row["dnu"])


@dataclass(frozen=True)
class HeliumGlitch(AcousticGlitch):
    """The helium ionization zone."""
    name, label, terms = "helium_glitch", "helium", ("helium",)
    depths: tuple = (0.10, 0.45)


@dataclass(frozen=True)
class ConvectionGlitch(AcousticGlitch):
    """The base of the convection zone."""
    name, label, terms = "convection_glitch", "convection", ("convection",)
    depths: tuple = (0.45, 0.90)

    def fit(self, build):
        """Test it beside the helium glitch, if that improves the fit.

        Glitches at the fractions x and 1 - x of the acoustic radius move the modes of one degree alike. So a helium glitch alone would
        also gain here.
        """
        return super().fit(beside(build, HeliumGlitch()))
