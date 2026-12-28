"""What a model can contain, and the formulas that several modules need.

Workflow: the base of the model of the spectrum. fit/competition.py chooses a ModelSpec, and relation.py, roots.py and components.py
follow it.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import factorial, lpmv

PI = np.pi
SHARE = np.array([[factorial(l - m) / factorial(l + m) for m in range(4)] for l in range(4)])  # zero for m > l
LOG_Q_MIN, LOG_Q_MAX = np.log(0.0005), np.log(0.99)


def exponential_coupling(logq):
    """Coupling strength q, kept within its bounds, and its first and second derivative by the raw ln q.

    A hard limit would make the inertia jump. So the exponential is joined to its two plateaus by quadratic shoulders. More than
    0.04 in ln q away from the bounds it is exact.
    """
    width = 0.04
    lower = np.clip((logq - LOG_Q_MIN + width) / (2 * width), 0.0, 1.0)
    upper = np.clip((LOG_Q_MAX - logq + width) / (2 * width), 0.0, 1.0)
    value = np.where(lower < 1.0, LOG_Q_MIN + width * lower**2, logq)
    value = np.where(upper < 1.0, LOG_Q_MAX - width * upper**2, value)
    q, slope = np.exp(value), lower * upper
    shoulder = ((lower > 0) & (lower < 1)) * upper - ((upper > 0) & (upper < 1)) * lower
    return q, q * slope, q * (slope**2 + shoulder / (2 * width))


def number(row, name, default=0.0):
    """A value of a row as a number, or the default if it is missing."""
    x = row.get(name)
    return float(x) if x is not None and np.isfinite(x) else default


def visibility(l, m, cosi):
    """Share of the power of a multiplet in the component m, for l up to 3. The shares add up to one."""
    j = abs(m)
    return SHARE[l, j] * lpmv(j, l, np.clip(cosi, -1, 1)) ** 2


def ledoux(l):
    """Rotational splitting of a pure gravity mode of degree l, relative to that of a dipole."""
    return 2 * (1 - 1 / np.maximum(1, l * (l + 1)))


def phase_shift(y, q):
    """atan(q tan πy) in cycles, continuous through the gravity modes."""
    k = np.floor(y + 0.5)
    t = PI * (y - k)
    return k + np.arctan2(q * np.sin(t), np.cos(t)) / PI


@dataclass(frozen=True)
class ModelSpec:
    """What one fit contains: the type of every degree, and further effects. A glitch is absent if its position is zero.

    off        the degree has no modes in the model. Without radial modes, only the priors of the small separations tell where
               the radial ridge is.
    acoustic   one mode per order.
    mixed      dipoles and quadrupoles only. Either a dense series of gravity modes, where every azimuthal order couples by
               itself, or a few gravity modes near the periods of a regular series, counted from the first one.
    blended    one peak per order for all mixed modes, where they are too close to be told apart and only those near the
               acoustic mode are excited. The peak has its own width and no splitting. In a star with suppressed dipoles it is
               what is left of the acoustic mode, without mixed modes behind it.
    """

    l0: str = "acoustic"  # or off
    l1: str = "mixed"  # mixed, acoustic, blended or off
    l2: str = "acoustic"
    l3: str = "off"
    dense: bool = False
    magnetic: bool = False
    helium: float = 0.0
    convection: float = 0.0
    buoyancy: float = 0.0  # fraction of the buoyancy radius
    misaligned: bool = False  # the outer layers rotate about an axis of their own
    split_p: tuple = ()  # known from elsewhere, for example a surface period, and its error, in μHz
    iterations: int = 800

    @property
    def rotation(self):
        """How the multiplets of the model split."""
        kinds = {self.l1, self.l2, self.l3}
        if "mixed" in kinds:
            return "combs" if self.dense else "two_zone"
        return "uniform" if "acoustic" in kinds else "none"
