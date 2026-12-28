"""Find starts for mixed quadrupoles: scan where their gravity modes can lie.

Workflow: stage peakbag. refine.py calls it for the models with mixed l = 2, from a fit with mixed dipoles.

The dipoles already give the period spacing. Still open are the phase of the quadrupole gravity modes and their coupling, both
within the priors that stellar models set. A fit cannot find them: a line narrower than a few bins feels a peak only from next
to it. So the fit stops near its start, with the side component of one mode on the peak of another. The scan goes through all
phases and couplings, and lets every quadrupole look for power within its own scatter.
"""

import numpy as np

from ..modes.fit.marginal import Multiplet
from ..modes.model.priors import PHASE_WIDTH, RATIO_WIDTH

PHASES = np.arange(-0.14, 0.141, 0.02)  # around the phase of stellar models, in orders
RATIOS = -np.log(2), 0.0, np.log(2)  # around their coupling, in ln
STARTS = 3  # phases that get a full fit. In eight subgiants the best of three came within 2.5 in score of the best of nine


def starts(model, x):
    """Starting coordinates for full fits, the best first. x holds the earlier fit of the dipoles and everything else."""
    quadrupoles = np.flatnonzero(model.l == 2)
    residuals = model.residuals.start + quadrupoles + model.n * np.arange(model.local_count)[:, None]
    x = x.copy()
    x[residuals] = 0.0
    found = []
    for phase in PHASES:
        trials = []
        for ratio in RATIOS:
            trial = x.copy()
            trial[model.params.index["g_phase2"]] = phase / model.params.step["g_phase2"]
            trial[model.params.index["coupling2"]] = ratio / model.params.step["coupling2"]
            gain, trial[residuals[0]] = _place(model, trial, quadrupoles)
            trials.append((gain - 0.5 * (phase / PHASE_WIDTH) ** 2 - 0.5 * (ratio / RATIO_WIDTH) ** 2, trial))
        found.append(max(trials, key=lambda t: t[0]))
    return [trial for _, trial in sorted(found, key=lambda t: -t[0])[:STARTS]]


def _place(model, x, quadrupoles):
    """What the quadrupoles gain together in ln L, averaged over their positions, and the best position of each.

    They are placed one after the other, those with the most power first. What one mode explains is not there for the next.
    """
    (f, power, width), aux, _ = model.state(x, True)
    power, width = np.exp(power), np.exp(width)
    lines = 2 / np.pi * power / (width + model.res)
    mu = model.background(x)
    for c in np.flatnonzero(model.l[model.i] != 2):
        mu = mu + lines[c] / (1 + ((model.freq - f[c]) * 2 / (width[c] + model.res)) ** 2)
    total, best = 0.0, np.zeros(len(quadrupoles))
    for k in np.argsort(aux["zeta"][quadrupoles]):
        j = quadrupoles[k]
        c = model.i == j
        mode = Multiplet(model, f[c], power[c], width[c], aux["sigma"][j])
        if len(mode.nu) < 3:
            continue
        rest = mu[mode.bins]
        gain = mode.likelihood(rest, mode.r) + np.sum(np.log(rest) + mode.y / rest)
        total += mode.average(gain)
        best[k] = mode.r[np.argmax(gain - 0.5 * mode.r**2)]
        mu[mode.bins] += mode.spectrum(best[k])
    return total, best
