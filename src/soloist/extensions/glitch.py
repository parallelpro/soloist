"""The test for a glitch: scan its position, fit the best ones, refine.

Workflow: stage extensions. acoustic_glitch.py and buoyancy_glitch.py define the physics of their glitches, this module does the
rest.

A glitch has two amplitudes, of its sine and cosine, and one position. The position is scanned with everything else held at the
adopted fit. The best positions get short fits, and the best of these full ones. The score of a glitch is averaged over the scanned
positions, so a wide search does not count as evidence.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ..modes.fit import splitting
from ..modes.fit.inference import optimize
from ..modes.model.physics import PI
from .effect import FULL, SHORT, Effect, best, inside

PLACES = 6  # positions of a scan with a short fit
BEGIN = 20  # its number of steps
LARGEST = 5.0  # largest scanned amplitude, in units of its prior width


@dataclass(frozen=True)
class Glitch(Effect):
    """An effect with a position and two amplitudes. A glitch must define push and phase_rate."""

    label: ClassVar[str]  # of its position in a ModelSpec and of its amplitudes

    def push(self, model, fit):
        """The positions to scan, and how a glitch moves the modes.

        Returns the positions, the largest shift of every mode in μHz for a glitch of unit amplitude, and its sine and cosine for every
        position and mode, shape (positions, modes, 2).
        """
        raise NotImplementedError

    def phase_rate(self, model):
        """By how much the phase of the glitch at νmax changes per unit of its position."""
        raise NotImplementedError

    def fit(self, build):
        model, fit = build.model, build.fit
        grid, unit, direction = self.push(model, fit)
        gain, amplitudes = _scan(model, fit, unit, direction)
        scan = pd.DataFrame({"position": grid, "gain": gain})
        starts = []
        for i in _peaks(gain)[:PLACES]:
            new, x = build(**{self.label: float(grid[i])})
            push = unit[:, None] * direction[i] @ amplitudes[i]
            if not starts:
                starts.append((new, x))  # A weak glitch can also grow from the regular fit as it is.
            starts.append((new, _transfer(new, x, push, amplitudes[i], self.label, model, fit)))
        begun = [(optimize(new, initial=x, iterations=BEGIN), new) for new, x in starts]
        starts = [(new, short["x"]) for short, new in sorted(begun, key=lambda b: -b[0]["score"])[:FULL]]
        # Average the evidence over the positions, each as likely before the fit.
        occam = float(logsumexp(gain) - gain.max() - np.log(len(gain)))
        (model, fit), error = best(starts), np.nan
        if fit["converged"] and fit["score"] + occam > build.fit["score"]:
            model, fit, error = self.settle(build, model, fit, grid)
        return self.outcome(build, model, fit, occam, scan, **({"e_position": error} if fit["converged"] else {}))

    def values(self, model, fit, candidate):
        x, W = fit["x"], fit["errors"]
        i, j = (model.params.index[self.label + wave] for wave in ("_sin", "_cos"))
        size, unit = np.hypot(x[i], x[j]), model.relation.amplitude(self.label)
        spread = np.linalg.norm((x[i] * W[i] + x[j] * W[j]) / max(size, 1e-9))
        return dict(position=getattr(model.spec, self.label), amplitude=unit * size, e_amplitude=unit * spread,
                    phase=float(np.arctan2(x[j], x[i])))

    def settle(self, build, model, fit, grid):
        """Move the position to its best value within the scanned range. Returns the model, its fit, and the error of the position."""
        step = float(2 * np.median(np.diff(grid)))
        keys = [model.params.index[self.label + k] for k in ("_sin", "_cos")]
        tried = {}

        def at(position, x, turn):
            new, _ = build(**{self.label: position})
            # Keep the phase at νmax while the position changes.
            x, (a, b) = x.copy(), x[keys]
            x[keys] = a * np.cos(turn) + b * np.sin(turn), b * np.cos(turn) - a * np.sin(turn)
            if new.ids.tolist() != model.ids.tolist():
                raise ValueError("mode labels changed with the glitch position")
            found = optimize(new, initial=x, iterations=SHORT)
            tried[position] = found["score"]
            return new, found

        rate = self.phase_rate(model)
        here = getattr(model.spec, self.label)
        tried[here], wide = fit["score"], step
        for _ in range(3):
            for sign in (1, -1):
                there = here + sign * step
                if there in tried or not grid[0] <= there <= grid[-1]:
                    continue
                new, found = at(there, fit["x"], sign * step * rate)
                if tried[there] > fit["score"]:
                    model, fit, here = new, found, there
                    break
            else:
                step /= 2
        if not fit["converged"]:
            fit = optimize(model, initial=fit["x"])
        # The error follows from the curvature over all positions tried within two of the first steps.
        x, y = np.array([(p - here, s) for p, s in tried.items() if abs(p - here) <= 2.1 * wide]).T / [[wide], [1.0]]
        curve = np.polyfit(x, y, 2)[0] if len(x) > 3 else 0.0
        return model, fit, float(wide * np.sqrt(-0.5 / curve)) if curve < 0 else np.nan


def _peaks(gain):
    """Indices of the local maxima of a scan, the best first."""
    padded = np.r_[-np.inf, gain, -np.inf]
    top = np.flatnonzero((padded[1:-1] >= padded[:-2]) & (padded[1:-1] > padded[2:]))
    return top[np.argsort(-gain[top])]


def _scan(model, fit, unit, direction):
    """Gain in ln L at every position, averaged over amplitude and phase, and the best two amplitudes there.

    unit and direction are those of Glitch.push. A strong glitch moves narrow modes by many linewidths, and the regular fit loses them.
    So the scan goes back to the spectrum: for every mode by itself it takes the gain as a function of the shift from the smooth
    pattern, and adds these up along each possible glitch.
    """
    steps = np.arange(-LARGEST, LARGEST + 0.05, 0.1)
    moving = np.flatnonzero(unit > 1e-9)
    curves = _displacements(model, fit, unit, moving, steps)
    size, phase = np.meshgrid(np.arange(0.25, LARGEST, 0.25), np.linspace(0, 2 * PI, 16, endpoint=False), indexing="ij")
    pair = np.column_stack(((size * np.cos(phase)).ravel(), (size * np.sin(phase)).ravel()))
    # Standard normal amplitudes, on a polar grid.
    prior = np.log(pair[:, 0] ** 2 + pair[:, 1] ** 2) / 2 - 0.5 * np.sum(pair**2, axis=1)
    prior -= logsumexp(prior)
    prior -= np.sum(curves[:, len(steps) // 2])  # relative to no glitch
    gain, best = np.empty(len(direction)), np.empty((len(direction), 2))
    rows = np.arange(len(moving))
    for k, d in enumerate(direction):
        at = np.rint((pair @ d[moving].T + LARGEST) / 0.1).astype(int).clip(0, len(steps) - 1)
        total = curves[rows, at].sum(axis=1) + prior
        gain[k], best[k] = logsumexp(total), pair[np.argmax(total)]
    return gain, best


def _displacements(model, fit, unit, moving, steps):
    """Gain of every single mode as a function of its shift, with powers and widths from the shared laws."""
    x = fit["x"].copy()
    x[model.residuals] = 0.0
    f, lp, lw = model.state(x)
    model.roots.forget()
    power, width = np.exp(lp), np.exp(lw) + 2 * model.res
    inside = np.zeros(model.n, bool)
    inside[moving] = True
    # The spectrum without the moving modes, which keep their fitted places otherwise.
    f1, lp1, lw1 = fit["state"]
    base = model.background(fit["x"]) + splitting._spectrum(model, f1, lp1, lw1, ~inside[model.i])
    curves = np.zeros((len(moving), len(steps)))
    for row, j in enumerate(moving):
        # The components of a mode move together. In the clump they overlap, and one by one they would count a peak several times.
        use = np.flatnonzero((model.i == j) & (power / width > 0.02))
        if not len(use):
            continue
        reach = unit[j] * LARGEST + 6 * width[use].max()
        b = slice(*np.searchsorted(model.freq, (f[use].min() - reach, f[use].max() + reach)))
        t = 2 * (model.freq[b, None] - f[use] - steps[:, None, None] * unit[j]) / width[use]
        new = base[b] + (2 / PI * power[use] / width[use] / (1 + t * t)).sum(axis=-1)
        curves[row] = np.sum(np.log(base[b] / new) + model.snr[b] * (1 / base[b] - 1 / new), axis=1)
    return curves


def _transfer(new, x, push, amplitudes, label, model, fit):
    """The start of a full fit: the glitch at its scanned amplitudes, and the residuals of the modes without it.

    The regular fit has widened the scatter of the frequencies to hold the signal. If the residuals stayed, scatter and glitch would
    share the signal, and the amplitude would come out too low.
    """
    x = x.copy()
    r = fit["x"][model.residuals].reshape(3, model.n).copy()
    measured = np.clip(1 - np.sum(fit["W"][model.residuals.start : model.residuals.start + model.n] ** 2, axis=1), 0, 1)
    rest = r[0] - push / fit["aux"]["sigma"]
    # A mode that the regular fit had lost starts on the new pattern with its lawful power.
    lost = (abs(push) > 0) & ((measured < 0.5) | (abs(rest) > abs(r[0]) + 1))
    r[:, lost], rest[lost] = 0.0, 0.0
    for name, group in model.scatters["frequency"].items():
        group = group & (measured > 0.5) & ~lost
        if group.sum() < 3:
            continue
        shrink = np.clip(np.sqrt(np.mean(rest[group] ** 2)), 0.2, 1.0)
        x[new.params.index[name]] += np.log(shrink) / new.params.step[name]
        rest[group] /= shrink
    r[0] = rest
    where = {k: i for i, k in enumerate(model.ids)}
    old = np.array([where.get(k, -1) for k in new.ids])
    x[new.residuals] = np.where(old >= 0, r[:, old], 0.0).ravel()
    for key, value in zip(("_sin", "_cos"), amplitudes, strict=True):
        x[new.params.index[label + key]] = value
    return inside(new, x)
