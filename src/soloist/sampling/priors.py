"""Priors that the user sets in the inlist, in place of those of the fit.

Workflow: stage sampling, section [sampling.priors] of the inlist. They act on the sampling only, never on the fits.

A prior is given for a parameter in its usual unit. The model has other coordinates (modes/model/coordinates.py), so the density gets
the Jacobian of the step from one to the other: a uniform prior is uniform in the parameter, not in its logarithm.
"""

import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Density:
    """A prior: normal(mean, sd), lognormal(median, sd of ln), uniform(low, high), or isotropic (an axis of any direction)."""

    kind: str
    a: float = np.nan
    b: float = np.nan

    def loss(self, v):
        """-ln density at v, up to a constant, and its derivative."""
        if self.kind == "normal":
            r = (v - self.a) / self.b
            return 0.5 * r**2, r / self.b
        if self.kind == "lognormal":
            r = np.log(v / self.a) / self.b
            return np.log(v) + 0.5 * r**2, (1 + r / self.b) / v
        if self.kind == "uniform":
            return (0.0 if self.a <= v <= self.b else np.inf), 0.0
        angle = np.deg2rad(v)
        return -np.log(np.sin(angle)), -np.deg2rad(1 / np.tan(angle))


# Every parameter at the coordinates x: its value, the derivatives of the value by coordinate, the logarithm of its slope in its
# own coordinate up to a constant, and the derivatives of that.
def _inclination(model, x):
    ci, step = float(model.rates(x)[0][0]), model.params.step["cos_incl"]
    si = np.sqrt(1 - ci**2)
    rate = ci * (1 - ci) * step
    slope = -np.rad2deg(rate / si)
    return np.rad2deg(np.arccos(ci)), {"cos_incl": slope}, np.log(-slope), {"cos_incl": rate * (1 / ci - 1 / (1 - ci) + ci / si**2)}


def _logarithm(name, value):
    def parameter(model, x):
        v, step = float(value(model, x)), model.params.step[name]
        return v, {name: step * v}, np.log(v), {name: step}

    return parameter


def _spacing(model, x):
    dnu, _, _, partials = model.relation.at_numax(x)
    by = {name: rate for name, (rate, _) in partials.items()}
    d = model.relation.central(x)[0]  # by["spacing"] goes as d / dnu
    turn = {name: -rate / dnu for name, rate in by.items()}
    turn["spacing"] += model.relation.d * model.params.step["spacing"] / d
    return dnu, by, np.log(d / dnu), turn


def _dipole_offset(model, x):
    offset = model.relation.offset[1] + float(model.params.change("offset1", x)[0])
    return offset - 0.5, {"offset1": model.params.step["offset1"]}, 0.0, {}


def _small_separation(model, x):
    dnu, by, _, _ = _spacing(model, x)
    offset, step = model.relation.offset[2] + float(model.params.change("offset2", x)[0]), model.params.step["offset2"]
    slopes = {name: -offset * rate for name, rate in by.items()} | {"offset2": -step * dnu}
    return -offset * dnu, slopes, np.log(dnu), {name: rate / dnu for name, rate in by.items()}


PARAMETERS = {  # the coordinate whose prior is replaced, and the parameter
    "incl": ("cos_incl", _inclination),
    "split_p": ("log_split_p", _logarithm("log_split_p", lambda m, x: m.rates(x)[2][0])),
    "split_g": ("log_split_g", _logarithm("log_split_g", lambda m, x: m.rates(x)[1][0])),
    "dnu": ("spacing", _spacing),
    "dpi": ("g_spacing", _logarithm("g_spacing", lambda m, x: m.relation.dpi * np.exp(m.params.change("g_spacing", x)[0]))),
    "q": ("coupling1", _logarithm("coupling1", lambda m, x: m.relation.q[1] * np.exp(m.params.change("coupling1", x)[0]))),
    "d01": ("offset1", _dipole_offset),
    "d02": ("offset2", _small_separation),
}


class PhysicalPrior:
    """The prior of a fitted model with some terms replaced by `densities`, {name of the parameter: Density}.

    A parameter that the model does not have is ignored.
    """

    def __init__(self, model, densities):
        self.model, self.kept = model, copy.copy(model.prior)
        # The fit stays in a box around its start, which would cut a wide posterior. Only the phases need it: their prior is one cycle.
        self.limit = np.where(model.prior.scale > 0, np.inf, model.prior.limit)
        self.kept.scale, self.kept.bias = model.prior.scale.copy(), model.prior.bias.copy()
        self.terms = {}
        for name, density in densities.items():
            coordinate, parameter = PARAMETERS[name]
            if coordinate in model.params:
                i = model.params.index[coordinate]
                self.kept.scale[i] = self.kept.bias[i] = 0.0
                self.terms[name] = density, parameter

    def outside(self, x):
        """Names of the parameters whose prior is zero at x."""
        return [name for name, (density, parameter) in self.terms.items() if not np.isfinite(density.loss(parameter(self.model, x)[0])[0])]

    def loss(self, x):
        """-ln prior at x, up to a constant."""
        total = self.kept.loss(x)
        for density, parameter in self.terms.values():
            value, _, slope, _ = parameter(self.model, x)
            total += density.loss(value)[0] - slope
        return total

    def gradient(self, x):
        """Its gradient."""
        g, index = self.kept.gradient(x), self.model.params.index
        for density, parameter in self.terms.values():
            value, by, _, turn = parameter(self.model, x)
            rate = density.loss(value)[1]
            for key, d in by.items():
                g[index[key]] += rate * d
            for key, d in turn.items():
                g[index[key]] -= d
        return g
