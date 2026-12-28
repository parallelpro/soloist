"""What all effects have in common: a term of the model, a test on the adopted fit, and an outcome.

Workflow: stage extensions. Every effect is a class based on Effect. single.py calls its method `test`.
"""

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import pandas as pd

from ..modes.fit.fitting import build, candidate, carry, check
from ..modes.fit.inference import optimize

FULL = 2  # starts of one effect with a full fit
SHORT = 10  # number of steps of a short fit


@dataclass
class Extension:
    """Outcome of the test of one effect, or of all together. The candidate is None if there is no usable fit."""

    row: dict
    candidate: object | None = None
    effect: object | None = None
    scan: pd.DataFrame | None = None
    occam: float = 0.0  # part of the gain from averaging over the positions of a glitch


@dataclass(frozen=True)
class Effect:
    """One more term of the model. The fields of an effect are its settings.

    A new effect must define name, terms, starts and values. It can also define unsuitable, gain and detected.
    """

    detection_gain: float = 5.0  # gain in score from which it counts as detected
    name: ClassVar[str]
    terms: ClassVar[tuple]  # the fields of a ModelSpec that switch it on

    def unsuitable(self, model):
        """The reason why the effect does not apply to a star, or an empty string."""
        return ""

    def starts(self, build):
        """The starts of the fits: pairs of a model with the term and a position in it. build is a Builder."""
        raise NotImplementedError

    def values(self, model, fit, candidate):
        """The physical values of the term with their errors, for the row of the star."""
        raise NotImplementedError

    def gain(self, score, loglike):
        """What the term gains, from the gains in score and in ln L."""
        return score

    def detected(self, row):
        """Whether the effect was detected when tested alone."""
        return bool(row["converged"] and self.gain(row["delta_score"], row["delta_loglike"]) > self.detection_gain)

    def test(self, result):
        """Test the effect on the adopted fit of a FitResult."""
        model, fit = result.best.solver
        if reason := self.unsuitable(model):
            return Extension(self.row(applicable=False, error=reason), effect=self)
        return self.fit(Builder(result, model, fit))

    def fit(self, build):
        """Fit every start, and compare the best with the fit that build starts from."""
        return self.outcome(build, *best(self.starts(build)))

    def outcome(self, build, model, fit, occam=0.0, scan=None, **more):
        """The Extension for a fit with the term. occam corrects its score for a scan over positions."""
        row = self.row(converged=fit["converged"], delta_score=fit["score"] - build.fit["score"] + occam,
                       delta_loglike=fit["loglike"] - build.fit["loglike"])
        if not fit["converged"]:
            return Extension(dict(row, error="unconverged"), None, self, scan, occam)
        found = candidate(model, fit, build.result.cuts, evidence=False)
        return Extension(row | self.values(model, fit, found) | more, found, self, scan, occam)

    def row(self, **values):
        """A row with the usual columns and these values."""
        return dict(name=self.name, applicable=True, converged=False, detected=False, delta_score=np.nan, error="") | values


@dataclass(frozen=True)
class Builder:
    """Makes models with one more term, on the chart of a finished fit and starting from it."""

    result: object
    model: object
    fit: dict

    def __call__(self, **changes):
        """The model with these fields of its ModelSpec changed, and the position of the finished fit in it."""
        bins, handoff = (self.result.frequency, self.result.spectrum), self.result.exploration.handoff
        new = build(bins, handoff, self.model.seed, replace(self.model.spec, **changes))
        for key in ("level", "nyquist"):
            new.row[key] = self.model.row.get(key)
        x = carry(new, self.model, self.fit["x"])
        if new.prior_p != self.model.prior_p:
            x[new.params.index["log_split_p"]] = 0.0  # start at the given rate
        return new, x


def beside(build, rival):
    """A Builder that starts from the fit with a rival effect, if that one improves the fit. For effects that can look the same."""
    found = rival.fit(build)
    return Builder(build.result, *found.candidate.solver) if found.candidate and found.row["delta_score"] > 0 else build


def best(starts):
    """Full fits of all starts. Returns the best model with its fit."""
    fits = []
    for model, x in starts:
        fit = optimize(model, initial=x)
        check(model, fit)
        fits.append((model, fit))
    return min(fits, key=lambda f: (not f[1]["converged"], -f[1]["score"]))


def inside(model, x):
    """A start moved away from the limits of the prior."""
    return np.clip(x, -0.95 * model.prior.limit, 0.95 * model.prior.limit)


def not_dense(model):
    """The reason why a star has no dense series of mixed dipoles, or an empty string if it has one."""
    if not model.relation.mixed[1]:
        return "acoustic dipoles"
    return "few gravity modes" if model.relation.absolute else ""
