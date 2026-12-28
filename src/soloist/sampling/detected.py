"""The model that is sampled: that of the fit, with its detected modes only.

Workflow: stage sampling, first step. Called by sample.py.

Why: a mode that is not detected can be anywhere within the scatter around its pattern. For a gravity-dominated mode this range
grows with the square of the frequency, and its line is narrower than a bin. In a subgiant it can sit on any of tens of noise
peaks. Each is a maximum of the posterior, and the chains do not get from one to the next.

The physics, the priors and the labels stay the same. What is lost is what the absence of a mode says about the star. The laws of
the powers are those of the detected modes.
"""

from ..modes.fit.fitting import carry
from ..modes.fit.inference import optimize
from ..modes.model.priors import PatternPrior
from ..modes.model.regimes import Unfit
from ..modes.model.spectrum import Likelihood


def detected_only(candidate):
    """The model of a Candidate without the modes that it did not detect, and its new maximum."""
    full, fit = candidate.solver
    detected = candidate.modes.candidate_id[candidate.modes.detected]
    if detected.empty:
        raise Unfit("no detected mode to sample")
    model = Likelihood((full.freq, full.snr), full.row, full.spec, reference_dnu=full.d, only=detected)
    model.prior = PatternPrior(model)
    return model, optimize(model, initial=carry(model, full, fit["x"]))
