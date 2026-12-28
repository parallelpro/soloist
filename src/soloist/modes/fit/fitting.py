"""Handle one model on one spectrum: build it, set its start, carry a fit over to another model, make its tables.

Workflow: the tools that explore, peakbag, extensions and sampling share. The optimization itself is in inference.py.

Many functions take ctx, the context of a star: what Level 0 hands on (Exploration.handoff). It has the name, νmax and the
fitted window, the types of modes that the star can have, and whether its gravity modes are dense.
"""

import hashlib

import numpy as np
import pandas as pd

from ...scaling import dnu_scaling
from ..evidence.confidence import Cuts
from ..model.priors import PatternPrior
from ..model.regimes import Unfit
from ..model.spectrum import Likelihood
from ..results import summarize
from . import competition

ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError)  # what a fit that fails can raise


def window(spectrum, v, width):
    """The bins of the fitted interval around v, their mask, and a hash of their content."""
    if isinstance(spectrum, (pd.DataFrame, dict)):
        spectrum = spectrum["freq_uHz"], spectrum["snr"]
    f, y = (np.asarray(q, dtype=float) for q in spectrum)
    if (
        f.ndim != 1
        or f.shape != y.shape
        or not np.isfinite(f).all()
        or np.any(np.diff(f) <= 0)
    ):
        raise ValueError("expected increasing frequencies and a matching power vector")
    keep = (abs(f - v) <= width) & (f > 0) & np.isfinite(y) & (y >= 0)
    if keep.sum() < 64 or not f[keep][0] < v < f[keep][-1]:
        raise Unfit("insufficient spectral coverage around numax")
    bins = f[keep], y[keep]
    digest = hashlib.sha256()
    for arr in bins:
        digest.update(arr.astype("<f8", copy=False).tobytes())
    return bins, keep, digest.hexdigest()


def first_model(ctx, mixed):
    """The model that is fitted first, with mixed dipoles or with single dipole peaks, as a ModelSpec."""
    return competition.physics(competition.first(ctx["types"], ctx["dense"], mixed), ctx["dense"])


def allowed(ctx, model):
    """Whether the types of a star allow a model, given as a ModelSpec or as the record of a fit."""
    return competition.kinds(model) in competition.combinations(ctx["types"], ctx["dense"])


def build(bins, ctx, seed, spec, effects="all"):
    """Build a model on the chart of a seed.

    The seed holds the starting values of the pattern. Its rotation and inclination do not matter here, see initial. effects =
    "frequency" keeps powers and widths on their laws, for a short fit.
    """
    row = dict(seed, star=ctx["star"], numax=ctx["numax"])
    model = Likelihood(bins, row, spec, local_effects=effects, reference_dnu=dnu_scaling(row["numax"]))
    model.prior = PatternPrior(model)
    model.seed = dict(seed)
    competition.check(model, model.roots.zeta)
    return model


def check(model, fit):
    """Raise an error if the fit left the range in which the modes can be solved, even if the optimizer converged."""
    roots = model.roots
    competition.check(model, fit["aux"]["zeta"])
    moved = [a[model.m == 0] for a in model.moved(fit["x"], fit["aux"]["zeta"])] if model.combs else None
    phase = model.relation.phase(fit["aux"]["pattern"], roots.l, fit["x"], moved).total
    if not np.allclose(phase, roots.order, rtol=0, atol=1e-5):
        raise ValueError("root label left the local frequency interval")
    if model.relation.any_mixed and not np.any(fit["aux"]["zeta"] > 0):
        raise ValueError("no active gravity phase in this interval")
    if not np.isfinite(fit["score"]):
        raise ValueError("nonfinite local score")


def initial(model, start):
    """The coordinates at the start of a fit: inclination and splitting from `start`, everything else at the seed."""
    x = np.zeros(model.ndim)
    if model.spec.rotation == "none":
        return x
    if "incl" in start:
        cosi = np.clip(np.cos(np.deg2rad(start["incl"])), 0.1, 0.95)
        x[model.params.index["cos_incl"]] = model.coordinate("cos_incl", cosi)
    rot = start.get("rot", 0)
    if rot > 0:
        name = "log_split_g" if "log_split_g" in model.params else "log_split_p"
        x[model.params.index[name]] = model.coordinate(name, rot)
    return x


def carry(model, old, y):
    """The coordinates of a fit y in another model. Parameters are matched by name, modes by position."""
    x = np.zeros(model.ndim)
    for i, k in enumerate(model.params.names):
        if k in old.params and not k.startswith("residual"):
            x[i] = y[old.params.index[k]]
    res = y[old.residuals].reshape(old.local_count, old.n)
    out = np.zeros((model.local_count, model.n))
    nu0 = old.roots.nu
    for l in np.unique(model.l):
        new, src = np.flatnonzero(model.l == l), np.flatnonzero(old.l == l)
        if len(src):
            near = np.argmin(abs(model.roots.nu[new, None] - nu0[src]), axis=1)
            back = np.argmin(abs(model.roots.nu[new, None] - nu0[src]), axis=0)
            mutual = back[near] == np.arange(len(new))
            out[:, new[mutual]] = res[:, src[near[mutual]]]
    x[model.residuals] = out.ravel()
    return x


def candidate(m, fit, cuts=Cuts(), evidence=True):
    """Make the tables of a converged fit, as a Candidate. It keeps the model and the position, so that a larger model can start there."""
    result = summarize(m, fit, cuts, evidence=evidence)
    result.row.update(competition.kinds(m.spec))
    result.solver = m, fit
    return result
