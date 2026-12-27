"""Sample the posterior of a fit until it is known well enough, or until its time is up.

Workflow: the entry point of the stage sampling. peakbag/stages.py calls `sample` for every star.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from .chains import Chains
from .detected import detected_only
from .diagnostics import diagnose
from .posterior import CYCLE, MODES, Posterior

BLOCK = 25  # draws per chain between two looks at the convergence
AGREE = 1.01  # largest R-hat of chains that agree
DIVERGENT = 0.01  # largest share of draws whose trajectory ran into a wall or a corner too sharp for the step
MOVED = 5.0  # errors between the fit and the maximum without its undetected modes that make them two solutions
QUANTILES = {"median": 0.5, "p16": 0.16, "p84": 0.84}


@dataclass
class Samples:
    """Draws from the posterior of a star, with their tables. Without convergence the tables have no quantiles."""

    draws: pd.DataFrame  # chain, draw, lnp and the parameters of the star
    parameters: pd.DataFrame  # one row per parameter: fit, quantiles, rhat, ess
    modes: pd.DataFrame  # one row per mode: quantiles of frequency, amplitude, linewidth and splitting of the detected ones
    mode_draws: np.ndarray  # (draw, quantity, detected mode) with the quantities MODES
    info: dict

    @property
    def converged(self):
        """Whether the chains agree and are long enough."""
        return self.info["converged"]

    def row(self):
        """The row of the star: how the chains did, and the quantiles of every parameter."""
        flags = dict(not_converged=not self.converged, other_solution=self.info["moved"] > MOVED,
                     divergent=self.info["n_diverged"] > DIVERGENT * self.info["n_draws"])
        row = dict(flag=";".join(k for k, on in flags.items() if on)) | {k: v for k, v in self.info.items() if k != "converged"}
        for p in self.parameters.to_dict("records"):
            row |= {p["parameter"] + suffix: p[key] for suffix, key in (("", "median"), ("_p16", "p16"), ("_p84", "p84"))}
        return row

    def save(self, folder, star, draws=True, mode_draws=False):
        """Write the tables, and the draws that are asked for."""
        paths = [folder / name for name in sample_files(star)]
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.parameters.to_csv(paths[0], index=False)
        self.modes.to_csv(paths[1], index=False)
        if draws:
            self.draws.to_parquet(paths[2], index=False)
        if mode_draws:
            columns = [f"{mode}_{key}" for key in MODES for mode in self.modes.candidate_id[self.modes.detected]]
            pd.DataFrame(self.mode_draws.reshape(len(self.draws), -1).astype("f4"), columns=columns).to_parquet(paths[3], index=False)


def sample_files(star):
    """File names of a star: tables of its parameters and modes, and the draws of both."""
    return f"parameters/{star}.csv", f"modes/{star}.modes.csv", f"samples/{star}.parquet", f"mode_samples/{star}.parquet"


def sample(candidate, priors=None, *, chains=4, min_ess=400, max_minutes=30.0, seed=0):
    """Draw from the posterior of a fitted Candidate. Only its detected modes are in the model.

    priors holds priors.Density objects by the name of the parameter (priors.PARAMETERS), in place of those of the fit. The chains run
    until every parameter of the star has min_ess effective draws and R-hat below AGREE, or until max_minutes are over.
    """
    start = perf_counter()

    def expired():
        return perf_counter() - start > 60 * max_minutes

    model, fit = detected_only(candidate)
    posterior = Posterior(model, fit, priors or {})
    runs = Chains(posterior.density, fit["x"][posterior.order], posterior.scale(fit["F"]), posterior.shared, chains, np.random.default_rng(seed))
    runs.warm_up(expired)
    x, lnp, rows = [], [], []
    while True:
        new, u = runs.draw(BLOCK)
        x.append(posterior.coordinates(new))
        lnp.append(-u)
        rows.append([[list(posterior.values(at).values()) for at in chain] for chain in x[-1]])
        known = {k: diagnose(v) for k, v in zip(posterior.fitted, np.moveaxis(np.concatenate(rows, axis=1), -1, 0), strict=True)}
        rhat, ess = np.array(list(known.values())).T
        converged = bool(ess.min() >= min_ess and rhat.max() <= AGREE)
        if converged or expired():
            break
    values, x, lnp = np.concatenate(rows, axis=1), np.concatenate(x, axis=1), np.concatenate(lnp, axis=1)
    draws = pd.DataFrame(values.reshape(-1, values.shape[-1]), columns=list(posterior.fitted))
    chain, draw = np.indices(lnp.shape)
    for i, (key, column) in enumerate(dict(chain=chain, draw=draw, lnp=lnp).items()):
        draws.insert(i, key, column.ravel())
    mode_draws = np.array([posterior.modes(at) for at in x.reshape(-1, x.shape[-1])])
    slowest = min(known, key=lambda k: known[k][1])
    info = dict(converged=converged, n_modes=model.n, n_left_out=len(candidate.modes) - model.n,
                moved=_moved(posterior.fitted, candidate.row), n_chains=chains, n_draws=lnp.size, ess=known[slowest][1], slowest=slowest,
                rhat=max(r for r, _ in known.values()), n_diverged=runs.diverged, gradients=runs.steps, step=runs.step.settled)
    parameters = pd.DataFrame(dict(parameter=list(known), fit=list(posterior.fitted.values()), rhat=[r for r, _ in known.values()],
                                   ess=[e for _, e in known.values()])).join(quantiles(draws[list(known)].to_numpy(), converged))
    modes = candidate.modes[["candidate_id", "l", "n_p", "n_g", "detected"]].reset_index(drop=True)
    for i, key in enumerate(MODES):
        found = quantiles(mode_draws[:, i], converged).set_index(modes.index[modes.detected])
        modes = modes.join(found.rename(columns=lambda q, key=key: key if q == "median" else f"{key}_{q}"))
    return Samples(draws, parameters, modes, mode_draws, info)


def _moved(start, row):
    """The largest distance between the start of the chains and the fit in any parameter, in errors of the fit."""
    far = [0.0]
    for key, value in start.items():
        change, error = value - row.get(key, np.nan), row.get("e_" + key, np.nan)
        if key in CYCLE:
            change -= CYCLE[key] * np.rint(change / CYCLE[key])
        if np.isfinite(change) and error > 0:
            far.append(abs(change) / error)
    return float(max(far))


def quantiles(values, converged):
    """Median and 68% interval of every column. NaN if the chains do not agree."""
    found = np.quantile(values, list(QUANTILES.values()), axis=0) if converged else np.full((3, values.shape[1]), np.nan)
    return pd.DataFrame(dict(zip(QUANTILES, found, strict=True)))
