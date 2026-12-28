"""Level 0 and the short fits: find the starts that are worth a full fit.

Workflow: the stage explore, first step of the mode fit. It takes S/B and νmax. starts.py reads the starts from images
of the spectrum. If the star has many mixed dipoles, every start gets a short fit here, and the best ones go on. The result, an
Exploration, goes to the stage peakbag.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..modes.fit import splitting
from ..modes.fit.competition import kinds
from ..modes.fit.fitting import ERRORS, allowed, build, first_model, initial, window
from ..modes.fit.inference import optimize
from ..modes.model.regimes import CLUMP, Types
from ..modes.results import physical_summary
from .combs import LARGEST_SPLIT
from .echelle import half_width
from .starts import starts

HEAT = 15  # steps of the short fits that compare candidate combs
CLOSE = 40.0  # score by which a second comb may trail after them and still get a full fit
OUT = 80.0  # score by which the first comb of one range must trail those of the other to drop the range
HOPE = 10.0  # lead over the acoustic model after them that earns a comb a full fit
LOSING = 50.0  # score behind the acoustic model that another splitting will not recover
CLOSE_SPLIT = 15.0  # the same as CLOSE for a comb that differs only in the splitting
FULL = 3  # most combs of one star with a full fit


@dataclass
class Exploration:
    """The starts of a star with their scores (trials), the modes they predict, and all that Level 1 needs (handoff)."""

    trials: pd.DataFrame
    predictions: pd.DataFrame
    handoff: dict

    def save(self, folder):
        """Write trials.csv, predictions.csv and starts.json into a folder."""
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        self.trials.to_csv(path / "trials.csv", index=False)
        self.predictions.to_csv(path / "predictions.csv", index=False)
        (path / "starts.json").write_text(json.dumps(self.handoff, indent=2, allow_nan=False))

    @classmethod
    def load(cls, folder):
        """Read them back."""
        path = Path(folder)
        return cls(
            pd.read_csv(path / "trials.csv"),
            pd.read_csv(path / "predictions.csv"),
            json.loads((path / "starts.json").read_text()),
        )


def explore_star(spectrum, *, numax, star="target", retain=3, types=Types(), largest_split=LARGEST_SPLIT):
    """Find the starts for the full fits of a spectrum, given as (frequency in μHz, S/B).

    Δν decides which types of modes, and so which models, can apply (regimes.py). Then there are two ways:

    - Many mixed dipoles (giants). Every candidate comb gets a short fit, with powers and widths on their shared laws. The best
      go on.
    - Few gravity modes (subgiants) or none (dwarfs). The starts go to their full fits at once. For subgiants these are up to
      `retain` starts from a regular series of gravity modes, and as many with displaced modes.

    Other combinations of types are fitted later, from the results of these. largest_split limits the core splittings that are
    searched in giants, on the branch and in the clump, in μHz.
    """
    if type(retain) is not int or retain < 1:
        raise ValueError("retain must be a positive integer")
    width = half_width(numax)
    bins, _, signature = window(spectrum, numax, width)
    plan, jobs, combs, dense = starts(bins, numax, retain, largest_split, types)
    ctx = {
        "star": star,
        "numax": float(numax),
        "half_width": width,
        "spectrum": signature,
        "dense": dense,
        "types": plan.pop("types"),
        "largest_split": list(largest_split),
        "level0": plan,
        "jobs": jobs,
    }
    tried, kept, acoustic = compare_combs(bins, ctx, combs)
    plan["acoustic"] = acoustic if np.isfinite(acoustic) else None
    ctx["starts"] = [fit.state for fit in kept]
    trials = pd.DataFrame([_untried(job, ctx) for job in jobs] + [fit.record for fit in tried])
    trials = trials.sort_values(["converged", "score"], ascending=False, kind="stable")
    tables = [fit.table for fit in kept]
    if not tables:
        found = [] if dense else plan["ridges"][plan["best_ridge"]]["positions"]
        tables = [pd.DataFrame({"name": trials.name.iloc[0], "l": 1, "nu": found[0]["nu"] if found else []})]
    return Exploration(trials.reset_index(drop=True), pd.concat(tables, ignore_index=True), ctx)


def _untried(job, ctx):
    """The row of a start that goes to its full fit without a short one. It has the score of Level 0."""
    seed = job["seed"]
    return dict(name=job["name"], **kinds(first_model(ctx, job["mixed"])), converged=True,
                score=np.nan if ctx["dense"] else job["score"], gain=job["gain"],
                dnu=seed["dnu"], dpi=seed.get("dpi", np.nan), nu_g=";".join(f"{1e6 / p:.2f}" for p in seed.get("g_periods", [])),
                retained=True)


class ShortFit:
    """The first steps of the fit of one start, with powers and widths on their laws. state is None if the fit failed."""

    def __init__(self, bins, ctx, job):
        t, seed = perf_counter(), job["seed"]
        self.state = None
        spec = first_model(ctx, job["mixed"])
        self.record = {"name": job["name"], **kinds(spec), "converged": False, "score": -np.inf,
                       "bins": len(bins[0]), "input_dnu": seed["dnu"], "input_dpi": seed["dpi"], "retained": False, "error": ""}
        try:
            self.model = build(bins, ctx, seed, spec, "frequency")
            fit = optimize(self.model, initial=initial(self.model, job["start"]), iterations=HEAT)
            if not np.isfinite(fit["score"]):
                raise ValueError("nonfinite local score")
            self.x = fit["x"]
            row, _ = physical_summary(self.model, fit)
            self.record.update(row, score=fit["score"], converged=True)  # The full fit decides on convergence.
            self.state, self.table = _solution(self.model, fit, job)
        except ERRORS as exc:
            self.record["error"] = str(exc)
        self.record["seconds"] = perf_counter() - t

    @property
    def score(self):
        """Score of the fit, -inf if it failed."""
        return self.record["score"]


def _solution(model, fit, job):
    """The position of a fit in a form that JSON can store, and the modes it predicts."""
    state = {
        "name": job["name"],
        "mixed": job["mixed"],
        "seed": job["seed"],
        "score": fit["score"],
        "ids": model.ids.tolist(),
        "variables": dict(zip(model.params.names, fit["x"].tolist(), strict=True)),
    }
    a = fit["aux"]
    table = {"name": job["name"], "candidate_id": model.ids, "l": model.l, "order": model.roots.order,
             "nu": a["fc"], "pattern": a["pattern"], "zeta": a["zeta"]}
    return state, pd.DataFrame(table)


def compare_combs(bins, ctx, combs):
    """Short fits of all candidate combs. Returns all fits, those that earn a full fit, and the score of the model without combs.

    After a few steps the right spacing already leads by far more than CLOSE, so no fit has to converge here. On the branch the
    winner is also tried with the other core splittings that its comb allows.
    """
    acoustic = _acoustic(bins, ctx) if combs and allowed(ctx, first_model(ctx, mixed=False)) else -np.inf
    tried, lost = [], set()
    for job in combs:
        zone = tuple(job["range"])
        if zone in lost:
            continue
        ahead = max((fit.score for fit in tried), default=-np.inf)
        tried.append(ShortFit(bins, ctx, job))
        # The best comb of a range comes first. Far behind another range, the rest cannot win.
        if tried[-1].score < ahead - OUT and zone != tuple(combs[0]["range"]):
            lost.add(zone)
    best = max(filter(_good, tried), key=lambda fit: fit.score, default=None)
    if best is None:
        return tried, [], acoustic
    if best.record["dpi"] < CLUMP[0] and best.model.combs and best.score > acoustic - LOSING:
        t = perf_counter()
        for i, other in enumerate(splitting.alternatives(best.model, best.x, best.record)):
            seed = best.state["seed"] | {k: other[k] for k in ("dpi", "eps_g", "q", "d01")}
            tried.append(ShortFit(bins, ctx, {"name": f"split{i}", "mixed": True, "seed": seed, "start": seed | other}))
        best.record["seconds"] += perf_counter() - t
    return tried, _worth_a_full_fit(tried, acoustic), acoustic


def _good(fit):
    """Whether a short fit worked."""
    return fit.state is not None


def _worth_a_full_fit(tried, acoustic):
    """The best comb and up to two different ones close behind. None if the best gained nothing over the model without combs."""
    ranked, kept = sorted(filter(_good, tried), key=lambda fit: -fit.score), []
    if ranked[0].score <= acoustic + HOPE:
        return kept
    for fit in ranked:
        behind = ranked[0].score - fit.score
        if behind < CLOSE and all(_distinct(fit.record, k.record) or behind < CLOSE_SPLIT and _split(fit.record, k.record) for k in kept):
            fit.record["retained"] = True
            kept.append(fit)
        if len(kept) == FULL:
            break
    return kept


def _acoustic(bins, ctx):
    """Score of the model with single dipole peaks, after a fit of the same length."""
    job = ctx["jobs"][0]
    try:
        model = build(bins, ctx, job["seed"], first_model(ctx, job["mixed"]), "frequency")
        return optimize(model, iterations=HEAT)["score"]
    except ERRORS:
        return -np.inf


def _distinct(a, b):
    """Whether two combs differ so much in spacing or phase that a fit would not bring them together."""
    dg = 1e6 / a["numax"] * (1 / a["dpi"] - 1 / b["dpi"]) - a["eps_g"] + b["eps_g"]
    return abs(np.log(a["dpi"] / b["dpi"])) > 0.01 or abs(dg - round(dg)) > 0.1


def _split(a, b):
    """Whether two fits found different core splittings."""
    x, y = a["split_g"], b["split_g"]
    return abs(x - y) > 0.04 and abs(np.log(x / y)) > 0.3
