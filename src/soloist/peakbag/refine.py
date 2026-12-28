"""Level 1: the full fits of a star, and the choice between them.

Workflow: the stage peakbag, after explore. It takes the starts that explore kept and fits them with a free frequency,
power and width for every mode. Then it fits the other combinations of types of modes, each from the closest earlier fit.
competition.py chooses. The result, a FitResult, goes to the tables, to extensions and to sampling.
"""

from time import perf_counter

import numpy as np

from ..explore.explore import HOPE, compare_combs
from ..explore.starts import second_ridge
from ..modes.evidence.confidence import Cuts
from ..modes.fit import competition, marginal, splitting
from ..modes.fit.competition import kinds
from ..modes.fit.fitting import ERRORS, allowed, build, candidate, carry, check, first_model, initial, window
from ..modes.fit.inference import optimize
from ..modes.model.regimes import CLUMP, Unfit
from ..modes.results import FitResult, physical_values
from . import quadrupoles, restarts

BEHIND = 200.0  # score by which a fit is out of the running
LOST = 0.0  # the same for dense dipoles, whose modes are not moved afterwards
LAP = 45  # steps of the short fits that compare starts with few gravity modes
NEAR = 20.0  # score by which another of those starts may trail the best after them
FINAL = 4  # most of those starts with a full fit
REACH = 50.0  # score by which the first model of a ridge with one kind of dipoles may trail and its other combinations still get a fit
# Detected radial modes, and all modes, up to which a giant is also fitted on the second ridge of Level 0.
FEW_RADIAL = 3
FEW_MODES = 12
_KEYS = ("dnu", "eps", "curvature", "d02", "d03", "d01", "d01_slope", "d01_curv", "dpi", "eps_g", "q", "q_slope")


def refine_star(spectrum, exploration, *, cuts=Cuts(), margins=competition.Margins(), level=None, nyquist=None):
    """Full fits of the starts in an Exploration. Returns a FitResult with every converged fit, the best one first.

    The spectrum must be the same as for the exploration. level is the background in ppm²/μHz and nyquist the Nyquist frequency,
    both for the amplitudes in ppm. cuts say which modes count as detected, margins how much mixed modes, and degrees that can be
    off, must gain.

    A giant whose best fit has few detected modes is also fitted on the second radial ridge of Level 0, and the score decides. Then
    come the other combinations of types that the star allows. Last, the leading model is fitted again from other core splittings if
    its dipoles are mixed.
    """
    ctx = exploration.handoff
    bins, keep, signature = window(spectrum, ctx["numax"], ctx["half_width"])
    if signature != ctx["spectrum"]:
        raise ValueError("the exploration and detailed fit require identical frequency and power bins")
    fits = Fits(bins, ctx, cuts, None if level is None else np.asarray(level)[keep], nyquist)
    ranking, ranked = None, 0
    if ctx["dense"]:
        fits.combs()
        if fits.converged:
            ranking, ranked = fits.rank(exploration, margins), len(fits.converged)
        if ranking is None or few_modes(fits.converged[ranking[0]].row):
            fits.other_ridge()
    else:
        fits.few_gravity_modes()
    fits.combinations()
    fits.other_splittings()
    if not fits.converged:
        raise Unfit("no converged detailed fits: " + str([(r["name"], r["error"]) for r in fits.records]))
    if len(fits.converged) > ranked:
        ranking = fits.rank(exploration, margins)
    best, table, status = ranking
    first = exploration.trials.iloc[0]
    for name, fit in fits.converged.items():
        fit.row.update(
            **{k: table[k].iloc[0] for k in ("dpi_gap", "split_gap", "gap_l0", "gap_l1", "gap_l2", "gap_l3")},
            ambiguous=bool(table.ambiguous.iloc[0]),
            regime=ctx["level0"]["regime"],
            n_starts=len(table),
            search_best=first["name"],
            search_dpi=first["dpi"],
            search_dnu=first["dnu"],
            rank_changed=name != first["name"],
        )
    return FitResult(best, status, table, fits.converged, *bins, cuts, exploration)


def few_modes(row):
    """Whether so few modes are detected that the radial ridge is in doubt."""
    return row["n_l0_det"] <= FEW_RADIAL or row["n_detected"] <= FEW_MODES


class Fits:
    """All full fits of one star: a record of every one tried, and those that converged, by name.

    The score of a record decides between the models. laplace is the score of the optimizer, used as a floor for later fits.
    """

    def __init__(self, bins, ctx, cuts, level, nyquist):
        self.bins, self.ctx, self.cuts = bins, ctx, cuts
        self.level, self.nyquist = level, nyquist
        self.records, self.converged = [], {}
        self.alone = allowed(ctx, first_model(ctx, mixed=False))  # whether the first model with single peaks is one of those to choose from

    def attempt(self, job, model=None, x=None):
        """Make one full fit: from a start of Level 0, or from a model and a position in it that an earlier fit gives."""
        t, ctx = perf_counter(), self.ctx
        spec = model.spec if model else first_model(ctx, job["mixed"])
        record = self._record(job, spec)
        floor = max((r["laplace"] for r in self.records if r["converged"] and allowed(ctx, r)), default=-np.inf) - (LOST if ctx["dense"] else BEHIND)
        self.records.append(record)
        try:
            if model is None:
                model = build(self.bins, ctx, job["seed"], spec)
                x = _resume(model, job) if "variables" in job else initial(model, job["seed"])
            model, fit = self._settle(model, x, floor)
            check(model, fit)
            model.row.update(level=self.level, nyquist=self.nyquist)
            record.update(score=fit["score"], laplace=fit["score"], gradient=fit["gradient"], loglike=fit["loglike"])
            if fit["converged"]:
                # With many starts, only the adopted fit gets the costly evidence of every mode.
                result = candidate(model, fit, self.cuts, evidence=False)
                record.update(result.diagnostics, score=marginal.score(model, fit))
                record.update({k: result.row.get(k) for k in ("dnu", "eps", "dpi", "q", "q2", "eps_g", "g_model", "split_g")})
                self.converged[job["name"]] = result
            else:
                record["error"] = "unconverged"
        except ERRORS as exc:
            record["error"] = str(exc)
        record["seconds"] = perf_counter() - t
        return record

    def _record(self, job, spec):
        """The row of a fit in the comparison, before it is made."""
        return {"name": job["name"], **kinds(spec), "bins": len(self.bins[0]),
                "score": -np.inf, "converged": False, "error": "", "input_dpi": job["seed"].get("dpi", np.nan)}

    def _settle(self, model, x, floor):
        """Go to the maximum. If the pattern runs to the edge of its chart, go on with a new chart around it."""
        moves = not self.ctx["dense"]
        fit = restarts.settle(model, x, floor=floor, moves=moves)
        for _ in range(3):
            if fit["converged"] or not restarts.at_edge(model, fit["x"]):
                break
            model, x = recentred(self.bins, self.ctx, model, fit)
            fit = restarts.settle(model, x, floor=floor, moves=moves)
        return model, fit

    def combs(self):
        """Fit a giant: the model with single dipole peaks, and the combs that earned a full fit."""
        for job in self.ctx["jobs"]:
            self.attempt(job)
        for start in self.ctx["starts"]:
            if self.alone and start["score"] < _laplace(self.records[0]) - HOPE:
                break  # The winner of the full comparison is never this far behind after its short fit.
            self.attempt(start)

    def other_ridge(self):
        """Fit a giant on the second radial ridge of Level 0, with short and full fits as on the first."""
        ctx = self.ctx
        jobs, combs = second_ridge(self.bins, ctx["numax"], ctx["level0"], ctx["largest_split"], "mixed" in ctx["types"]["l1"])
        if not jobs:
            return
        _, kept, _ = compare_combs(self.bins, ctx | {"jobs": jobs}, combs)
        self.attempt(jobs[0])
        for start in (fit.state for fit in kept):
            if not start["name"].startswith("ridge1_"):
                start["name"] = "ridge1_" + start["name"]  # another splitting of one of the combs
            if start["score"] < max(map(_laplace, self.records)) - HOPE:
                break
            self.attempt(start)

    def few_gravity_modes(self):
        """Fit a subgiant: the model without gravity modes, then short fits of all starts with them, and full fits of the best.

        The short fits are the first steps of the full ones. By then the right model leads by more than the rest of the fit can
        change. So a best start that is still behind the model without gravity modes has lost, and so has one far behind another.
        """
        jobs = sorted(self.ctx["jobs"], key=lambda j: -j["score"])
        for job in jobs:
            if not job["mixed"]:
                self.attempt(job)
        acoustic = max((r["laplace"] for r in self.records if r["converged"] and self.alone), default=-np.inf)
        begun = [self._begin(job) for job in jobs if job["mixed"]]
        best = max((record["score"] for record, _, _ in begun), default=-np.inf)
        self._finish(begun, best - NEAR if best > acoustic else np.inf, FINAL)

    def _begin(self, job, model=None, x=None):
        """A short fit, from the same starts as `attempt`: its record, the start, and the model and position to go on from (None if it failed)."""
        t, state = perf_counter(), None
        spec = model.spec if model else first_model(self.ctx, job["mixed"])
        record = self._record(job, spec)
        try:
            if model is None:
                model = build(self.bins, self.ctx, job["seed"], spec)
                x = initial(model, job["seed"])
            fit = optimize(model, initial=x, iterations=LAP)
            record["score"] = fit["score"]
            state = model, fit["x"]
        except ERRORS as exc:
            record["error"] = str(exc)
        record["seconds"] = perf_counter() - t
        return record, job, state

    def _finish(self, begun, floor, most):
        """Full fits of the best short fits, at most so many, if their score is above floor. The others are recorded as they are."""
        for i, (record, job, state) in enumerate(sorted(begun, key=lambda b: -b[0]["score"])):
            if state and i < most and record["score"] > floor:
                self.attempt(job, *state)["seconds"] += record["seconds"]
            else:
                record["error"] = record["error"] or competition.TRAILING
                self.records.append(record)

    def other_splittings(self):
        """Fit the leading model again from the solutions that its splitting can be mistaken for.

        All of them get a short fit, and the best one a full fit if it is not far behind. Clump stars are left out: they rotate too
        slowly for this mistake.
        """
        best = max((r for r in self.records if r["converged"]), key=lambda r: r["score"], default=None)
        if best is None or best["l1"] != "mixed" or best["dpi"] > CLUMP[0]:
            return
        old, found = self.converged[best["name"]].solver
        begun = [
            self._begin({"name": f"{best['name']}_{name}", "seed": old.seed}, build(self.bins, self.ctx, old.seed, old.spec), x)
            for name, x in splitting.mistaken(old, found["x"]).items()
        ]
        self._finish(begun, best["laplace"] - NEAR, 1)

    def combinations(self):
        """Fit the models that differ from the first ones in the types of some degrees.

        Such a change moves the score by tens. So a ridge, or a kind of dipoles, that is far behind another is left out. Mixed
        quadrupoles come last, and only if mixed dipoles lead: otherwise there is no period spacing to start from.
        """
        every = competition.combinations(self.ctx["types"], self.ctx["dense"])
        basic = [r for r in self.records if r["converged"] and any((r["l1"] == "mixed") == (m["l1"] == "mixed") for m in every)]
        top = max((r["score"] for r in basic), default=-np.inf)
        for place in dict.fromkeys(_place(r) for r in basic if r["score"] >= top - REACH):
            for model in every:
                if (model["l1"] == "mixed") == place[1] and model["l2"] != "mixed":
                    self._combination(place, model)
        good = [r for r in self.records if r["converged"] and (r["l1"] == "mixed" or allowed(self.ctx, r))]
        best = max(good, key=lambda r: r["score"], default=None)
        if best and best["l1"] == "mixed":
            for model in every:
                if model["l2"] == "mixed":
                    self._combination(_place(best), model)

    def _combination(self, place, model):
        """Fit a model on a ridge, from the closest fit there without mixed quadrupoles. Does nothing if it was fitted already."""
        ctx = self.ctx
        near = [r for r in self.records if _place(r) == place]
        if any(kinds(r) == model for r in near):
            return
        parent = min((r for r in near if r["converged"] and r["l2"] != "mixed"), key=lambda r: (sum(r[l] != model[l] for l in model), -r["score"]))
        old, found = self.converged[parent["name"]].solver
        spec, usual = competition.physics(model, ctx["dense"]), competition.first(ctx["types"], ctx["dense"], place[1])
        name = parent["name"].partition("-")[0] + "".join(f"-{l}-{kind}" for l, kind in model.items() if kind != usual[l])
        try:
            new = build(self.bins, ctx, old.seed, spec)
            x = carry(new, old, found["x"])
            begun = {"": x} if model["l2"] != "mixed" else dict(zip(("-a", "-b", "-c"), quadrupoles.starts(new, x)))
        except ERRORS as exc:
            self.records.append(self._record({"name": name, "seed": old.seed}, spec) | {"error": str(exc)})
            return
        for mark, start in begun.items():
            job = {"name": name + mark, "seed": old.seed}
            self.attempt(job, build(self.bins, ctx, old.seed, spec), start)["parent"] = parent["name"]

    def rank(self, exploration, margins):
        """Choose the best fit and work out the evidence of its modes. Returns its name, the table of all fits, and the status."""
        table, status = competition.rank(self.records, exploration, margins)
        best = table.name.iloc[0]
        if best in self.converged:
            t = perf_counter()
            full = self.converged[best] = candidate(*self.converged[best].solver, self.cuts)
            for k, value in full.diagnostics.items():
                if k in table and k not in ("score", "loglike", "gradient"):
                    table.loc[table.index[0], k] = value
            table.loc[table.index[0], "seconds"] += perf_counter() - t
        return best, table, status


def _laplace(record):
    """The score of the optimizer, also for a start that failed or got no full fit."""
    return record.get("laplace", record["score"])


def _place(record):
    """The radial ridge of a fit, and whether its dipoles are mixed."""
    return competition.ridge(record["name"]), record["l1"] == "mixed"


def recentred(bins, ctx, model, fit):
    """The same model on a new chart around the fitted pattern, and the position of the fit in it."""
    row = physical_values(model, fit["x"], central=True)
    seed = {k: float(row[k]) for k in _KEYS if k in row and np.isfinite(row[k])}
    seed["curvature"] = 2 * row["curvature"] / row["dnu"]
    if not model.relation.any_mixed:
        seed = {k: v for k, v in seed.items() if k not in ("dpi", "eps_g", "q", "q_slope")}
    new = build(bins, ctx, seed, model.spec)
    x = carry(new, model, fit["x"])
    x[new.relation.shared] = 0.0
    return new, x


def _resume(model, state):
    """The position of a short fit in the full model. Powers and widths start on their laws."""
    if model.ids.tolist() != state["ids"]:
        raise ValueError("mode labels changed since exploration")
    x = np.zeros(model.ndim)
    for key, value in state["variables"].items():
        x[model.params.index[key]] = value
    if not np.isfinite(x).all():
        raise ValueError("nonfinite exploration start")
    return x
