"""Rebuild saved fits to go on from, and put the outcomes of all effects into one row.

Workflow: stages extensions and sampling. Both start by reopening the fit of the stage before.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..explore.explore import Exploration
from ..modes.evidence.confidence import Cuts
from ..modes.files import read_spectrum
from ..modes.fit.fitting import build, candidate, window
from ..modes.fit.inference import optimize
from ..modes.model.physics import ModelSpec
from ..modes.results import FitResult


def columns(found):
    """All outcomes in one row. Every value has the name of its effect, or final, in front."""
    return {f"{name}_{k}": v for name, e in found.items() for k, v in e.row.items() if k != "name"}


def reopen(folder, spectrum, level=None, nyquist=None):
    """Rebuild the adopted fit of a saved star on the same spectrum, as a FitResult.

    level and nyquist are those of refine.refine_star.
    """
    folder = Path(folder)
    search = Exploration.load(folder / "exploration")
    bins, keep, signature = window(spectrum, search.handoff["numax"], search.handoff["half_width"])
    if signature != search.handoff["spectrum"]:
        raise ValueError("the spectrum differs from the one that was fitted")
    comparison = pd.read_csv(folder / "comparison.csv")
    best = comparison.name[0]
    row = dict(level=None if level is None else np.asarray(level)[keep], nyquist=nyquist)
    adopted, cuts = _rebuild(folder / best, bins, search.handoff, row)
    return FitResult(best, "reopened", comparison, {best: adopted}, *bins, cuts, search)


def reopen_star(star, folder, nyquist):
    """The adopted fit of Level 1 of a star, rebuilt from its files in the run folder."""
    fits = folder.root / "peakbag/models" / star
    ctx = Exploration.load(fits / "exploration").handoff
    spectrum, level = read_spectrum(folder, star, ctx["numax"], ctx.get("mask_lines"))
    return reopen(fits, spectrum, level, nyquist)


def reopen_final(folder, result):
    """Rebuild the final fit of Level 2 from its folder, for the reopened star. If it has no effect in it, the fit of Level 1 is returned."""
    path = Path(folder) / "final"
    if not (path / "chart.json").exists():
        return result.best
    row = {key: result.best.solver[0].row.get(key) for key in ("level", "nyquist")}
    return _rebuild(path, (result.frequency, result.spectrum), result.exploration.handoff, row)[0]


def _rebuild(folder, bins, handoff, row):
    """Rebuild the fit that Candidate.save left in a folder, with its cuts. row says what the tables need to know of the spectrum."""
    chart = json.loads((folder / "chart.json").read_text())
    spec = chart["spec"] | dict(split_p=tuple(chart["spec"]["split_p"]))
    model = build(bins, handoff, chart["seed"], ModelSpec(**spec))
    stored = pd.read_csv(folder / "parameters.csv")
    if stored.parameter.tolist() != model.params.names:
        raise ValueError("the saved parameters belong to another model")
    model.row.update(row)
    fit, cuts = optimize(model, initial=stored.solver_map.to_numpy()), Cuts(**chart["cuts"])
    found = candidate(model, fit, cuts, evidence=False)
    found.modes = pd.read_csv(folder / "modes.csv")  # which modes are detected was settled with their full evidence
    return found, cuts
