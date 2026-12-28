"""The stage sampling: Level 3, the posterior of the final fit.

Workflow: the last stage, off by default. It reopens the final fit of the stage extensions, or that of peakbag if no extension is
switched on. sample.py runs the chains. Medians and intervals go to summary.csv.
"""
import shutil
from dataclasses import asdict
from zlib import crc32

import pandas as pd

from .. import batch
from ..config import after_fit
from ..extensions.store import reopen_final, reopen_star
from ..folder import TABLE
from ..modes.files import fitted
from . import figures
from .priors import Density
from .sample import sample, sample_files


def run(cfg, folder, targets):
    """Stage sampling: Level 3, the posterior of the final fit."""
    background, opt = folder.table("background"), cfg.sampling
    priors = {name: Density(*([value] if isinstance(value, str) else value)) for name, value in asdict(opt.priors).items() if value != "fit"}
    options = dict(priors=priors, chains=opt.chains, min_ess=opt.min_ess, max_minutes=opt.max_minutes)
    jobs = [dict(fit=_fit, star=s, folder=folder, nyquist=background.nyquist[s], extended=bool(after_fit(cfg)),
                 keep=(opt.save_samples, opt.save_mode_samples), corner=opt.corner, options=options) for s in targets]
    # A star may take all of its time, and then some to finish.
    folder.write("sampling", batch.run(fitted, jobs, cfg.project.workers, stall=max(batch.STALL_S, 120 * opt.max_minutes)))


def _fit(star, folder, nyquist, extended, keep, corner, options):
    """Stage sampling for one star.

    extended says whether the stage extensions is part of the run. keep holds the two switches for saving the draws: of the star,
    and of its modes.
    """
    stored = _stored_samples(star, folder, keep) if star in folder.current else None
    if stored:
        (row, parameters, draws), message = stored, "samples kept"
    else:
        result = reopen_star(star, folder, nyquist)
        fit = reopen_final(folder.root / "extensions/models" / star, result) if extended else result.best
        found = sample(fit, seed=crc32(star.encode()), **options)
        found.save(folder.new("sampling"), star, *keep)
        row, parameters, draws = dict(best_model=result.best_model) | found.row(), found.parameters, found.draws
        message = f"{row['flag'] or 'converged'}, {row['n_draws']} draws worth {row['ess']:.0f} in {row['slowest']}"
    if path := folder.plot("sampling", star):
        figures.corner(path, row | dict(star=star), parameters, draws, corner)
    return row, message


def _stored_samples(star, folder, keep):
    """Take over the samples of an earlier run: the row, the parameters and the draws of the star. None if a file is missing."""
    old, new = folder.root / "sampling", folder.new("sampling")
    parameters, modes, draws, mode_draws = sample_files(star)
    if not all((old / name).exists() for name in (draws, *([mode_draws] if keep[1] else []))):
        return None
    for name in (parameters, modes, *(name for name, on in zip((draws, mode_draws), keep) if on)):
        (new / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(old / name, new / name)
    row = pd.read_csv(folder.root / TABLE["sampling"], float_precision="round_trip", dtype={"flag": str}).set_index("star").loc[star]
    return row.drop("time").fillna({"flag": ""}).to_dict(), pd.read_csv(old / parameters), pd.read_parquet(old / draws)
