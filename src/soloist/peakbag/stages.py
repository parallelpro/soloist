"""The four stages of the mode fit: explore, peakbag, extensions and sampling.

Workflow: the pipeline calls the functions explore, peakbag, extensions and sampling, in this order, after the stage
background. Each reads what it needs from the run folder, calls the code of its level for every star, and writes tables and
figures. The science is in the modules it calls:

    explore      Level 0 and the short fits    explore.explore_star
    peakbag      Level 1, the full fits        refine.refine_star
    extensions   Level 2, further effects      extensions.extend and combine
    sampling     Level 3, the posterior        sampling.sample

To fit one spectrum without a run folder, use levels.fit_star.
"""

import shutil
from dataclasses import asdict, astuple
from time import perf_counter

from zlib import crc32

import numpy as np
import pandas as pd

from .. import batch
from ..config import after_fit, surface_rotation
from ..data.spikes import clean_spikes, mask_cadence_lines
from ..envelope.locate import dnu_scaling
from ..folder import TABLE
from . import figures
from .confidence import Cuts
from .extensions import (BuoyancyGlitch, ConvectionGlitch, CoreEnvMisalignment, HeliumGlitch, MagneticSplitting, columns, combine, extend,
                          reopen, reopen_final, save, surface_rates)
from .competition import Margins
from .explore import Exploration, explore_star
from .refine import refine_star
from .regimes import Types, Unfit
from .results import weak_ridge
from .sampling import sample, sample_files
from .sampling.priors import Density


def _spectrum(folder, star, numax, mask_lines):
    """Read the S/B of a star without instrumental lines: (frequency, S/B), and the level of the background."""
    data = pd.read_parquet(folder.ratio(star))
    f = data.freq_uHz.to_numpy()
    y, _ = clean_spikes(f, data.snr.to_numpy(), numax, dnu_scaling(numax))
    if mask_lines:
        y, _ = mask_cadence_lines(f, y)
    return (f, y), data.get("observed_background")


def _publish(out, label, fit, lists=False):
    """Write the tables of a fit: detected modes, their components and covariance, and with lists all modes of the model."""
    tables = {"modes": (fit.modes, "modes"), "components": (fit.components, "components")}
    if lists:
        tables["lists"] = fit.predictions, "list"
    for sub, (table, suffix) in tables.items():
        (out / sub).mkdir(parents=True, exist_ok=True)
        table.to_csv(out / sub / f"{label}.{suffix}.csv", index=False)
    (out / "covariance").mkdir(exist_ok=True)
    np.savez(out / "covariance" / f"{label}.npz", **fit.covariance)


def _fitted(job):
    """Run job["fit"], and return its row and a message. A star whose spectrum allows no fit gets a row with the reason."""
    start = perf_counter()
    try:
        row, message = job["fit"](**{k: v for k, v in job.items() if k != "fit"})
    except Unfit as error:
        row, message = dict(flag="not_fitted", reason=str(error)), f"not fitted: {error}"
    seconds = perf_counter() - start
    return dict(star=job["star"]) | row | dict(time=seconds), f"{job['star']} {message} [{seconds:.1f} s]"


def _explore(star, folder, numax, mask_lines, options):
    """Stage explore for one star."""
    spectrum, _ = _spectrum(folder, star, numax, mask_lines)
    found = explore_star(spectrum, numax=numax, star=star, **options)
    if mask_lines:
        found.handoff["mask_lines"] = True  # the detailed fits must see the same spectrum
    found.save(folder.new("explore") / star)
    first = found.trials.iloc[0].to_dict()
    retained = int(found.trials.retained.sum())
    row = first | dict(flag="", regime=found.handoff["level0"]["regime"], n_trials=len(found.trials), n_retained=retained)
    if path := folder.plot("explore", star):
        figures.starts(path, row | dict(star=star, numax=numax), spectrum, found)
    return row, f"{row['name']} {retained} retained"


def _peakbag(star, folder, numax, nyquist, cuts, margins):
    """Stage peakbag for one star, from what explore saved."""
    found = Exploration.load(folder.root / "explore" / star)
    if found.handoff["star"] != star or found.handoff["numax"] != numax:
        raise ValueError(f"stale exploration for {star}")
    spectrum, level = _spectrum(folder, star, numax, found.handoff.get("mask_lines"))
    result = refine_star(spectrum, found, level=level, nyquist=nyquist, cuts=cuts, margins=margins)
    out, best = folder.new("peakbag"), result.best
    result.save(out / "models" / star)
    _publish(out, star, best, lists=True)
    flags = ["" if result.status in ("selected", "single") else result.status,
             "changed_pattern" if best.row["rank_changed"] else ""]
    row = best.row | dict(best_model=result.best_model, selection_status=result.status, flag=";".join(filter(None, flags)),
                          weak_ridge=weak_ridge(best.row))
    if path := folder.plot("peakbag", star):
        figures.fit(path, row, result)
        figures.echelles(folder.plot("peakbag", f"{star}.echelle"), row, result)
    return row, f"{result.status} {result.best_model} {row['n_detected']}/{row['n_modes']}"


def _reopened(star, folder, nyquist):
    """The adopted fit of Level 1, rebuilt from its files."""
    fits = folder.root / "peakbag/models" / star
    ctx = Exploration.load(fits / "exploration").handoff
    spectrum, level = _spectrum(folder, star, ctx["numax"], ctx.get("mask_lines"))
    return reopen(fits, spectrum, level, nyquist)


def _extensions(star, folder, nyquist, effects):
    """Stage extensions for one star: every effect alone, then all detected ones together."""
    result = _reopened(star, folder, nyquist)
    found = extend(result, effects)
    detected = [name for name, e in found.items() if e.row["detected"]]
    found["final"] = combine(result, found)
    out = folder.new("extensions")
    save(found, out / "models" / star, result.cuts)
    if path := folder.plot("extensions", star):
        figures.gains(path, star, result)
    for name in (*detected, "final"):
        if found[name].candidate is not None:
            _publish(out, f"{star}.{name}", found[name].candidate)
    return columns(found), f"{', '.join(detected) or 'nothing'} detected"


def _sampling(star, folder, nyquist, extended, keep, corner, options):
    """Stage sampling for one star.

    extended says whether the stage extensions is part of the run. keep holds the two switches for saving the draws: of the star,
    and of its modes.
    """
    stored = _stored_samples(star, folder, keep) if star in folder.current else None
    if stored:
        (row, parameters, draws), message = stored, "samples kept"
    else:
        result = _reopened(star, folder, nyquist)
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


def explore(cfg, folder, targets):
    """Stage explore: Level 0 and the short fits."""
    background, opt = folder.table("background"), cfg.explore
    jobs = [dict(fit=_explore, star=s, folder=folder, numax=float(background.numax[s]), mask_lines=opt.mask_lines,
                 options=dict(retain=opt.retain, types=Types(*astuple(cfg.modes)),
                              largest_split=(opt.max_split_branch, opt.max_split_clump))) for s in targets]
    folder.write("explore", batch.run(_fitted, jobs, cfg.project.workers))


def peakbag(cfg, folder, targets):
    """Stage peakbag: the full fits of Level 1."""
    background, opt = folder.table("background"), cfg.peakbag
    cuts = Cuts(opt.lnk_threshold, opt.lnk_ridge, opt.lnk_isolated, opt.lnk_off_ridge)
    margins = Margins(opt.margin_subgiant, opt.margin_giant, opt.margin_low_giant, opt.margin_quadrupoles, opt.margin_presence)
    jobs = [dict(fit=_peakbag, star=s, folder=folder, numax=float(background.numax[s]), nyquist=background.nyquist[s],
                 cuts=cuts, margins=margins) for s in targets]
    folder.write("peakbag", batch.run(_fitted, jobs, cfg.project.workers))


def _effects(on, rate):
    """The effects to test in a star: those switched on in the inlist, with the surface rotation of the star if known."""
    effects = []
    for name, opt in on.items():
        gain = opt.detection_gain
        if name == "magnetic_splitting":
            effects.append(MagneticSplitting(gain))
        elif name == "acoustic_glitch":
            if opt.zones != "convection":
                effects.append(HeliumGlitch(gain, opt.helium_depths))
            if opt.zones != "helium":
                effects.append(ConvectionGlitch(gain, opt.convection_depths))
        elif name == "buoyancy_glitch":
            effects.append(BuoyancyGlitch(gain, opt.locations))
        elif name == "core_env_misalignment":
            effects.append(CoreEnvMisalignment(gain, rate))
    return effects


def extensions(cfg, folder, targets):
    """Stage extensions: the effects of Level 2 that the inlist switches on."""
    background, rates = folder.table("background"), surface_rates(surface_rotation(cfg))
    jobs = [dict(fit=_extensions, star=s, folder=folder, nyquist=background.nyquist[s], effects=_effects(after_fit(cfg), rates.get(s, ())))
            for s in targets]
    folder.write("extensions", batch.run(_fitted, jobs, cfg.project.workers))


def sampling(cfg, folder, targets):
    """Stage sampling: Level 3, the posterior of the final fit."""
    background, opt = folder.table("background"), cfg.sampling
    priors = {name: Density(*([value] if isinstance(value, str) else value)) for name, value in asdict(opt.priors).items() if value != "fit"}
    options = dict(priors=priors, chains=opt.chains, min_ess=opt.min_ess, max_minutes=opt.max_minutes)
    jobs = [dict(fit=_sampling, star=s, folder=folder, nyquist=background.nyquist[s], extended=bool(after_fit(cfg)),
                 keep=(opt.save_samples, opt.save_mode_samples), corner=opt.corner, options=options) for s in targets]
    # A star may take all of its time, and then some to finish.
    folder.write("sampling", batch.run(_fitted, jobs, cfg.project.workers, stall=max(batch.STALL_S, 120 * opt.max_minutes)))
