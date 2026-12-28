"""The stage explore: Level 0 and the short fits.

Workflow: after background, first stage of the mode fit. It takes S/B and νmax. explore.py finds the starts. They are saved for
the stage peakbag.
"""
from dataclasses import astuple

from .. import batch
from ..modes.files import fitted, read_spectrum
from ..modes.model.regimes import Types
from . import figures
from .explore import explore_star


def run(cfg, folder, targets):
    """Stage explore: Level 0 and the short fits."""
    background, opt = folder.table("background"), cfg.explore
    jobs = [dict(fit=_fit, star=s, folder=folder, numax=float(background.numax[s]), mask_lines=opt.mask_lines,
                 options=dict(retain=opt.retain, types=Types(*astuple(cfg.modes)),
                              largest_split=(opt.max_split_branch, opt.max_split_clump))) for s in targets]
    folder.write("explore", batch.run(fitted, jobs, cfg.project.workers))


def _fit(star, folder, numax, mask_lines, options):
    """Stage explore for one star."""
    spectrum, _ = read_spectrum(folder, star, numax, mask_lines)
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
