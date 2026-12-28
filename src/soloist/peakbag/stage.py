"""The stage peakbag: Level 1, the full fits.

Workflow: after explore. It takes S/B and the saved starts. refine.py fits and chooses the model. The adopted fit goes to
summary.csv, and to the stages extensions and sampling.
"""
from .. import batch
from ..explore.explore import Exploration
from ..modes.evidence.confidence import Cuts
from ..modes.files import fitted, publish, read_spectrum
from ..modes.fit.competition import Margins
from ..modes.results import weak_ridge
from . import figures
from .refine import refine_star


def run(cfg, folder, targets):
    """Stage peakbag: the full fits of Level 1."""
    background, opt = folder.table("background"), cfg.peakbag
    cuts = Cuts(opt.lnk_threshold, opt.lnk_ridge, opt.lnk_isolated, opt.lnk_off_ridge)
    margins = Margins(opt.margin_subgiant, opt.margin_giant, opt.margin_low_giant, opt.margin_quadrupoles, opt.margin_presence)
    jobs = [dict(fit=_fit, star=s, folder=folder, numax=float(background.numax[s]), nyquist=background.nyquist[s],
                 cuts=cuts, margins=margins) for s in targets]
    folder.write("peakbag", batch.run(fitted, jobs, cfg.project.workers))


def _fit(star, folder, numax, nyquist, cuts, margins):
    """Stage peakbag for one star, from what explore saved."""
    found = Exploration.load(folder.root / "explore" / star)
    if found.handoff["star"] != star or found.handoff["numax"] != numax:
        raise ValueError(f"stale exploration for {star}")
    spectrum, level = read_spectrum(folder, star, numax, found.handoff.get("mask_lines"))
    result = refine_star(spectrum, found, level=level, nyquist=nyquist, cuts=cuts, margins=margins)
    out, best = folder.new("peakbag"), result.best
    result.save(out / "models" / star)
    publish(out, star, best, lists=True)
    flags = ["" if result.status in ("selected", "single") else result.status,
             "changed_pattern" if best.row["rank_changed"] else ""]
    row = best.row | dict(best_model=result.best_model, selection_status=result.status, flag=";".join(filter(None, flags)),
                          weak_ridge=weak_ridge(best.row))
    if path := folder.plot("peakbag", star):
        figures.fit(path, row, result)
        figures.echelles(folder.plot("peakbag", f"{star}.echelle"), row, result)
    return row, f"{result.status} {result.best_model} {row['n_detected']}/{row['n_modes']}"
