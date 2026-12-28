"""The stage collapse: Δν, ε and the ridges of every star.

Workflow: after background. It takes S/B and νmax, and chooses where to scan Δν. ridges.py does the fit. The table goes to the
stage evolution and to summary.csv.

Range of Δν: around the value that locate found with νmax, else around that of the target table, else around 0.263 νmax^0.772.
The setting dnu_scan_range has a width for each: ± 4%, 5% and 25%. The clump needs the last: with ± 15% its stars of lowest and
highest mass, 3% of the giants, end at the limit.
"""
import time

import numpy as np
import pandas as pd

from .. import batch
from ..folder import observed_level
from ..lightcurves.spikes import clean_spikes
from ..scaling import dnu_scaling
from . import figures
from .ridges import Settings, dwarf, fit_ridges

DWARF_DNU = 25.0  # μHz, from which preset auto takes the settings of dwarfs


def run(cfg, folder, targets):
    """Stage collapse: Δν, ε and the ridges for every star."""
    opt, background, jobs = cfg.collapse, folder.table("background"), []
    for star, t in targets.items():
        b = background.loc[star]
        if np.isfinite(b.dnu_start):
            dnu, source = b.dnu_start, "locate"
        elif np.isfinite(t.dnu_start):
            dnu, source = t.dnu_start, "targets"
        else:
            dnu, source = dnu_scaling(b.numax), "scaling"
        own = source == "targets" and np.isfinite(t.dnu_scan_range)
        width = t.dnu_scan_range if own else getattr(opt.dnu_scan_range, source)
        settings = Settings(n_dnu=opt.n_dnu, dnu_scan_range=width, eps_sigma=opt.eps_sigma, use_l1=opt.use_l1)
        if opt.preset == "dwarf" or opt.preset == "auto" and dnu > DWARF_DNU:
            settings = dwarf(settings, t.teff)
        jobs.append(dict(star=star, folder=folder, numax=float(b.numax), dnu_start=float(dnu), start_from=source, settings=settings,
                         sig_env=float(b.sig_env), nyquist=float(b.nyquist)))
    folder.write("collapse", batch.run(_fit, jobs, cfg.project.workers), digits=6)


def _fit(job):
    """Fit one star from its S/B spectrum, and draw the figure."""
    clock, star, folder = time.perf_counter(), job["star"], job["folder"]
    d = pd.read_parquet(folder.ratio(star))
    nu = d["freq_uHz"].to_numpy()
    snr, combs = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu_start"])
    start = dict(star=star, start_from=job["start_from"], dnu_scan_range=job["settings"].dnu_scan_range)
    try:
        fit = fit_ridges(nu, snr, job["numax"], job["dnu_start"], job["settings"], observed_level(d, folder.spectrum(star)), job["sig_env"], job["nyquist"])
    except ValueError as error:  # a spectrum that allows no fit, not a broken program
        return start | dict(numax=job["numax"], dnu_start=job["dnu_start"], flag="not_fitted", quality="bad"), f"{star} not fitted: {error}"
    row = start | fit.row | dict(n_comb=sum(len(lines) for _, lines, _ in combs))
    if combs:
        row["flag"] = ";".join(filter(None, (row["flag"], "comb_removed")))
    if path := folder.plot("collapse", star):
        figures.collapse(path, row, fit)
    return row, (f"{star}: dnu {row['dnu']:.4f} (start {job['dnu_start']:.3f}, {job['start_from']}), eps {row['eps']:.3f} {row['flag']}  "
                 f"[{time.perf_counter() - clock:.1f} s]")
