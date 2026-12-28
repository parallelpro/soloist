"""The stage lightcurves: a power spectrum for every star, from MAST or from local light curves.

Workflow: the first stage of a run. It takes the names of the stars and writes <star>.psd.parquet, and if asked the light curve,
its spectral window and a figure. The next stage is background. curves.py gets the light curves, filters.py cleans them and
spectrum.py transforms them.
"""
from pathlib import Path

import pandas as pd

from .. import batch
from . import figures
from .curves import lightcurves, write
from .filters import highpass, rebin, sigma_clip
from .spectrum import power_spectrum, window_spectrum, write_spectrum

GROUP = 40  # stars whose light curves are in memory together
LONG = 300_000  # points from which one spectrum takes gigabytes and gets the machine for itself


def run(cfg, folder, targets):
    """Stage lightcurves: a power spectrum for every star."""
    opt, stars, workers = cfg.lightcurves, list(targets), cfg.project.workers
    folder.new("lightcurves")
    for i in range(0, len(stars), GROUP):
        group = stars[i:i + GROUP]
        if opt.input_dir:
            curves = {star: _from_file(Path(opt.input_dir) / f"{star}.lc.parquet", star, opt.flux) for star in group}
        else:
            curves = _from_mast(group, opt, workers)
        jobs = [dict(star=star, folder=folder, lc=_filtered(star, _checked(star, lc, opt.allow_partial), opt), opt=opt)
                for star, lc in curves.items()]
        many = [len(job["lc"]) > LONG for job in jobs]
        batch.run(_products, [job for job, long in zip(jobs, many) if not long], workers)
        batch.run(_products, [job for job, long in zip(jobs, many) if long])


def _from_file(path, star, flux):
    """Read a local light curve with time in days and flux in ppm. flux_err and segment are optional."""
    lc = pd.read_parquet(path)
    if "flux" not in lc and "sap" in lc and flux.upper() == "SAP_FLUX":  # files with one column per flux and sector
        lc = lc.rename(columns={"sap": "flux", "sector": "segment"})
        lc = lc[lc["flux"].notna()].reset_index(drop=True).astype({"flux": float})
        lc.attrs = dict(mission="tess", name=star)  # they describe their sectors in another form
    if not {"time", "flux"} <= set(lc):
        raise ValueError(f"{path}: expected time and flux")
    return lc.assign(**{k: v for k, v in dict(segment=0, flux_err=float("nan")).items() if k not in lc})


def _from_mast(stars, opt, workers):
    """Light curves of the stars of a run, with the options of the inlist."""
    return lightcurves(stars, cadence=None if opt.cadence == "auto" else opt.cadence, authors=opt.pipelines, flux_column=opt.flux or None,
                       quality=int(opt.quality) if opt.quality.isdecimal() else opt.quality, refresh=opt.refresh, offline=opt.offline,
                       workers=workers)


def _checked(star, lc, allow_partial):
    """Refuse an empty light curve, and an incomplete one unless allow_partial is set."""
    coverage = lc.attrs.get("coverage", {})
    if coverage and not (coverage["complete"] and coverage["verified"]) and not allow_partial:
        raise ValueError(f"{star}: incomplete or unverified light curve, retry online or set lightcurves.allow_partial")
    if lc.empty:
        raise ValueError(f"{star}: no light curve data")
    if not lc["time"].is_monotonic_increasing or lc[["time", "flux"]].isna().any().any():
        raise ValueError(f"{star}: time and flux must be complete and sorted by time")
    return lc


def _filtered(star, lc, opt):
    """Apply the filters that the inlist asks for."""
    if opt.rebin_seconds:
        lc = rebin(lc, opt.rebin_seconds)
    if opt.highpass_days:
        lc = highpass(lc, opt.highpass_days, opt.sigma_clip)
    elif opt.sigma_clip:
        lc = sigma_clip(lc, opt.sigma_clip)
    if len(lc) < 3:
        raise ValueError(f"{star}: too few cadences")
    return lc


def _products(job):
    """Write the spectrum of one star, and its light curve, window and figure if asked for."""
    star, folder, lc, opt = (job[k] for k in ("star", "folder", "lc", "opt"))
    out = folder.new("lightcurves")
    if opt.save_lightcurves:
        write(lc, out / f"{star}.lc.parquet")
    nu, psd = power_spectrum(lc)
    keep = {k: lc.attrs[k] for k in ("highpass_sigma_d",) if k in lc.attrs}
    write_spectrum(nu, psd, out / f"{star}.psd.parquet", dict(name=star, coverage=lc.attrs.get("coverage", {}), **keep))
    if opt.window:
        _, window = window_spectrum(lc)
        pd.DataFrame([window], columns=list(map(str, range(len(window))))).to_parquet(out / f"{star}.window.parquet", index=False)
    if path := folder.plot("lightcurves", star):
        figures.lightcurve(path, star, lc, nu, psd)
    return {}, f"{star}: {len(lc)} points"
