"""Download Kepler and TESS light curves from MAST, and turn them into power spectra.

Workflow: the stage lightcurves, the first of a run. It takes the names of the stars and writes a power spectrum for each
(<star>.psd.parquet), if asked also the light curve and its spectral window. The next stage is background. The steps:
mast.py finds the files, product.py reads them, store.py keeps them on disk, filters.py cleans the light curve, spectrum.py
transforms it. A run can start from local light curves (input_dir), or skip this stage and use existing spectra.

From Python:

    lc = lightcurve("KIC 10289378")                       # table: time, flux, flux_err, segment
    lcs = lightcurves(["KIC10289378", "TIC261136679"])    # {name: table}
    nu, psd = power_spectrum(lc)                          # soloist.data.spectrum, μHz and ppm²/μHz

The light curve. Time is in days (BJD - 2454833 for Kepler, BJD - 2457000 for TESS), flux and flux_err in ppm of the
median of each file, segment is the quarter or sector. Its attrs describe the data: mission, id, files, cadence_s and
authors per segment, and coverage. Coverage lists the expected, received, failed and rejected files, and says whether
the light curve is complete and whether MAST was asked (verified). Check it before you use a partial light curve.

Options:

    cadence       Kepler: "long" (29.4 min, default) or "short" (58.8 s, several files per quarter).
                  TESS: "120" (default), "fast" (20 s) or "fast-binned" (20 s data averaged to 120 s in the sectors that
                  have them, 120 s data in the others). This is for SPOC. TESS-SPOC and QLP come from the full-frame
                  images (1800, 600 or 200 s) with any of the three.
    authors       Pipelines in order of preference, by default SPOC, TESS-SPOC, QLP. Every sector comes from the first
                  one that has the star. TASOC and TARS work too.
    flux_column   Default: PDCSAP_FLUX (Kepler, SPOC, TESS-SPOC), KSPSAP_FLUX or DET_FLUX (QLP), FLUX_CORR (TASOC). The
                  detrending of QLP suppresses oscillations below about 10 μHz. There SAP_FLUX with a high-pass filter
                  is better, see filters.py.
    quality       Which cadences to drop, see product.py.
    cache         Folder of the raw data, one file per star, or None. refresh asks MAST again and takes only new files,
                  offline never asks.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import batch
from . import figures, mast
from .filters import COLUMNS, highpass, rebin, sigma_clip
from .mast import AUTHORS, parse_target, target_name
from .product import clean, unpack
from .spectrum import power_spectrum, window_spectrum, write_spectrum
from .store import CACHE, Raw, is_complete, store_path

TIME_REF = {"kepler": "BKJD = BJD - 2454833", "tess": "BTJD = BJD - 2457000"}
BINNED_S = 120.0  # cadence of "fast-binned"
GROUP = 40  # stars whose light curves are in memory together
LONG = 300_000  # points from which one spectrum takes gigabytes and gets the machine for itself


def lightcurves(targets, mission=None, cadence=None, authors=AUTHORS, flux_column=None, quality="default", cache=CACHE,
                refresh=False, offline=False, workers=16):
    """Light curves of several stars: {name: table}. The files of all stars are downloaded by one pool of threads."""
    stars = {target_name(*star): star for star in (parse_target(t, mission) for t in targets)}
    paths = {name: store_path(*star, cadence, authors, cache) if cache else None for name, star in stars.items()}
    raw = {name: Raw.load(path) for name, path in paths.items()}
    if not offline:
        stale = [name for name, path in paths.items() if refresh or path is None or not is_complete(path)]
        _update({name: raw[name] for name in stale}, stars, paths, cadence, authors, workers)
    return {name: _join(name, stars[name], raw[name], cadence, flux_column, quality) for name in stars}


def lightcurve(target, **options):
    """Light curve of one star. The options are those of lightcurves."""
    return next(iter(lightcurves([target], **options).values()))


def _update(raw, stars, paths, cadence, authors, workers):
    """Ask MAST for the files of these stars, download the missing ones and store them."""
    of = lambda mission: {name: stars[name][1] for name in raw if stars[name][0] == mission}
    with ThreadPoolExecutor(workers) as pool:
        listed = dict(zip(of("kepler"), pool.map(lambda kic: mast.kepler_files(kic, cadence or "long"), of("kepler").values())))
        if tics := of("tess"):
            found = mast.tess_files(list(tics.values()), authors, cadence or "120")
            listed |= {name: found.get(tic, []) for name, tic in tics.items()}

        def get(name, f):
            try:
                return unpack(mast.fetch(f["url"]), f["file"])
            except Exception as error:
                warnings.warn(f"{name}: failed {f['file']}: {error}")

        coming = {name: {f["file"]: pool.submit(get, name, f) for f in files if f["file"] not in raw[name].files}
                  for name, files in listed.items()}
        for name, files in coming.items():
            arrived = {file: job.result() for file, job in files.items() if job.result() is not None}
            raw[name].add(listed[name], arrived)
            if paths[name]:
                raw[name].save(paths[name], *stars[name])


def _join(name, star, raw, cadence, flux_column, quality):
    """Join the files of a star to one light curve and describe its coverage."""
    verified = raw.expected is not None
    expected, received = set(raw.expected if verified else raw.files), set(raw.files)
    parts = {}
    for file, rows in raw.rows.groupby("file", sort=False, observed=True) if raw.rows is not None else ():
        if file not in expected:
            continue
        try:
            part = clean(rows, raw.files[file], file, flux_column, quality)
            if part.empty or not np.isfinite(part["flux"]).all():
                raise ValueError("no usable flux")
            parts[file] = part
        except Exception as error:
            warnings.warn(f"{name}: cannot use {file}: {error}")
    about = {file: raw.files[file] for file in parts}
    lc = pd.concat(parts.values(), ignore_index=True) if parts else pd.DataFrame({k: [] for k in COLUMNS}).astype({"segment": int})
    lc = lc.sort_values("time", kind="stable").reset_index(drop=True)
    coverage = dict(expected=sorted(expected) if verified else None, received=sorted(received & expected), failed=sorted(expected - received),
                    rejected=sorted((received & expected) - set(parts)), complete=bool(verified and expected and set(parts) == expected),
                    verified=verified)
    lc.attrs = dict(mission=star[0], id=star[1], name=name, coverage=coverage, time_ref=TIME_REF[star[0]], files=list(parts),
                    cadence_s={a["segment"]: a["cadence_s"] for a in about.values()},
                    authors={a["segment"]: a["author"] for a in about.values()},
                    flux_column=sorted({p.attrs["flux_column"] for p in parts.values()}))
    return rebin(lc, BINNED_S) if cadence == "fast-binned" else lc


def write(lc, path):
    """Write a light curve as .parquet, which keeps the attrs, or as text."""
    path, about = Path(path), lc.attrs
    if path.suffix == ".parquet":
        lc[COLUMNS].to_parquet(path, index=False)
    else:
        head = (f"{about.get('name', '')} {about.get('mission', '')}  time: {about.get('time_ref', '')} [d]; "
                f"flux, flux_err: ppm\nfiles: {' '.join(about.get('files', []))}\n{' '.join(COLUMNS)}")
        np.savetxt(path, lc[COLUMNS].to_numpy(), header=head, fmt=["%.7f", "%.3f", "%.3f", "%d"])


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
