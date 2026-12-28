"""The stage background: νmax, the background and the divided spectrum of every star.

Workflow: after lightcurves. It takes the power spectra and the starting νmax of the target table, or finds one with locate.py.
fit.py fits each spectrum. The table goes to all later stages, and S/B to collapse, evolution and explore.

Output. <star>.bg.parquet has freq_uHz, snr (spectrum / background, where the background is everything but the envelope) and
observed_background (its level in the spectrum as observed, including the effect of a high-pass filter). background_fits.csv
has one row per star, with these flags:

    numax_off      νmax is more than 20% from its start: a poor start, or the envelope has settled on something else
    no_env         no envelope: its height over the background (hbr) is below 0.05, or no larger than its error
    numax_bound    νmax is at the edge of its range. At the Nyquist frequency the star usually oscillates above it
    sig_bound      the width of the envelope is at a limit: it describes background, or only one or two peaks
    gran_collapse  no power above the first knee: a2, with a0 if its knee is there, is below half of a1
    c_bound        the exponent is at the edge of its range: not the spectrum of granulation
    short_lc       fewer than three bins below the first knee
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import batch
from ..folder import files
from ..lightcurves.filters import highpass_transfer
from ..lightcurves.spectrum import WINDOW_EDGES
from . import figures
from . import granulation as gran
from .fit import DWARFS, Settings, fit_background
from .granulation import NAMES, NUMAX, PG, C
from .leakage import HP_MIN, divided
from .locate import search

WINDOW_CENTRES = np.sqrt(WINDOW_EDGES[1:] * WINDOW_EDGES[:-1])
NYQUIST = 1e6 / (2 * 29.4244 * 60)  # of the long cadence of Kepler, in μHz
NUMAX_OFF, NO_ENVELOPE, COLLAPSED, FEWEST_BINS = 0.2, 0.05, 0.5, 3  # thresholds of the flags


def run(cfg, folder, targets):
    """Stage background: νmax, the background and S/B for every star."""
    opt = cfg.background
    if cfg.lightcurves.window:
        windows = {s: (WINDOW_CENTRES, pd.read_parquet(folder.window(s)).iloc[0].to_numpy(float)) for s in targets}
    else:
        windows = load_windows(opt.window_file) if opt.window_file else {}
    jobs = [dict(star=star, folder=folder, numax_start=t.numax_start, locate=opt.numax_start == "locate", window=windows.get(star),
                 fmin=opt.fmin, fmin_frac=opt.fmin_frac, settings=_settings(opt)) for star, t in targets.items()]
    folder.write("background", batch.run(_fit, jobs, cfg.project.workers))


def read_spectrum(path):
    """Read a spectrum: frequency, power and metadata. Empty bins and zero frequency are left out."""
    d = pd.read_parquet(path)
    nu, power = d["freq_uHz"].to_numpy(), d["psd"].to_numpy()
    m = np.isfinite(power) & (nu > 0)
    return nu[m], power[m], dict(d.attrs or {})


def load_windows(path):
    """Read the spectral windows of all stars from a table with the star and one column per bin of spectrum.WINDOW_EDGES."""
    d = pd.read_parquet(path).set_index("star")
    return {s: (WINDOW_CENTRES, row.to_numpy(float)) for s, row in d.iterrows()}


def _settings(opt):
    """The settings of a fit from the section [background] of the inlist. There a zero switches a prior off."""
    preset = DWARFS if opt.preset == "dwarf" else Settings(
        knees=None if opt.free_knees else opt.knees, exponent=None if opt.free_c else opt.fix_c, b_prior=opt.b_prior)
    around = preset.numax_range if opt.numax_range < 0 else opt.numax_range
    return replace(preset, numax_prior=opt.numax_prior, sig_prior=opt.sig_prior, numax_range=around, bin_frac=opt.bin_frac, alias=opt.alias)


def _fit(job):
    """Fit one star, and write its S/B spectrum and its figure."""
    clock, star, folder = time.perf_counter(), job["star"], job["folder"]
    nu, power, attrs = read_spectrum(folder.spectrum(star))
    guess, dnu, source = _start(job, nu, power)
    if not np.isfinite(guess):
        return dict(star=star, flag="not_fitted"), f"{star} not fitted: weak mode spacing and no numax_start in the target table"
    nyquist = NYQUIST if abs(nu[-1] / NYQUIST - 1) < 0.01 else float(nu[-1])
    fmin = max(job["fmin"], job["fmin_frac"] * guess)
    if highpass := float(attrs.get("highpass_sigma_d") or 0):
        power, lowest = divided(nu, power, highpass)
        fmin = max(fmin, lowest)
    fit = fit_background(nu, power, nyquist, guess, job["settings"], fmin, job["window"], highpass)

    parts = fit.parts(nu)
    background = sum(p for name, p in parts.items() if name != "envelope")
    observed = background * np.maximum(highpass_transfer(nu, highpass), HP_MIN) if highpass else background
    folder.new("background")
    pd.DataFrame(dict(freq_uHz=nu, snr=power / background, observed_background=observed)).to_parquet(
        folder.out / files("background", star)[0], compression="zstd")

    p = gran.physical(fit.theta)
    row = dict(star=star, **dict(zip(NAMES, p, strict=True)), **{f"e_{n}": e for n, e in zip(NAMES, np.append(p[:C], 1.0) * fit.error, strict=True)},
               nyquist=nyquist, nll=fit.nll, numax_start=guess, dnu_start=dnu, start_from=source)
    if highpass:
        row["highpass_d"] = highpass
    there = {name: float(q[0]) for name, q in fit.parts(p[[NUMAX]]).items()}
    level = sum(there.values()) - there["envelope"]
    row.update(window=job["window"] is not None, leak_numax=there["leak"] / level, hbr=there["envelope"] / level)
    row["flag"] = _flags(row, fit, float(np.median(np.diff(nu[:200]))))
    if path := folder.plot("background", star):
        figures.background(path, row, nu, power, parts)
    return row, (f"{star}: numax {row['numax']:.2f} (start {guess:.2f}, {source}), hbr {row['hbr']:.2f} {row['flag']}  "
                 f"[{time.perf_counter() - clock:.1f} s]")


def _start(job, nu, power):
    """The starting νmax, the Δν found with it, and where they come from. If locate finds nothing safe, the target table is used."""
    if job["locate"]:
        found, curves = search(nu, power)
        if curves and (path := job["folder"].plot("background", f"{job['star']}.locate")):
            figures.located(path, job["star"], found, curves)
        if np.isfinite(found["numax"]) and "weak" not in found["flag"]:
            return found["numax"], found["dnu"], "locate"
    return job["numax_start"], np.nan, "targets"


def _flags(row, fit, resolution):
    """The flags of a fit, see the top of this file."""
    found = dict(
        no_env=row["hbr"] < NO_ENVELOPE or not fit.error[PG] < 1,
        numax_bound="numax" in fit.at_bound,
        sig_bound="sig_env" in fit.at_bound,
        numax_off=abs(row["numax"] / row["numax_start"] - 1) > NUMAX_OFF,
        c_bound="c" in fit.at_bound,
        gran_collapse=np.hypot(row["a2"], row["a0"] * (row["b0"] > row["b1"])) < COLLAPSED * row["a1"],
        short_lc=FEWEST_BINS * resolution > row["b1"],
    )
    return ";".join(name for name, yes in found.items() if yes)
