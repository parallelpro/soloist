"""Fit granulation, white noise and the oscillation envelope to a spectrum, and divide the spectrum by the background.

Workflow: the stage background, after lightcurves. It takes the power spectrum and a starting νmax, and gives νmax, the
width of the envelope and S/B (spectrum / background). Every later stage works on this S/B.

The model is in granulation.py, the power leaked by the gaps of the light curve in leakage.py, the optimizer in
likelihood.py. The fit maximises the likelihood of a spectrum with chi-square noise of 2 degrees of freedom.

By default both granulation knees follow the fitted νmax (Kallinger et al. 2014) and the exponent is 4. This leaves 8 free
parameters. νmax has no prior, because a catalogue value usually comes from the same light curve: it is only the start.
There are hard limits instead. νmax stays in the fitted range, and the FWHM of the envelope lies between 3 bins or 0.05 νmax
and νmax.

The first of the three components of the background is fitted from two starts: with a knee far below the others, where it
describes activity and slow trends, and with one near νmax (for dwarfs far above it). The better fit is kept.

The preset dwarf is for main-sequence stars and subgiants in short cadence. These show one knee near 0.3 νmax^0.97, an
exponent of 1.4-2.7 and a slowly falling pedestal. The giant model would compensate with a very wide envelope. So the
knees and the exponent are free, the FWHM is at most 0.6 νmax, and νmax stays within 10% of its start. The start should come
from the spacing of the modes (numax_start = "locate"). The envelope alone settles 10-25% too low in one star of five, on a
shoulder of the background.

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

Validation. 0.12 s per star.

- 1663 Kepler red giants in long cadence without a flag, against Yu et al. (2018): νmax +0.55%, scatter 1.36%, more than 5%
  off in 68.
- Kepler short cadence, started from locate: νmax over the literature value is 1.00 with a scatter of 4% in 64 main-sequence
  stars, and 0.99 with 3% in 36 subgiants. 89 and 86% are within 10%.
- Fixed knees are rejected at p < 0.001 in 3-25% of the giants below νmax = 100 μHz and in 51% above, an exponent of 4 in
  12-33%. They stay the default, because with free ones the second component and the envelope can change places, and one
  component collapses in twice as many stars.
- The leakage matters below νmax = 5 μHz. Without it νmax is 8% too low at 1-3 μHz.
"""

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .. import batch
from ..data.filters import highpass_transfer
from ..data.spectrum import WINDOW_EDGES
from ..folder import files
from . import figures
from . import granulation as gran
from .granulation import B1, B2, C, DWARF, FWHM, GIANT, KNEES, NAMES, NUMAX, PG, SIG, WHITE, Limits
from .leakage import HP_MIN, Leakage, divided
from .likelihood import curvature, maximize
from .locate import search

WINDOW_CENTRES = np.sqrt(WINDOW_EDGES[1:] * WINDOW_EDGES[:-1])
NYQUIST = 1e6 / (2 * 29.4244 * 60)  # of the long cadence of Kepler, in μHz
NARROWEST = 3.0, 0.05  # lowest FWHM of the envelope: in bins of the spectrum, and over νmax
PINNED = 0.02, 0.1  # widths about the start of ln νmax and ln σ/νmax, while the background settles
SETTLING = 30  # steps of that
NUMAX_OFF, NO_ENVELOPE, COLLAPSED, FEWEST_BINS = 0.2, 0.05, 0.5, 3  # thresholds of the flags


@dataclass(frozen=True)
class Settings:
    """What is free in the fit. Widths are those of Gaussian priors, None means no prior."""

    limits: Limits = GIANT
    knees: tuple | None = KNEES  # k1, e1, k2, e2 of b = k νmax^e, or None to fit the knees
    exponent: float | None = 4.0  # or None to fit it
    first_knees: tuple = (1.0, 30.0)  # starts of b0, over its usual value of 0.1 b1
    b_prior: float = 0.1  # width in ln b of free knees
    c_prior: float = 1.2  # width of a free exponent about 4
    numax_prior: float | None = None  # width in ln νmax
    sig_prior: float | None = None  # width in ln σ/νmax
    numax_range: float | None = None  # hard bounds of νmax, as a fraction of its start
    bin_frac: float = 0.002  # widest bins over ν. 0 fits the spectrum as it is
    alias: bool = False  # add the power reflected at the Nyquist frequency


DWARFS = Settings(limits=DWARF, knees=None, exponent=None, first_knees=(1.0, 100.0), b_prior=5.0, c_prior=20.0, numax_range=0.1)


@dataclass(frozen=True)
class Fit:
    """Result of a fit: the best parameters theta (see granulation.py), their errors, -ln L, and the parameters at a limit."""

    theta: np.ndarray
    error: np.ndarray
    nll: float
    at_bound: tuple
    nyquist: float
    leakage: Leakage | None = None

    def parts(self, nu):
        """Power density of every part of the model at the frequencies nu."""
        names = "low", "gran1", "gran2", "envelope", "white"
        leak = self.leakage.at(nu)(gran.signal(self.theta, self.leakage.grid)[:, None])[:, 0] if self.leakage else np.zeros_like(nu)
        return dict(zip(names, gran.components(self.theta, nu, self.nyquist), strict=True), leak=leak)


def fit_background(nu, power, nyquist, numax_start, settings=Settings(), fmin=0.1, window=None, highpass=None):
    """Fit the background and the envelope to the spectrum above fmin (μHz), starting from νmax = numax_start.

    window holds the frequencies and values of the spectral window, or None for no leakage. If the light curve went through a
    high-pass filter of σ = highpass days, power and fmin must be those of leakage.divided.
    """
    resolution = float(np.median(np.diff(nu[:200])))
    nu, power = nu[nu > fmin], power[nu > fmin]
    leakage = Leakage(nu[0], window, resolution, nyquist, highpass) if window is not None else None
    x, y, k = rebin(nu, power, settings.bin_frac) if settings.bin_frac else (nu, power, np.ones_like(nu))
    spectrum = _Model(x, nyquist, leakage, settings.alias)

    start = np.append(gran.guess(nu, power, nyquist, numax_start), 4.0)
    start[SIG] -= start[NUMAX]
    T, constant, free = _coordinates(settings)
    low, high = _range(settings, numax_start, nu[0], 2 * nyquist if settings.alias else nu[-1])
    numax, sig = np.searchsorted(free, (NUMAX, SIG))

    def bounds(phi):
        """Lowest and highest parameters. The smallest width of the envelope depends on νmax."""
        lowest = np.tile(low[free], (len(phi), 1))
        bins = NARROWEST[0] * resolution / np.exp(np.clip(phi[:, numax], low[NUMAX], high[NUMAX]))
        lowest[:, sig] = np.minimum(np.log(np.maximum(bins, NARROWEST[1])) - FWHM, high[SIG])
        return lowest, high[free]

    def model(phi, rows):
        m, slopes = spectrum(phi @ T.T + constant)
        return m, slopes @ T

    def widths(numax, sig, c):
        w = np.full(len(NAMES), np.inf)
        w[[NUMAX, SIG, B1, B2, C]] = numax or np.inf, sig or np.inf, settings.b_prior, settings.b_prior, c
        return w[free]

    centre = start[free]
    phi = np.tile(centre, (len(settings.first_knees), 1))
    phi[:, 1] += np.log(settings.first_knees)
    phi, _ = maximize(model, phi, y, k, bounds, centre, widths(*PINNED, 0.1), SETTLING)
    final = widths(settings.numax_prior, settings.sig_prior, settings.c_prior)
    phi, nll = maximize(model, phi, y, k, bounds, centre, final)
    best = np.argmin(nll)
    lowest, highest = bounds(phi)
    phi, lowest = phi[best], lowest[best]
    try:
        root = np.linalg.inv(curvature(model, phi, y, k, centre, final))
        error = np.sqrt(np.abs(np.einsum("ij,jk,ik->i", T, root, T)))
    except np.linalg.LinAlgError:
        error = np.full(len(NAMES), np.nan)
    at_bound = tuple(NAMES[free[i]] for i in np.flatnonzero((phi - lowest < 1e-3) | (highest - phi < 1e-3)))
    return Fit(T @ phi + constant, error, float(nll[best]), at_bound, nyquist, leakage)


class _Model:
    """The model spectrum at the frequencies nu, and its derivatives, for rows of theta."""

    def __init__(self, nu, nyquist, leakage, alias):
        self.parts = [(x, gran.apodization(x, nyquist)) for x in ((nu, 2 * nyquist - nu) if alias else (nu,))]
        self.grid, self.leak = (leakage.grid, leakage.at(nu)) if leakage else (None, None)

    def __call__(self, theta):
        m, slopes = 0.0, 0.0
        for x, eta2 in self.parts:
            s, d = gran.signal(theta, x, slopes=True)
            m, slopes = m + eta2 * s, slopes + eta2[:, None] * d
        if self.leak:
            s, d = gran.signal(theta, self.grid, slopes=True)
            leaked = self.leak(np.concatenate([s[..., None], d], axis=-1))
            m, slopes = m + leaked[..., 0], slopes + leaked[..., 1:]
        slopes[..., WHITE] = white = np.exp(theta[:, [WHITE]])
        return m + white, slopes


def _coordinates(settings):
    """The matrix T, the offset t0 and the indices of the free parameters φ, with theta = T φ + t0.

    φ has ln(σ/νmax) in place of ln σ, and leaves out what is tied or fixed.
    """
    T, constant, free = np.eye(len(NAMES)), np.zeros(len(NAMES)), np.ones(len(NAMES), bool)
    T[SIG, NUMAX] = 1.0
    if settings.knees:
        k1, e1, k2, e2 = settings.knees
        T[B1, NUMAX], T[B2, NUMAX], constant[B1], constant[B2] = e1, e2, np.log(k1), np.log(k2)
        free[[B1, B2]] = False
    if settings.exponent is not None:
        constant[C], free[C] = settings.exponent, False
    return T[:, free], constant, np.flatnonzero(free)


def _range(settings, numax_start, lowest, highest):
    """Limits of all parameters, except the smallest width of the envelope."""
    low, high = np.full(len(NAMES), -np.inf), np.full(len(NAMES), np.inf)
    if around := settings.numax_range:
        lowest, highest = max(lowest, numax_start * (1 - around)), min(highest, numax_start * (1 + around))
    limits = settings.limits
    low[NUMAX], high[NUMAX], high[SIG] = np.log(lowest), np.log(highest), np.log(limits.fwhm_max) - FWHM
    low[C], high[C] = limits.c_lo, limits.c_hi
    return low, high


def rebin(nu, power, frac):
    """Average neighbouring bins in groups no wider than frac × ν. Returns ν, the power and the number of bins of each group."""
    edges = np.geomspace(nu[0], nu[-1] * (1 + 1e-12), int(np.ceil(np.log(nu[-1] / nu[0]) / np.log1p(frac))) + 1)
    _, start, n = np.unique(np.searchsorted(edges, nu, side="right"), return_index=True, return_counts=True)
    return np.add.reduceat(nu, start) / n, np.add.reduceat(power, start) / n, n.astype(float)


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
