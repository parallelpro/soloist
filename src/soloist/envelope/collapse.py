"""Measure Δν, ε, δν02 and δν01 from the collapsed echelle: the spectrum folded by Δν, where every degree is one ridge.

Workflow: the stage collapse, after background. It takes S/B and νmax. Its Δν goes to the stage evolution and to
summary.csv. The mode fit does not use it, so the two are independent and check each other.

Method. S/B within νmax ± 4 Δν is folded by a trial Δν, and three ridges (l = 0, 1, 2) are fitted to the mean over the
orders by maximum likelihood (folded.py, likelihood.py). All trials use the same data, so the likelihood is highest where
the ridges are tallest and narrowest. The first scan of Δν has at most 100 bins of phase. It starts from three values of ε
and from the ridges found at the neighbouring Δν. The second scan has finer steps around the best Δν, and bins of two
frequency points, narrower than a radial mode.

Range of Δν: ± 4% around the value that locate found with νmax, else around that of the target table, else ± 15% around
0.263 νmax^0.772.

Priors. ε is normal around 0.610 + 0.625 log10 Δν with σ = 0.1, which also fixes its integer part. δν02 is flat in 0.07-0.22
Δν, δν01 within 0.25 Δν of zero, and Δν in the scanned range.

Main-sequence stars and subgiants (preset auto: Δν > 25 μHz) do not follow this ε. Theirs depends on the effective
temperature (White et al. 2012): 1.280 - 0.407 (Teff - 6000 K) / 1000 K in 102 stars, with a scatter of 0.095. With a Teff in
the target table this is the prior, with σ = 0.15, and ε stays within 0.3 of it. This excludes the ridge of l = 1, half an
order away. Without a Teff the prior is 1.28 ± 0.30, and the shapes of the ridges decide. δν02 may go down to 0.03 Δν.

Columns of collapse_fits.csv, besides the starting values:

    eps_prior           centre of the prior of ε
    dnu, eps, d02, d01  with errors e_*; frequencies in μHz. e_dnu is half the width of the peak in the scan, at least one
                        step. The other errors come from the curvature at this Δν, and are NaN at a limit
    h0, h1, h2          heights of the ridges above the background, relative to it
    w0, w1, w2          their full widths in μHz
    V1, V2, V3          visibilities, and A_max: amplitude of the radial modes at νmax in ppm (amplitudes.py)
    logpost             log posterior; dlogL_flat: gain in ln L over a flat spectrum
    n_comb              lines of an instrumental comb that were removed before the fit
    flag, quality       what is suspicious, and how far to trust Δν (dnu_quality)

Flags:

    dnu_edge      Δν is at the end of the scan. The true one is probably outside, repeat with a wider dnu_range
    eps_bound, d02_bound, d01_bound   the parameter is at its limit. For ε the ridges are probably exchanged, or Δν is wrong
    h0_lt_h2      l = 0 is weaker than l = 2, so the identification is suspect
    w_floor       the ridge of l = 0 or 2 is narrower than 1.5 bins, more likely a single spike
    low_snr       dlogL_flat < 50
    l1_weak       l = 1 is below 0.3 of the stronger of the others. Information only: suppressed dipole modes, or mixed modes
                  spread over the order
    l2_broad      l = 2 is wider than 0.1 Δν. Information only: blended, so δν02 comes out too large. A quarter of the clump
                  stars or more
    comb_removed  see n_comb

Validation. 0.2 s per star for ± 5%, 0.4 s for ± 15%.

- 881 Kepler giants with νmax 3-283 μHz, fitted from νmax alone: the scatter of Δν against Yu et al. (2018) is 0.67%. See
  dnu_quality for the outliers.
- Kepler short cadence, scanned ± 4%: 64 main-sequence stars scatter by 0.15% against the literature, 1 is off by more than
  1%. 36 subgiants scatter by 0.6%, 10 are off by more than 1%, because one ridge cannot describe avoided crossings. The
  relation of ε and Teff was fitted to these stars.
"""

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .. import batch
from ..data.spikes import clean_spikes
from ..folder import observed_level
from . import figures, folded
from .amplitudes import radial_amplitude, visibilities
from .likelihood import curvature, loss, maximize
from .locate import dnu_scaling

SCAN_BINS, FINE_BINS = (20, 100), (20, 1024)  # fewest and most bins of phase in the scan and in the final fit
HEIGHTS = np.log([1e-2, 1e4])  # range of ln h
WIDEST = np.log([0.15, 0.40, 0.15])  # largest ln w of l = 0, 1, 2
D02_MAX, D01_MAX = 0.22, 0.25
STEPS = 60  # of a fit
RANGE_LOCATED, RANGE_SCALING = 0.04, 0.15  # scanned fraction around a Δν from locate and from νmax
SUSPECT = {"w_floor", "h0_lt_h2", "eps_bound", "d02_bound", "d01_bound"}  # flags of a ridge that may be another one, or a spike
CLEAR = 100.0, 300.0  # dlogL_flat below which Δν is bad, and doubtful
BROAD = 0.1  # width of l = 2 for the flag l2_broad
DWARF_DNU = 25.0  # μHz, from which preset auto takes the settings of dwarfs


@dataclass(frozen=True)
class Settings:
    """Where to look for the ridges. Distances are in units of Δν."""

    n_dnu: float = 4.0  # half width of the fitted range
    dnu_range: float = 0.05  # scanned fraction around the starting Δν
    eps: float | None = None  # centre of the prior, None for that of giants
    eps_sigma: float = 0.1  # its width
    eps_half: float = 0.5  # and the largest distance from it
    eps_starts: tuple = (-0.25, 0.0, 0.25)
    d02_min: float = 0.07
    d02_start: float = 0.12
    use_l1: bool = True


@dataclass(frozen=True)
class Ridges:
    """The best fit: the row for the table, theta (see folded.py), and all trials (Δν, ln posterior, smoothed ln posterior)."""

    row: dict
    theta: np.ndarray
    trials: tuple
    nu: np.ndarray
    snr: np.ndarray


def eps_giant(dnu):
    """The usual ε of a red giant with this Δν (μHz)."""
    return 0.610 + 0.625 * np.log10(dnu)


def eps_dwarf(teff):
    """The usual ε of a main-sequence star or subgiant with this effective temperature (K)."""
    return 1.280 - 0.407e-3 * (teff - 6000.0)


def fit_ridges(nu, snr, numax, dnu_start, settings=Settings(), background=None, sig_env=np.nan, nyquist=np.nan):
    """Fit Δν and the ridges to S/B.

    The amplitude of the radial modes needs three more inputs: background (ppm²/μHz, on the grid nu), sig_env (width of the
    envelope, μHz) and nyquist (μHz).
    """
    use = (abs(nu - numax) < settings.n_dnu * dnu_start) & np.isfinite(snr) & (snr > 0)
    nu, snr = nu[use], snr[use]
    points = dnu_start / np.median(np.diff(nu)) if len(nu) > 1 else 0
    n_scan, n_fine = (int(np.clip(points / 2, *bins)) for bins in (SCAN_BINS, FINE_BINS))
    if len(nu) < 10 * n_scan:
        raise ValueError(f"too few points around numax ({len(nu)})")
    step = dnu_start / (2 * settings.n_dnu * n_scan)
    grid = np.arange(dnu_start * (1 - settings.dnu_range), dnu_start * (1 + settings.dnu_range) + step / 2, step)
    trials = _Trials(nu, snr, grid, n_scan, settings)
    theta, value = trials.fit(trials.starts())
    again, better = trials.fit(trials.neighbours(theta, numax))
    theta, value = np.where((better > value)[:, None], again, theta), np.maximum(better, value)
    peak, half, smooth = _peak(grid, value)

    around = grid[peak] + step * np.arange(-1, 1.1, 0.2)
    fine = _Trials(nu, snr, around, n_fine, settings)
    thetas, values = fine.fit(np.concatenate([fine.starts((0.0,)), np.tile(theta[peak], (len(around), 1, 1))], axis=1))
    best = int(np.argmax(values))
    dnu, theta, error = float(around[best]), thetas[best], fine.errors(best, thetas[best])

    (eps, d02, d01), h, w = theta[:3], np.exp(theta[3:6]), np.exp(theta[6:])
    gain = fine.gain(best, theta)
    flag = _flags(theta, fine.bounds(best), n_fine, gain, settings.use_l1, peak in (0, len(grid) - 1))
    row = dict(numax=numax, dnu_start=dnu_start, eps_prior=fine.eps[best], dnu=dnu, e_dnu=max(half, step), eps=eps, e_eps=error[0], d02=d02 * dnu, e_d02=error[1] * dnu,
               d01=d01 * dnu, e_d01=error[2] * dnu, **{f"h{i}": x for i, x in enumerate(h)}, **{f"w{i}": x * dnu for i, x in enumerate(w)},
               **visibilities(nu, snr, numax, dnu, eps))
    if not settings.use_l1:
        row.update(dict.fromkeys(("d01", "e_d01", "h1", "w1"), np.nan))
    amplitude = (np.nan, np.nan) if background is None else radial_amplitude(nu, snr, background[use], numax, sig_env, dnu, eps, nyquist)
    row.update(zip(("A_max", "e_A_max"), amplitude, strict=True))
    row.update(logpost=values[best], dlogL_flat=gain, flag=flag, quality=dnu_quality(flag, gain))
    return Ridges(row, theta, (grid, value, smooth), nu, snr)


class _Trials:
    """The spectrum folded by every trial Δν, and the ridges fitted to each.

    theta has all nine parameters of folded.py. Inside a fit, x has only the free ones, with ε measured from its prior.
    """

    def __init__(self, nu, snr, dnu, n_bins, settings):
        self.dnu, (self.mean, self.count) = dnu, folded.fold(nu, snr, dnu, n_bins)
        self.phase, self.settings, self.n_bins = folded.phases(n_bins), settings, n_bins
        self.eps = eps_giant(dnu) if settings.eps is None else np.full(len(dnu), settings.eps)
        self.free = np.arange(9) if settings.use_l1 else np.delete(np.arange(9), folded.DIPOLES)
        low = [-settings.eps_half, settings.d02_min, -D01_MAX, *[HEIGHTS[0]] * 3, *[-np.log(n_bins)] * 3]
        high = [settings.eps_half, D02_MAX, D01_MAX, *[HEIGHTS[1]] * 3, *WIDEST]
        self.low, self.high = np.array(low)[self.free], np.array(high)[self.free]
        self.width = np.where(self.free == 0, settings.eps_sigma, np.inf)

    def starts(self, eps=None):
        """Starting parameters, shape (trials, starts, 9). `eps` lists distances from the prior of ε. The ridges start as high as the
        spectrum is there.
        """
        eps = np.array(self.settings.eps_starts if eps is None else eps)
        theta = np.zeros((len(self.eps), len(eps), 9))
        theta[..., 0], theta[..., 1] = self.eps[:, None] + eps, self.settings.d02_start
        theta[..., 6:] = np.log(np.array([3.0, 6.0, 3.0]) / self.n_bins)
        away = abs((self.phase - folded.centres(theta)[..., None] + 0.5) % 1 - 0.5)
        there = np.where(away < 1.5 / self.n_bins, self.mean[:, None, None], 0).max(axis=-1)
        theta[..., 3:6] = np.log(np.maximum(there - 1, 0.2))
        return theta

    def neighbours(self, theta, numax):
        """The ridges found at the next smaller and next larger Δν, kept in place at νmax. Shape (trials, 2, 9)."""
        at = np.clip(np.arange(len(self.dnu))[:, None] + (-1, 1), 0, len(self.dnu) - 1)
        start, there = theta[at], self.dnu[at]
        order = np.round(numax / there - start[..., 0])
        start[..., 0] = (order + start[..., 0]) * there / self.dnu[:, None] - order
        return start

    def fit(self, theta):
        """Fit every trial from all its starts, and return the best parameters and their ln posterior."""
        trials, starts, _ = theta.shape
        at = np.repeat(np.arange(trials), starts)
        x, value = maximize(lambda x, rows: self.model(x, at[rows]), self.inside(theta.reshape(-1, 9), at), self.mean[at], self.count[at],
                            lambda x: (self.low, self.high), 0.0, self.width, STEPS)
        best = value.reshape(trials, starts).argmin(axis=1) + starts * np.arange(trials)
        return self.outside(x[best], np.arange(trials)), -value[best]

    def model(self, x, at):
        """The folded spectrum and its derivatives by x."""
        mean, slopes = folded.ridges(self.outside(x, at), self.phase, slopes=True)
        return mean, slopes[..., self.free]

    def inside(self, theta, at):
        """From theta to x."""
        x = theta.copy()
        x[..., 0] -= self.eps[at]
        return x[..., self.free]

    def outside(self, x, at):
        """From x to theta."""
        theta = np.tile([0.0, 0.0, 0.0, 0.0, -np.inf, 0.0, 0.0, 0.0, 0.0], (len(x), 1))
        theta[:, self.free] = x
        theta[:, 0] += self.eps[at]
        return theta

    def bounds(self, trial):
        """Limits of theta. The parameters of a ridge that is not fitted have none."""
        low, high = np.full(9, -np.inf), np.full(9, np.inf)
        low[self.free], high[self.free] = self.low, self.high
        low[0], high[0] = low[0] + self.eps[trial], high[0] + self.eps[trial]
        return low, high

    def errors(self, trial, theta):
        """Errors of theta from the curvature. NaN for a parameter at its limit."""
        x, error = self.inside(theta, trial), np.full(9, np.nan)
        H = curvature(lambda x, rows: self.model(x, np.full(len(rows), trial)), x, self.mean[trial], self.count[trial], 0.0, self.width)
        near = np.minimum(x - self.low, self.high - x) < 1e-3 * (self.high - self.low)
        error[self.free] = np.where(near, np.nan, np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None)))
        return error

    def gain(self, trial, theta):
        """Gain in ln L over a flat spectrum."""
        y, k = self.mean[trial], self.count[trial]
        return float(loss(np.ones_like(y), y, k) - loss(folded.ridges(theta, self.phase), y, k))


def _peak(grid, value):
    """The best trial, half the width of the peak around it, and the smoothed ln posterior.

    A ridge is only a few bins wide, so the values jitter from one Δν to the next. They are smoothed with a mean of three. The
    peak reaches as far as this mean stays within twice the jitter (at least 0.5) of its maximum.
    """
    smooth = np.convolve(value, np.ones(3) / 3, mode="same")
    smooth[[0, -1]] = value[[0, -1]]
    best = int(np.argmax(smooth))
    below = np.flatnonzero(smooth < smooth[best] - max(0.5, 2 * np.std(value - smooth)))
    low, high = max(below[below < best], default=-1) + 1, min(below[below > best], default=len(grid)) - 1
    return best, (grid[high] - grid[low]) / 2, smooth


def _flags(theta, bounds, n_bins, gain, use_l1, at_edge):
    """The flags of a fit, see the top of this file."""
    h, w = np.exp(theta[3:6]), np.exp(theta[6:])
    eps, d02, d01 = np.minimum(theta - bounds[0], bounds[1] - theta)[:3] < 0.01
    found = dict(dnu_edge=at_edge, d02_bound=d02, eps_bound=eps, d01_bound=d01, l1_weak=use_l1 and h[1] < 0.3 * max(h[0], h[2]),
                 w_floor=min(w[0], w[2]) < 1.5 / n_bins, h0_lt_h2=h[0] < h[2], low_snr=gain < 50, l2_broad=w[2] > BROAD)
    return ";".join(name for name, yes in found.items() if yes)


def dnu_quality(flag, dlogL_flat):
    """How far to trust Δν: good, doubtful or bad, from the flags and the gain over a flat spectrum.

    In 881 Kepler giants fitted from νmax alone, Δν is more than 3% from Yu et al. (2018) in 2% of the good, 15% of the doubtful
    and 34% of the bad ones (75, 20 and 5% of the stars, weighted to the νmax of their sample). In 38 difficult giants an expert
    marked the l = 0 ridge without seeing the fit. The ridge is the same in 12 of 12 good ones, 10 of 19 doubtful and 4 of 7 bad.
    """
    flags = set(flag.split(";"))
    if "dnu_edge" in flags or not dlogL_flat >= CLEAR[0]:
        return "bad"
    return "doubtful" if flags & SUSPECT or dlogL_flat < CLEAR[1] else "good"


def run(cfg, folder, targets):
    """Stage collapse: Δν, ε and the ridges for every star."""
    opt, background, jobs = cfg.collapse, folder.table("background"), []
    for star, t in targets.items():
        b = background.loc[star]
        if np.isfinite(b.dnu_start):
            dnu, source, around = b.dnu_start, "locate", RANGE_LOCATED
        elif np.isfinite(t.dnu_start):
            dnu, source, around = t.dnu_start, "targets", t.dnu_range
        else:
            dnu, source, around = dnu_scaling(b.numax), "scaling", RANGE_SCALING
        settings = Settings(n_dnu=opt.n_dnu, dnu_range=around, eps_sigma=opt.eps_sigma, use_l1=opt.use_l1)
        if opt.preset == "dwarf" or opt.preset == "auto" and dnu > DWARF_DNU:
            settings = dwarf(settings, t.teff)
        jobs.append(dict(star=star, folder=folder, numax=float(b.numax), dnu_start=float(dnu), start_from=source, settings=settings,
                         sig_env=float(b.sig_env), nyquist=float(b.nyquist)))
    folder.write("collapse", batch.run(_fit, jobs, cfg.project.workers), digits=6)


def dwarf(settings, teff):
    """The settings changed for a main-sequence star or subgiant."""
    known = np.isfinite(teff)
    return replace(settings, eps=float(eps_dwarf(teff if known else 6000.0)), eps_sigma=0.15 if known else 0.30, eps_half=0.30 if known else 0.5,
                   eps_starts=(-0.2, -0.1, 0.0, 0.1, 0.2), d02_min=0.03, d02_start=0.075)


def _fit(job):
    """Fit one star from its S/B spectrum, and draw the figure."""
    clock, star, folder = time.perf_counter(), job["star"], job["folder"]
    d = pd.read_parquet(folder.ratio(star))
    nu = d["freq_uHz"].to_numpy()
    snr, combs = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu_start"])
    start = dict(star=star, start_from=job["start_from"], dnu_range=job["settings"].dnu_range)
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
