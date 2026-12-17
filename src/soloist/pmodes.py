"""Fit the p-mode asymptotic parameters (Δν, ε, δν02, δν01) from the collapsed echelle.

Input
-----
The background-normalised spectrum (S/B): psd_bg/<star>_snr.parquet from soloist.background
(project mode, bkg='psd_bg') or bg/<star>.bg.parquet (folder mode, bkg='bg'), with coherent
harmonic combs removed (soloist.spikes). Without an S/B file the raw PDS is divided by a
running median of 3 Δν instead (bkg='raw').

Model
-----
Each S/B bin is ~ exponential with mean m(ν). For a trial Δν, the window
νmax ± n_dnu·Δν_cat is folded by binning ν mod Δν into n_bins bins; the summed S/B
in a bin built from n points is Gamma(n, m(x)), giving the log-likelihood

    ln L = -Σ_x [ n(x) ln m(x) + Y(x) / m(x) ]

with m(x) = 1 + Σ_l h_l · Lorentzian(x - x_l; w_l), l = 0, 1, 2, where
    x0 = (ε Δν) mod Δν,   x2 = (ε Δν - δν02) mod Δν,   x1 = ((ε+0.5) Δν - δν01) mod Δν.

Because the window and the total power are the same for every trial Δν, the
likelihood gain over a flat model is largest when the ridges are tallest and
narrowest, i.e. this generalises the "maximise ridge height / contrast" criterion.

Optimisation (jax)
------------------
Δν is scanned on a grid (the likelihood is multimodal in Δν). All grid points and
all ε starts are fitted simultaneously: the ridge parameters of every (Δν, start)
pair form one row of a parameter matrix, mapped to their bounds through a sigmoid,
and optax.adam runs on the batched negative log posterior (rows are independent,
so this equals fitting each separately). The best Δν is picked from a smoothed
scan profile and refined on a finer local grid. Fold bins: the scan uses
n_bins = clip(Δν/(2 df), 20, 100) (cost); the refinement, errors and flags use the
resolution-tied fold fit_bins(Δν, df) ~ Δν/(2 df), up to 1024 bins (about two frequency
bins each, so a bin stays narrower than the radial-mode linewidth at high νmax).
Check, 180 Yu et al. (2018) .seis stars, 100 fold bins -> fit_bins: Δν moves by a median
0.001-0.012 μHz (< 0.5% for all), ε / δν02 / δν01 by < 0.01, errors unchanged, same speed.
Errors on the ridge parameters come from the jax Hessian at the optimum; the Δν error from the profile width.
Speed: one compiled adam loop with the data as arguments, rows padded to ROW_BUCKET and fold bins to the FIT_BINS
ladder (otherwise every call compiles again, ~2 s per star); ADAM_SCHEDULE of (750, 250) steps (a shorter one,
(400, 150), moves Δν by > 1% for 3 of 150 stars); adam in float32 with the best points re-evaluated in float64
(ADAM_FLOAT32). About 0.4 s per star (fit only, one process). The result is sensitive to its inputs beyond their
rounding: rounding νmax in background_fits.csv moves Δν by > 1e-6 (relative) for 75 of 150 test giants, up to 5e-4.
Pruning (PRUNE_STEPS / PRUNE_KEEP): in the fine scan (cold + warm start per Δν) only the leading start continues
after 250 steps; on 150 giants Δν, e_dnu and the flags are the same as without it, for 13% less time. The coarse
scan (3 ε starts per Δν) is not pruned: the ranking of its starts is not settled by then (120 stars: the leader
after 250 steps is not the final best for 6% of the trial Δν, 1.7% even after 750 steps), and pruning it changed
e_dnu for 17 of 150 stars, ε for 2, a flag for 1 and Δν for 1 (by 4%).
Figures: a batch worker keeps one figure and redraws it for each star (FitFigure, _batch_figure).

Priors
------
    ε     ~ N(0.610 + 0.625 log10 Δν, eps_sigma)       (ε integer part fixed by the prior)
    δν02  ~ U(0.07 Δν, 0.22 Δν)
    δν01  ~ U(-0.25 Δν, 0.25 Δν)
    Δν    ~ U(Δν_cat (1 - dnu_range), Δν_cat (1 + dnu_range))

Dwarfs (--preset, folder mode; fit_star(eps_mean=, d02_lo=))
------
The priors above are for red giants. For main-sequence stars and subgiants ε does not follow Δν: at Δν = 60-120
μHz the giant relation gives 1.7-1.9 where the stars have 0.8-1.56, a median 0.47 lower, i.e. half an order: the
l=1 ridge then sits where the prior expects l=0 (3 of 8 test stars took it). ε follows Teff instead (White et al.
2012): ε = 1.280 - 0.407 (Teff - 6000 K) / 1000 for the 66 LEGACY stars and the 36 subgiants of Li et al. (2020)
together (scatter 0.095, largest residual 0.28; eps_dwarf). With a `teff` column in --dnu-csv the prior is
N(eps_dwarf(Teff), 0.15) and ε is kept within 0.30 of its centre, which excludes the other ridge: in F stars the
broad l=0 + l=2 ridge and the l=1 ridge look alike, and KIC 2837475 (6614 K) took the wrong one against a prior
penalty of 2.8 in ln P when both were allowed. Without a Teff the prior is N(1.28, 0.30) over the whole order,
which leaves the choice of ridge to their shapes (flag h0_lt_h2 when l=2 comes out stronger than l=0). δν02 may go down to 0.03 Δν (main-sequence stars: 0.044-0.099 Δν). The preset is chosen per star: `auto`
uses it where the Δν guess is above 25 μHz. The prior is applied by fitting the spectrum shifted by s Δν with
s = prior centre - giant relation, which is the same code and, for s = 0, the same numbers. Not adapted: the fixed
regions of V_l² and A_max (l=2 between -0.22 and -0.06 Δν from l=0), which cut through the l=2 ridge when δν02
is below ~0.08 Δν, and the single l=1 ridge, which does not describe a subgiant's avoided crossings.
    Kepler short cadence (Δν guess from soloist.locate ± 4%, Teff from the literature): 64 LEGACY stars:
    Δν / literature scatter 0.23% (3 beyond 1%); ε at the literature Δν -0.002, scatter 0.004 (ε and Δν trade
    off: over ~20 orders 0.2% in Δν is 0.04 in ε); the other ridge taken for 3 (one with a wrong νmax, two F / G
    stars that ran towards the bound); δν02 scatter 0.006 Δν, 15 beyond 0.02 Δν (broad or blended l=2: flag
    l2_broad for 15). 36 subgiants: Δν scatter 0.8% (9 beyond 1%), ε at the literature Δν +0.002, scatter 0.009,
    the other ridge for 6 (3 with a wrong νmax). 0.3 s per star. Note that the ε-Teff line was fitted to these
    same 102 stars, so this is not an independent test of the prior.

Output columns (p_asymp/p_asymp_fits.csv, or pmodes_fits.csv in folder mode)
-------------
    numax, dnu_cat     νmax and the starting Δν: the window is νmax ± n_dnu·dnu_cat and Δν is
                       scanned over dnu_cat (1 ± dnu_range)
    bkg                where the S/B came from (psd_bg / bg / raw, see Input)
    n_comb             number of comb harmonics removed from the S/B spectrum
    dnu, e_dnu         Δν; e_dnu = half-width of the region where the smoothed scan profile is
                       within max(0.5, 2 × its jitter) of the peak, at least one scan step
    eps, d02, d01      ε (integer part fixed by the prior), δν02 and δν01 [μHz], with 1σ Hessian
                       errors (nan for a parameter on its bound); d01 is nan with --no-l1
    h0, h1, h2         ridge peak heights in the collapsed S/B profile (mean S/B above 1)
    w0, w1, w2         ridge widths (FWHM, μHz) in the collapsed profile
    V1, V2, V3         mode visibilities V_l² as in Stello et al. (2016, PASA 33, e011): the
                       background-corrected power (S/B - 1) summed over fixed regions of
                       x = (ν/Δν - ε) mod 1 -- l=0: -0.06..0.10, l=3: 0.10..0.25, l=1: 0.25..0.78,
                       l=2: 0.78..0.94 -- over the 4 radial orders closest to νmax, relative to the
                       summed l=0 power, with the fitted Δν and ε (see visibilities()). Suppressed
                       dipole modes: V1 well below the ~1.3-1.5 of normal red giants. Negative
                       values are kept. e_V*: noise only (an S/B bin scatters by its mean).
                       Check against Stello et al. (APOKASC L1_VIS_SQUARED), 70 stars (40 normal,
                       30 suppressed) on the Yu et al. (2018) .seis S/B: r = 0.96, scatter 0.13,
                       but V1 higher by +0.19 (normal) / +0.24 (suppressed) in the median; a cut
                       at V1 < 0.8 recovers 83% of the suppressed stars with 2% false positives.
                       For 12 of them with our own spectra (soloist.lightcurves) and backgrounds
                       the offset drops to +0.10 (normal) / +0.20 (suppressed): it comes mostly
                       from the input S/B (background level near νmax), not the integration.
    A_max, e_A_max     radial-mode amplitude at νmax [ppm] from the l=0 regions alone (radial_amplitude()): the
                       excess power (S/B - 1) × background, corrected for the sinc² apodisation, summed over the
                       l=0 region (-0.06..0.10 in x, as for V_l²: the l=1, 2, 3 regions are left out) of the 4
                       radial orders closest to νmax, divided by the sum of the background fit's Gaussian envelope
                       exp(-(ν_n - νmax)² / 2σ_env²) at those 4 modes, and the square root taken. It is the same
                       quantity as the background fit's A_max = sqrt(P_g Δν / 3.04), without the assumed total
                       visibility 3.04. Needs the power spectrum (folder mode: --ps-dir, by default the folder ps/
                       next to --bg-dir) and σ_env from background_fits.csv; nan otherwise or if the excess is
                       not positive. e_A_max: noise only, as e_V*. Check on 300 Kepler red giants with
                       flag-free background and p-mode fits: A_max / sqrt(P_g Δν / 3.04) has a median of 1.02,
                       1.01, 0.99, 0.99, 0.95 at νmax < 10, 10-30, 30-60, 60-120, > 120 μHz (scatter 4-9%), where
                       sqrt(3.04 / (1 + V1 + V2 + V3)) from our own visibilities gives 1.02, 1.01, 0.98, 0.98, 0.96;
                       median e_A_max / A_max 6%. Without the envelope weights (plain mean of the 4 orders) the
                       ratio would be 0.75-0.84.
    logpost            log posterior of the best fit
    dlogL_flat         log-likelihood gain over a flat collapsed profile (no ridges)
    flag               ';'-separated flags, below
    dnu_source, dnu_range   (folder mode) origin of dnu_cat and the scanned fraction

Flags
-----
    dnu_edge       the best Δν is at an end of the scan grid: the true Δν is probably outside
                   dnu_cat (1 ± dnu_range) (e.g. a wrong catalogue Δν); rerun with a wider
                   --dnu-range or a better starting Δν
    eps_bound      ε within 0.01 of its bounds (prior mean ± 0.5): ridges probably misidentified
                   (l=0 and l=2 / l=1 swapped) or Δν off
    d02_bound      δν02 within 0.01 Δν of its bounds (0.07 Δν, 0.22 Δν)
    d01_bound      δν01 within 0.01 Δν of its bounds (± 0.25 Δν)
    l1_weak        l=1 ridge lower than 0.3 × the stronger of l=0 / l=2: dipole modes weak or
                   spread out (suppressed dipole modes, or mixed modes smeared in the collapse).
                   Mostly informational: at νmax ≳ 100 μHz most stars have it (strongly coupled
                   mixed modes spread over the order) while V1 stays normal (~1.3)
    w_floor        an l=0 or l=2 ridge narrower than 1.5 fold bins (~3 frequency bins, see
                   fit_bins): probably a single spike rather than a ridge built from several
                   orders. (With at most 100 fold bins per Δν a bin is wider than the radial-mode
                   linewidth at νmax ≳ 100 μHz and most stars get this flag: 83% at νmax 200-280 μHz,
                   against none of 180 Yu et al. 2018 stars with fit_bins.)
    h0_lt_h2       l=0 ridge weaker than l=2: the identification is suspect
    l2_broad       (informational; only δν02 affected) l=2 ridge wider than L2_BROAD = 0.1 Δν: the l=2 power is
                   smeared and blends with l=3 / dipole power, and δν02 is pulled to large values. Among Kepler
                   red giants the clean clump stars at Δν ≈ 4 μHz with δν02/Δν > 0.17 (14%, piled against the
                   prior bound) have no distinct l=2 peak in their stacked collapsed échelle and weaker radial
                   ridges; 55% of them carry this flag vs 23% of the other clump stars and ~1% of RGB stars.
    low_snr        dlogL_flat < 50: the ridges barely beat a flat profile; treat the fit as weak
    comb_removed   a coherent harmonic comb (contaminant, not a solar-like mode) was removed from
                   the S/B spectrum before the fit

Folder mode (see soloist.batch)
-----------
    python -m soloist.pmodes --bg-dir bg --dnu-csv dnu_guess.csv --out pmodes \
        --plot-dir pmodes_plot --all -j 8 [--skip-done]
reads bg/<star>.bg.parquet (freq_uHz, snr; harmonic combs removed as for psd_bg/), the fitted νmax (and σ_env,
ν_Nyq for A_max) from bg/background_fits.csv and, for A_max, the power spectra ps/<star>.psd.parquet (--ps-dir); the Δν guess comes from --dnu-csv, or for stars not in
it from Δν = 0.263 νmax^0.772 scanned over ±15%. Writes pmodes/pmodes_fits.csv (the columns
below + dnu_source, dnu_range) and pmodes_plot/<star>.png.

Project mode (see soloist.project)
----------------------------------
    python -m soloist.pmodes KIC2017541               # print + show figure
    python -m soloist.pmodes KIC2017541 -o fig.png    # save figure
    python -m soloist.pmodes --all                    # all stars -> p_asymp/
    python -m soloist.pmodes --all --batch 2        # only batch-2 stars (others kept)
"""

import argparse
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

from .project import ROOT, load_overview, load_star
from .stretching import frequency_echelle
from .spikes import clean_spikes

OUT_DIR = ROOT / "p_asymp"
SNR_DIR = ROOT / "psd_bg"
PARAM_NAMES = ["eps", "d02", "d01", "lnh0", "lnh1", "lnh2", "lnw0", "lnw1", "lnw2"]
LNH_LO, LNH_HI = np.log(1e-2), np.log(1e4)
ADAM_SCHEDULE = ((0.05, 750), (0.01, 250))    # (learning rate, steps) phases


# ----------------------------------------------------------------------------- data

L2_BROAD = 0.1   # Δν: flag l2_broad above this l=2 ridge width (FWHM)

def eps_prior_mean(dnu):
    return 0.610 + 0.625 * np.log10(dnu)


# Main-sequence stars and subgiants ("Dwarfs" in the module docstring). ε from Teff: straight line through
# the 66 LEGACY stars (Lund et al. 2017) and the 36 subgiants of Li et al. (2020), scatter 0.095, largest residual 0.28.
DWARF = dict(dnu_min=25.0, eps0=1.280, eps_teff=-0.407e-3, teff0=6000.0, eps_sigma=0.15, eps_sigma_no_teff=0.30,
             d02_lo=0.03, eps_half=0.30, d02_start=0.075, eps_starts=(-0.2, -0.1, 0.0, 0.1, 0.2))
_D02_LO = 0.07          # lower bound of δν02 / Δν (make_bounds); fit_star sets it for the fit it runs
_EPS_HALF = 0.5         # ε may be this far from the centre of its prior (make_bounds); likewise
_D02_START = 0.12       # start value of δν02 / Δν (_initial_thetas); likewise


def eps_dwarf(teff):
    """ε expected for a main-sequence star or subgiant of effective temperature teff [K] (DWARF)."""
    return DWARF["eps0"] + DWARF["eps_teff"] * (np.asarray(teff, float) - DWARF["teff0"])


def load_snr(star, overview=None):
    """(nu, snr, numax, dnu0, source, combs): S/B from psd_bg/ if available, else raw PDS.

    Coherent harmonic combs (see spikes.py) are removed from the S/B spectrum.
    """
    nu, ps, numax, dnu0 = load_star(star, overview)
    f = SNR_DIR / f"{star}_snr.parquet"
    if f.exists():
        df = pd.read_parquet(f)
        snr, combs = clean_spikes(df["freq_uHz"].to_numpy(), df["snr"].to_numpy(), numax, dnu0)
        return df["freq_uHz"].to_numpy(), snr, numax, dnu0, "psd_bg", combs
    warnings.warn(f"{star}: no {f.name}; using running-median background")
    return nu, ps, numax, dnu0, "raw", []


def prepare(nu, y, numax, dnu0, n_dnu=4, is_snr=True, bkg_window=3):
    """Trim to the fitting window (and background-normalise if `y` is raw power).

    Returns nu, snr (restricted to numax ± n_dnu·dnu0) and n_bins.
    """
    # empty bins carry no data (e.g. the high-pass-filtered low end of a .seis spectrum,
    # zero below ~2 μHz): drop them, or the running median below is 0 and every fit NaN
    m = (nu > numax - (n_dnu + 1.5) * dnu0) & (nu < numax + (n_dnu + 1.5) * dnu0) & np.isfinite(y) & (y > 0)
    nu, y = nu[m], y[m]
    df = np.median(np.diff(nu))
    if not is_snr:
        win = max(int(bkg_window * dnu0 / df) | 1, 3)
        bkg = pd.Series(y).rolling(win, center=True, min_periods=1).median().to_numpy() / np.log(2)
        y = y / bkg
    m = (nu >= numax - n_dnu * dnu0) & (nu < numax + n_dnu * dnu0)
    n_bins = int(np.clip(dnu0 / df / 2, 20, 100))
    return nu[m], y[m], n_bins


# bins per Δν of the final fit (fine Δν refinement, errors, flags): about two frequency bins
# each, rounded down to this ladder so jax compiles only a few shapes. The coarse Δν scan keeps
# n_bins <= 100 (cost), which at Δν ≳ 1.6 μHz (4-yr Kepler) made a bin wider than the
# radial-mode linewidth at high νmax (Δν/100 = 0.17 μHz at νmax 200 μHz).
FIT_BINS = (20, 25, 32, 40, 50, 64, 80, 100, 128, 160, 200, 256, 320, 400, 512, 640, 800, 1024)


def fit_bins(dnu, df):
    """Bins per Δν for the final fit: the largest FIT_BINS value <= Δν / (2 df)."""
    n = dnu / df / 2
    return max([b for b in FIT_BINS if b <= n] or [FIT_BINS[0]])


def collapse(nu, snr, dnu, n_bins):
    """Fold by binning ν mod Δν. Returns bin centres x, summed S/B Y, counts n."""
    ib = np.floor((nu % dnu) / dnu * n_bins).astype(int)
    ib = np.clip(ib, 0, n_bins - 1)
    Y = np.bincount(ib, weights=snr, minlength=n_bins)
    n = np.bincount(ib, minlength=n_bins).astype(float)
    x = (np.arange(n_bins) + 0.5) / n_bins * dnu
    return x, Y, n


# ---------------------------------------------------------------------------- model

def ridge_positions(dnu, eps, d02, d01):
    x0 = (eps * dnu) % dnu
    x2 = (eps * dnu - d02) % dnu
    x1 = ((eps + 0.5) * dnu - d01) % dnu
    return x0, x1, x2


def _lorentz_periodic(x, x0, w, dnu, xp=np):
    out = 0.0
    for k in (-1, 0, 1):
        d = x - x0 - k * dnu
        out = out + 1.0 / (1.0 + (2.0 * d / w) ** 2)
    return out


def ridge_model(x, dnu, theta, use_l1=True, xp=np):
    eps, d02, d01, lh0, lh1, lh2, lw0, lw1, lw2 = theta
    x0, x1, x2 = ridge_positions(dnu, eps, d02, d01)
    m = 1.0 + xp.exp(lh0) * _lorentz_periodic(x, x0, xp.exp(lw0), dnu, xp) \
            + xp.exp(lh2) * _lorentz_periodic(x, x2, xp.exp(lw2), dnu, xp)
    if use_l1:
        m = m + xp.exp(lh1) * _lorentz_periodic(x, x1, xp.exp(lw1), dnu, xp)
    return m


VIS_REGIONS = {0: ((0.94, 1.00), (0.00, 0.10)), 3: ((0.10, 0.25),), 1: ((0.25, 0.78),), 2: ((0.78, 0.94),)}
VIS_ORDERS = 4   # radial orders closest to νmax over which the power is summed


def visibilities(nu, snr, numax, dnu, eps, n_orders=VIS_ORDERS):
    """Mode visibilities V_l^2 (l = 1, 2, 3) as in Stello et al. (2016, PASA 33, e011, Sect. 3.2):
    the background-corrected power summed over fixed regions of x = (ν/Δν - ε) mod 1,

        l=0: -0.06 < x < 0.10,  l=3: 0.10-0.25,  l=1: 0.25-0.78,  l=2: 0.78-0.94 (= -0.22 to -0.06)

    over the n_orders radial orders closest to νmax (4 Δν), divided by the summed l=0 power.
    The background-corrected power is S/B - 1 (the excess over the background in units of the
    local background; Stello et al. subtract the background in absolute units -- the regions of
    all degrees alternate within each order, so the ratios are nearly the same). Negative sums
    are kept, as in that paper. Errors: noise only, an S/B bin scattering by its mean
    (var ≈ (S/B)^2 / 2 per bin), propagated through the ratio."""
    nu, snr = np.asarray(nu), np.asarray(snr)
    ok = np.isfinite(snr) & (snr > 0)
    nu, snr = nu[ok], snr[ok]
    t = nu / dnu - eps                                   # radial modes at integer t
    n_rad = np.arange(np.floor(numax / dnu - eps) - n_orders, np.ceil(numax / dnu - eps) + n_orders + 1)
    n_rad = n_rad[np.argsort(np.abs((n_rad + eps) * dnu - numax))[:n_orders]]
    lo, hi = n_rad.min() - 0.06, n_rad.max() + 0.94          # n_orders full cycles, starting at an l=0 edge
    w = (t >= lo) & (t < hi)
    x, y = np.mod(t[w], 1.0), snr[w] - 1.0
    out, sums = {}, {}
    for l, regs in VIS_REGIONS.items():
        m = np.zeros(len(x), bool)
        for a, b in regs:
            m |= (x >= a) & (x < b)
        sums[l] = (y[m].sum(), 0.5 * np.sum(snr[w][m] ** 2))   # (sum, variance)
    p0, v0 = sums[0]
    for l in (1, 2, 3):
        pl, vl = sums[l]
        V = pl / p0 if p0 > 0 else np.nan
        e = abs(V) * np.sqrt(vl / pl ** 2 + v0 / p0 ** 2) if p0 > 0 and pl != 0 else np.nan
        out[f"V{l}"], out[f"e_V{l}"] = V, e
    return out


def radial_amplitude(nu, snr, bkg, numax, sig_env, dnu, eps, nyquist, n_orders=VIS_ORDERS):
    """Radial-mode amplitude at νmax [ppm] from the l=0 regions alone, and its noise error.

    nu, snr: the S/B spectrum; bkg: the background it was divided by [ppm²/μHz], on the same grid. The excess
    power density (snr - 1) bkg, divided by the apodisation sinc²(ν / 2 ν_Nyq) (the background fit's envelope
    height P_g is defined before apodisation), is integrated over the l=0 region of visibilities()
    (-0.06 < x < 0.10 with x = ν/Δν - ε - n) of the n_orders radial orders n closest to νmax. If a radial mode at
    ν_n = (n + ε) Δν has the power A_max² G(ν_n) with the background fit's envelope G(ν) = exp(-(ν - νmax)² / 2σ_env²),

        A_max = sqrt( Σ_n P_n / Σ_n G(ν_n) )

    which is what sqrt(P_g Δν / 3.04) measures from the power of all degrees. Error: an S/B bin scatters by its
    mean (var ≈ (S/B)² / 2 per bin, as in visibilities()). Returns (nan, nan) if the summed excess is not positive
    or σ_env is missing."""
    nu, snr, bkg = np.asarray(nu), np.asarray(snr), np.asarray(bkg)
    if not (np.isfinite(sig_env) and sig_env > 0):
        return np.nan, np.nan
    t = nu / dnu - eps                                   # radial modes at integer t
    n_rad = np.arange(np.floor(numax / dnu - eps) - n_orders, np.ceil(numax / dnu - eps) + n_orders + 1)
    n_rad = n_rad[np.argsort(np.abs((n_rad + eps) * dnu - numax))[:n_orders]]
    a, b = VIS_REGIONS[0][0][0] - 1.0, VIS_REGIONS[0][1][1]      # the l=0 region about x = 0: -0.06 .. 0.10
    n = np.round(t)
    m = (t - n >= a) & (t - n < b) & np.isin(n, n_rad) & np.isfinite(snr) & (snr > 0) & np.isfinite(bkg)
    if not m.any():
        return np.nan, np.nan
    scale = bkg[m] / np.sinc(nu[m] / (2 * nyquist)) ** 2 * np.median(np.diff(nu))     # ppm² per unit S/B and bin
    power = np.sum((snr[m] - 1.0) * scale)
    if not power > 0:
        return np.nan, np.nan
    env = np.sum(np.exp(-((n_rad + eps) * dnu - numax) ** 2 / (2 * sig_env ** 2)))
    amp = np.sqrt(power / env)
    return amp, np.sqrt(0.5 * np.sum((snr[m] * scale) ** 2)) / (2 * amp * env)


def log_like(theta, x, Y, n, dnu, use_l1=True):
    m = ridge_model(x, dnu, theta, use_l1)
    return -np.sum(n * np.log(m) + Y / m)


def log_like_flat(Y):
    """Likelihood of the flat model m = 1 (independent of Δν if the window is fixed)."""
    return -np.sum(Y)


def make_bounds(dnu, n_bins, use_l1=True):
    """Parameter bounds, shape dnu.shape + (9,). Order as PARAM_NAMES."""
    dnu = np.asarray(dnu, float)
    ep = eps_prior_mean(dnu)
    bw = dnu / n_bins
    z = np.zeros_like(dnu)
    lo = np.stack([ep - _EPS_HALF, _D02_LO * dnu, -0.25 * dnu, z + LNH_LO, z + LNH_LO, z + LNH_LO,
                   np.log(bw), np.log(bw), np.log(bw)], axis=-1)
    hi = np.stack([ep + _EPS_HALF, 0.22 * dnu, 0.25 * dnu, z + LNH_HI, z + LNH_HI, z + LNH_HI,
                   np.log(0.15 * dnu), np.log(0.40 * dnu), np.log(0.15 * dnu)], axis=-1)
    return lo, hi


# ------------------------------------------------------------------------- jax fit

def _nlp(theta, x, Y, n, dnu, eps_sigma, l1):
    """Negative log posterior of one (Δν, θ) problem; l1 = 1.0 or 0.0 switches the l=1 ridge."""
    eps, d02, d01, lh0, lh1, lh2, lw0, lw1, lw2 = theta
    x0 = (eps * dnu) % dnu
    x2 = (eps * dnu - d02) % dnu
    x1 = ((eps + 0.5) * dnu - d01) % dnu
    m = 1.0 + jnp.exp(lh0) * _lorentz_periodic(x, x0, jnp.exp(lw0), dnu, jnp) \
            + jnp.exp(lh2) * _lorentz_periodic(x, x2, jnp.exp(lw2), dnu, jnp) \
            + l1 * jnp.exp(lh1) * _lorentz_periodic(x, x1, jnp.exp(lw1), dnu, jnp)
    ep = 0.610 + 0.625 * jnp.log10(dnu)
    return jnp.sum(n * jnp.log(m) + Y / m) + 0.5 * ((eps - ep) / eps_sigma) ** 2


_nlp_rows = jax.vmap(_nlp, in_axes=(0, 0, 0, 0, 0, None, None))


def _to_u(theta, lo, hi):
    f = np.clip((theta - lo) / (hi - lo), 1e-3, 1 - 1e-3)
    return np.log(f / (1 - f))


ADAM_FLOAT32 = True    # batched adam in float32 (~1.45x faster), best points re-evaluated in float64; False: all float64
ROW_BUCKET = 32     # rows (Δν x start) and fold bins are padded to fixed sizes so that one worker compiles the
                    # adam loop once per shape instead of once per call (padded bins: n = Y = 0, adding exactly 0;
                    # padded rows: copies of row 0, dropped). Compiling is ~2 s per call otherwise.
PRUNE_STEPS = 250   # after this many adam steps only the leading starts of each Δν are continued (None: all rows
PRUNE_KEEP = {2: 1}  # run the whole schedule): {starts per Δν: starts kept}. The continued rows keep their adam
                    # state, so they end exactly where they would have without pruning; see _fit_rows. Only the
                    # fine scan (2 starts per Δν) is pruned: in the coarse scan (3 starts) the ranking is not
                    # settled even after 750 steps, and pruning it changes results (module docstring, Speed).


def _bins_bucket(n_bins):
    """Padded fold length: the smallest FIT_BINS value >= n_bins (n_bins itself above the ladder)."""
    return next((b for b in FIT_BINS if b >= n_bins), n_bins)


def _rows_bucket(n_rows):
    """Padded row count: multiples of 4 up to 32 rows (the fine scan has 22, 11 after pruning), of ROW_BUCKET above."""
    step = 4 if n_rows <= 32 else ROW_BUCKET
    return -(-n_rows // step) * step


@partial(jax.jit, static_argnames=("steps",))
def _adam_rows(u, st, best_u, best_v, lo, hi, X, Yb, Nb, dnus, eps_sigma, l1, lr, steps):
    """`steps` of batched adam on the sigmoid-bounded rows (each row an independent problem), keeping each row's
    best point. st: the adam state to continue from (_adam_init for a fresh start). Returns the current point and
    state as well, so a run can be split without changing it. Compiled once per (rows, bins, steps) shape; the
    data are arguments."""
    def to_theta(u):
        return lo + (hi - lo) * jax.nn.sigmoid(u)

    def f(u):
        v = _nlp_rows(to_theta(u), X, Yb, Nb, dnus, eps_sigma, l1)
        return v.sum(), v

    opt = optax.adam(lr)

    def body(carry, _):
        u, st, bu, bv = carry
        (_, v), g = jax.value_and_grad(f, has_aux=True)(u)
        better = v < bv                      # False for NaN: best never takes NaN
        bv = jnp.where(better, v, bv)
        bu = jnp.where(better[:, None], u, bu)
        upd, st = opt.update(g, st, u)
        return (optax.apply_updates(u, upd), st, bu, bv), None

    (u, st, bu, bv), _ = jax.lax.scan(body, (u, st, best_u, best_v), None, length=steps)
    return u, st, bu, bv


def _adam_init(u):
    return optax.adam(1.0).init(u)          # the state does not depend on the learning rate


def _fit_rows(theta0, lo, hi, X, Yb, Nb, dnus, eps_sigma, l1, schedule=ADAM_SCHEDULE, groups=None):
    """Batched adam on sigmoid-bounded parameters. Rows are independent problems.

    groups (one label per row, e.g. the Δν index): the rows of a group are alternative starts of the same problem
    and only its best one is used. With PRUNE_KEEP[rows per group] = k, after PRUNE_STEPS steps of the first phase
    only each group's k leading rows (lowest best value so far) are continued, with their adam state, so they end
    exactly where they would have without pruning; the dropped rows return nlp = inf.

    Returns (theta_best [R, 9], nlp_best [R])."""
    R, B = X.shape
    Bp = _bins_bucket(B)
    dt = jnp.float32 if ADAM_FLOAT32 else jnp.float64
    a = lambda v: jnp.asarray(v, dt)
    X = np.asarray(X, float); Yb = np.asarray(Yb, float); Nb = np.asarray(Nb, float)
    if Bp > B:
        X, Yb, Nb = (np.concatenate([v, np.zeros((R, Bp - B))], axis=1) for v in (X, Yb, Nb))
    lo, hi, dnus, theta0 = np.asarray(lo), np.asarray(hi), np.asarray(dnus, float), np.asarray(theta0)

    def padded(rows):
        """The data of these rows, padded with copies of the first to the row bucket."""
        idx = np.concatenate([rows, np.repeat(rows[:1], _rows_bucket(len(rows)) - len(rows))])
        return idx, (a(lo[idx]), a(hi[idx]), a(X[idx]), a(Yb[idx]), a(Nb[idx]), a(dnus[idx]),
                     a(float(eps_sigma)), a(float(l1)))

    rows = np.arange(R)
    idx, args = padded(rows)
    u = a(_to_u(theta0, lo, hi)[idx])
    best_u, best_v = u, jnp.full(len(idx), jnp.inf, dt)
    (lr0, n0), later = schedule[0], schedule[1:]
    keep = 0
    if groups is not None and PRUNE_STEPS is not None and 0 < PRUNE_STEPS < n0:
        g = np.asarray(groups)
        sizes = np.unique(g, return_counts=True)[1]
        if sizes.min() == sizes.max():
            keep = PRUNE_KEEP.get(int(sizes[0]), 0)
    prune = 0 < keep < (sizes[0] if keep else 0)
    st = _adam_init(u)
    if prune:
        u, st, best_u, best_v = _adam_rows(u, st, best_u, best_v, *args, a(lr0), PRUNE_STEPS)
        v = np.asarray(best_v)[:R]
        v = pd.Series(np.where(np.isfinite(v), v, np.inf))
        rows = np.flatnonzero((v.groupby(g).rank(method="first") <= keep).to_numpy())   # the leading rows of each group
        idx, args = padded(rows)
        take = lambda t: t[jnp.asarray(idx)] if getattr(t, "ndim", 0) >= 1 else t
        u, best_u, best_v = take(u), take(best_u), take(best_v)
        st = jax.tree_util.tree_map(take, st)
        n0 -= PRUNE_STEPS
    u, st, best_u, best_v = _adam_rows(u, st, best_u, best_v, *args, a(lr0), n0)
    for lr, steps in later:
        start = best_u if float(best_v.min()) < np.inf else u
        u, st, best_u, best_v = _adam_rows(start, _adam_init(start), best_u, best_v, *args, a(lr), steps)
    lo_j, hi_j = jnp.asarray(lo[idx]), jnp.asarray(hi[idx])
    theta = lo_j + (hi_j - lo_j) * jax.nn.sigmoid(jnp.asarray(best_u, jnp.float64))
    if ADAM_FLOAT32:      # the best points re-evaluated in float64: the Δν choice and logpost keep full precision
        best_v = _nlp_rows_jit(theta, jnp.asarray(X[idx]), jnp.asarray(Yb[idx]), jnp.asarray(Nb[idx]),
                               jnp.asarray(dnus[idx]), float(eps_sigma), float(l1))
    theta_all, nlp_all = np.array(theta0, float), np.full(R, np.inf)
    theta_all[rows], nlp_all[rows] = np.asarray(theta)[:len(rows)], np.asarray(best_v)[:len(rows)]
    return theta_all, nlp_all


_nlp_rows_jit = jax.jit(_nlp_rows)
_hess_nlp = jax.jit(jax.hessian(_nlp))


def _initial_thetas(dnu, x, Y, n, n_bins, use_l1, eps_offsets, warm=None):
    """Start points for one Δν: prior ε shifted by each offset (+ a warm start)."""
    bw = dnu / n_bins
    ep = eps_prior_mean(dnu)
    ymean = Y / n

    def h_at(xc):
        d = (x - xc + dnu / 2) % dnu - dnu / 2
        return max(np.max(ymean[np.abs(d) < 1.5 * bw]) - 1.0, 0.2)

    starts = []
    for de in eps_offsets:
        eps0, d02_0, d01_0 = ep + de, _D02_START * dnu, 0.0
        x0, x1, x2 = ridge_positions(dnu, eps0, d02_0, d01_0)
        w0 = 3 * bw
        starts.append([eps0, d02_0, d01_0,
                       np.log(h_at(x0)), np.log(h_at(x1) if use_l1 else 1e-2), np.log(h_at(x2)),
                       np.log(w0), np.log(2 * w0 if use_l1 else bw), np.log(w0)])
    if warm is not None:
        starts.append(list(warm))
    return np.array(starts)


def _scan(grid, nu, snr, n_bins, eps_sigma, use_l1, eps_offsets, warm=None, shift=0.0):
    """Fit every Δν in `grid` (all starts at once). Returns lnP [G], thetas [G, 9], data per G.
    shift: the spectrum is folded as ν - shift Δν, so that the ε of the fit is the true one minus shift and its
    prior (centred on the giant relation) is centred on the giant relation + shift for the true ε (fit_star)."""
    G = len(grid)
    data = [collapse(nu - shift * d, snr, d, n_bins) for d in grid]
    th0, rows_g, rows_dnu = [], [], []
    for g, d in enumerate(grid):
        x, Y, n = data[g]
        t = _initial_thetas(d, x, Y, n, n_bins, use_l1, eps_offsets, warm)
        th0.append(t); rows_g += [g] * len(t); rows_dnu += [d] * len(t)
    th0 = np.concatenate(th0); rows_g = np.array(rows_g); rows_dnu = np.array(rows_dnu)
    lo, hi = make_bounds(rows_dnu, n_bins, use_l1)
    th0 = np.clip(th0, lo, hi)
    X = np.stack([data[g][0] for g in rows_g]); Yb = np.stack([data[g][1] for g in rows_g])
    Nb = np.stack([data[g][2] for g in rows_g])
    theta, nlp = _fit_rows(th0, lo, hi, X, Yb, Nb, rows_dnu, eps_sigma, 1.0 if use_l1 else 0.0, groups=rows_g)
    lp = np.full(G, -np.inf); best = [None] * G
    for r in range(len(nlp)):
        g = rows_g[r]
        if -nlp[r] > lp[g]:
            lp[g], best[g] = -nlp[r], theta[r]
    return lp, best, data


def fit_star(star, n_dnu=4, dnu_range=0.05, dnu_step=None, eps_sigma=0.1, use_l1=True,
             bkg_window=3, overview=None, data=None, data_is_snr=False, combs=None, verbose=False, bkg=None,
             eps_mean=None, d02_lo=None, eps_half=None):
    """Fit Δν, ε, δν02, δν01 for one star. Returns a dict of results.

    `data=(nu, y, numax, dnu0)` bypasses overview.txt / PDS/ / psd_bg/ for a star not
    in the catalogue: y is raw power (a running-median background is used) or, with
    data_is_snr=True, an S/B spectrum (bkg='bg'; `combs` = the removed harmonic combs).
    bkg = dict(level=background [ppm²/μHz] on the grid of nu, sig_env=σ_env [μHz], nyquist=ν_Nyq [μHz]) gives the
    radial-mode amplitude A_max (radial_amplitude); without it A_max is nan.
    eps_mean: centre of the ε prior instead of the giant relation 0.610 + 0.625 log10 Δν (e.g. eps_dwarf(Teff));
    d02_lo: lower bound of δν02 / Δν instead of 0.07 (0.03 for main-sequence stars); eps_half: ε is kept within
    this of the centre of its prior instead of 0.5 (below 0.5 the other ridge, half an order away, is excluded).
    """
    global _D02_LO, _EPS_HALF, _D02_START
    _D02_LO = 0.07 if d02_lo is None else float(d02_lo)
    _EPS_HALF = 0.5 if eps_half is None else float(eps_half)
    _D02_START = 0.12 if d02_lo is None else DWARF["d02_start"]
    eps_starts = (-0.25, 0.0, 0.25) if d02_lo is None else DWARF["eps_starts"]
    if data is None:
        nu_all, y_all, numax, dnu0, source, combs = load_snr(star, overview)
    else:
        nu_all, y_all, numax, dnu0 = data
        source = "bg" if data_is_snr else "raw"
        combs = combs or []
    nu, snr, n_bins = prepare(nu_all, y_all, numax, dnu0, n_dnu=n_dnu,
                              is_snr=(source in ("psd_bg", "bg")), bkg_window=bkg_window)
    if len(nu) < 10 * n_bins:
        raise ValueError(f"{star}: too few points in window ({len(nu)})")

    if dnu_step is None:
        dnu_step = dnu0 / (2 * n_dnu * n_bins)
    grid = np.arange(dnu0 * (1 - dnu_range), dnu0 * (1 + dnu_range) + dnu_step / 2, dnu_step)
    # another ε prior: the fit runs on the spectrum shifted by s Δν, i.e. on ε - s (exactly the same code path,
    # and for s = 0 the same numbers)
    s_eps = 0.0 if eps_mean is None else float(eps_mean) - float(eps_prior_mean(dnu0))

    # coarse scan, three ε starts per Δν, all fitted at once
    lp, thetas, _ = _scan(grid, nu, snr, n_bins, eps_sigma, use_l1, eps_starts, shift=s_eps)
    if verbose:
        print(f"  coarse scan: {len(grid)} Δν x 3 starts, best lnP {lp.max():.1f}", flush=True)

    # The profile carries bin-alignment jitter (ridges are only ~2 bins wide), so locate
    # the peak and its width on a 3-point running mean rather than on the raw profile.
    lp_s = np.convolve(lp, np.ones(3) / 3, mode="same")
    lp_s[0], lp_s[-1] = lp[0], lp[-1]
    ib = int(np.argmax(lp_s))

    # fine refinement within ± 1 coarse step of the smoothed maximum, warm-started, on the
    # resolution-tied fold (fit_bins); everything below uses these bins
    n_scan, n_bins = n_bins, fit_bins(dnu0, np.median(np.diff(nu)))
    fine = np.arange(grid[ib] - dnu_step, grid[ib] + dnu_step + dnu_step / 10, dnu_step / 5)
    fine = fine[fine > 0]
    lpf, thf, dataf = _scan(fine, nu, snr, n_bins, eps_sigma, use_l1, (0.0,), warm=thetas[ib], shift=s_eps)
    jb = int(np.argmax(lpf))
    dnu, theta, (x, Y, n) = fine[jb], thf[jb], dataf[jb]
    lp_best = lpf[jb]

    # Δν uncertainty: half-width of the contiguous region around the peak where the smoothed
    # coarse profile is within max(0.5, 2 x jitter) of its maximum, floor = one coarse step.
    jitter = np.std(lp - lp_s)
    above = lp_s >= lp_s[ib] - max(0.5, 2 * jitter)
    lo_i = ib
    while lo_i > 0 and above[lo_i - 1]:
        lo_i -= 1
    hi_i = ib
    while hi_i < len(grid) - 1 and above[hi_i + 1]:
        hi_i += 1
    e_dnu = max((grid[hi_i] - grid[lo_i]) / 2, dnu_step)

    # other uncertainties from the jax Hessian at fixed Δν
    lo_b, hi_b = make_bounds(dnu, n_bins, use_l1)
    H = np.asarray(_hess_nlp(jnp.asarray(theta), jnp.asarray(x), jnp.asarray(Y), jnp.asarray(n),
                             float(dnu), float(eps_sigma), 1.0 if use_l1 else 0.0))
    free = [i for i in range(9) if use_l1 or i not in (2, 4, 7)]
    err = np.full(9, np.nan)
    try:
        cov = np.linalg.pinv(H[np.ix_(free, free)])
        err[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        pass
    for i in range(9):   # a Hessian estimate is meaningless for a parameter on a bound
        if min(theta[i] - lo_b[i], hi_b[i] - theta[i]) < 1e-3 * (hi_b[i] - lo_b[i]):
            err[i] = np.nan

    eps, d02, d01, lh0, lh1, lh2, lw0, lw1, lw2 = theta
    h = np.exp([lh0, lh1, lh2]); w = np.exp([lw0, lw1, lw2])
    dlogL_flat = log_like(theta, x, Y, n, dnu, use_l1) - log_like_flat(Y)

    flags = []
    if ib in (0, len(grid) - 1):
        flags.append("dnu_edge")
    if min(d02 - lo_b[1], hi_b[1] - d02) < 0.01 * dnu:
        flags.append("d02_bound")
    if min(eps - lo_b[0], hi_b[0] - eps) < 0.01:
        flags.append("eps_bound")
    if use_l1 and min(abs(d01 - lo_b[2]), abs(hi_b[2] - d01)) < 0.01 * dnu:
        flags.append("d01_bound")
    if use_l1 and h[1] < 0.3 * max(h[0], h[2]):
        flags.append("l1_weak")
    bw = dnu / n_bins
    if w[0] < 1.5 * bw or w[2] < 1.5 * bw:
        flags.append("w_floor")          # ridge narrower than a bin: likely a single spike, not a ridge
    if h[0] < h[2]:
        flags.append("h0_lt_h2")         # l=0 weaker than l=2: identification suspect
    if dlogL_flat < 50:
        flags.append("low_snr")          # ridges barely improve on a flat collapsed spectrum
    if w[2] > L2_BROAD * dnu:
        flags.append("l2_broad")         # informational: l=2 ridge blended, δν02 unreliable (see Flags)
    if combs:
        flags.append("comb_removed")     # a coherent harmonic comb was cleaned from the S/B spectrum

    if s_eps != 0.0:                                     # back to the true ε and the unshifted fold
        eps = eps + s_eps
        theta = np.array(theta, float)
        theta[0] = eps
        x, Y, n = collapse(nu, snr, dnu, n_bins)
    _D02_LO, _EPS_HALF, _D02_START = 0.07, 0.5, 0.12
    x0, x1, x2 = ridge_positions(dnu, eps, d02, d01)
    vis = visibilities(nu, snr, numax, dnu, eps)
    a_max = (np.nan, np.nan)
    if bkg is not None:
        a_max = radial_amplitude(nu, snr, np.interp(nu, nu_all, bkg["level"]), numax, bkg["sig_env"], dnu, eps,
                                 bkg["nyquist"])
    return dict(
        star=star, numax=numax, dnu_cat=dnu0, bkg=source, n_comb=sum(len(c[1]) for c in combs),
        dnu=dnu, e_dnu=e_dnu,
        eps=eps, e_eps=err[0],
        d02=d02, e_d02=err[1],
        d01=d01 if use_l1 else np.nan, e_d01=err[2] if use_l1 else np.nan,
        h0=h[0], h1=h[1] if use_l1 else np.nan, h2=h[2],
        w0=w[0], w1=w[1] if use_l1 else np.nan, w2=w[2],
        **vis, A_max=a_max[0], e_A_max=a_max[1],
        x0=x0, x1=x1 if use_l1 else np.nan, x2=x2,
        logpost=lp_best, dlogL_flat=dlogL_flat,
        flag=";".join(flags),
        use_l1=use_l1, n_bins=n_bins, n_bins_scan=n_scan, n_dnu=n_dnu,
        theta=theta, x=x, Y=Y, n=n, model=ridge_model(x, dnu, theta, use_l1),
        dnu_grid=grid, logpost_grid=lp, logpost_grid_smooth=lp_s, dnu_fine=fine, logpost_fine=lpf,
        nu=nu, snr=snr,
    )


# ----------------------------------------------------------------------------- plot

RIDGE_COLORS = {0: "C0", 2: "C2", 1: "C1"}


class FitFigure:
    """The diagnostic figure of a fit (replicated echelle, collapsed echelle with the model, Δν scan), with its
    artists kept so that update(r) redraws it for another star. Building a figure and drawing it for the first time
    costs ~110 ms (axes and tick objects), redrawing ~45 ms, so a batch worker keeps one FitFigure (_batch_figure);
    plot_fit builds a new one. Both give the same picture (pixel-identical on 60 stars)."""

    def __init__(self, use_l1=True, fig=None):
        if fig is None:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(8, 11))
        self.fig, self.use_l1 = fig, use_l1
        gs = fig.add_gridspec(3, 1, height_ratios=[3, 1.3, 1.2], hspace=0.3)
        ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharex=ax0); ax2 = fig.add_subplot(gs[2])
        self.axes = ax0, ax1, ax2
        self.degrees = [0, 2] + ([1] if use_l1 else [])

        # replicated echelle of the S/B spectrum folded with the fitted Δν
        self.im = ax0.imshow(np.zeros((2, 2)), extent=(0, 1, 0, 1), aspect="auto", interpolation="nearest", cmap="gray_r")
        self.numax_line = ax0.axhline(0.5, color="C3", ls="--", lw=1, alpha=0.6)
        self.ridges0 = [ax0.axvline(0.5, color=RIDGE_COLORS[l], ls=":", lw=1.2, alpha=0.8) for l in self.degrees for k in (0, 1)]
        ax0.set_ylabel("ν [μHz]")

        # collapsed echelle, replicated over 2Δν; shown at the scan binning (the fit's finer bins,
        # up to 1024 per Δν, are too noisy to read), the model on a fine grid
        self.collapsed, = ax1.plot([], [], color="k", lw=1, drawstyle="steps-mid", label="collapsed S/B")
        self.model, = ax1.plot([], [], color="C3", lw=1.5, label="model")
        self.ridges1 = [ax1.axvline(0.5, color=RIDGE_COLORS[l], ls=":", lw=1.2, alpha=0.8, label=f"l={l}" if k == 0 else None)
                        for l in self.degrees for k in (0, 1)]
        ax1.set_xlabel("ν mod Δν [μHz]"); ax1.set_ylabel("mean S/B")
        ax1.legend(fontsize=8, ncol=5, loc="upper right")

        # Δν scan
        self.scan, = ax2.plot([], [], color="0.6", lw=0.8, marker=".", ms=3, label="scan")
        self.smooth, = ax2.plot([], [], color="k", lw=1.2, label="smoothed")
        self.fine, = ax2.plot([], [], color="C3", lw=1, label="fine (shifted)")
        self.span = ax2.axvspan(0.4, 0.6, color="C0", alpha=0.15)
        self.cat = ax2.axvline(0.5, color="C3", ls="--", lw=1, alpha=0.6, label="catalogue")
        self.best = ax2.axvline(0.5, color="C0", ls="-", lw=1, alpha=0.8, label="best")
        ax2.set_xlabel("trial Δν [μHz]"); ax2.set_ylabel("ln posterior")
        ax2.legend(fontsize=8, loc="lower right")

    def update(self, r):
        """Show the fit r (a fit_star result with the same use_l1). Returns the figure."""
        ax0, ax1, ax2 = self.axes
        dnu, numax = r["dnu"], r["numax"]
        fmin, fmax = numax - r["n_dnu"] * r["dnu_cat"], numax + r["n_dnu"] * r["dnu_cat"]
        z, ext = frequency_echelle(r["nu"], r["snr"], dnu, fmin=fmin, fmax=fmax, echelle_type="replicated")
        self.im.set_data(z); self.im.set_extent(ext)
        self.im.set_clim(np.nanmin(z), np.nanpercentile(z, 99.5))
        self.numax_line.set_ydata([numax, numax])
        ax0.relim(); ax0.autoscale_view(scalex=False)       # the image, and νmax if it lies outside (νmax > Nyquist)
        xl = {0: r["x0"], 2: r["x2"], 1: r["x1"]}
        pos = [xl[l] + k * dnu for l in self.degrees for k in (0, 1)]
        for lines in (self.ridges0, self.ridges1):
            for line, v in zip(lines, pos):
                line.set_xdata([v, v])
        ax0.set_title(f"{r['star']}:  Δν = {dnu:.4f} ± {r['e_dnu']:.4f} (cat {r['dnu_cat']:.3f}),  "
                      f"ε = {r['eps']:.3f},  δν02 = {r['d02']:.3f},  δν01 = {r['d01']:.3f}  [μHz]"
                      + f"\nV1 = {r['V1']:.2f}, V2 = {r['V2']:.2f}   background: {r['bkg']}"
                      + (f"   flags: {r['flag']}" if r["flag"] else ""),
                      fontsize=10)

        xs, Ys, ns = collapse(r["nu"], r["snr"], dnu, r.get("n_bins_scan", r["n_bins"]))
        xf = np.linspace(0, dnu, 1000, endpoint=False)
        mf = ridge_model(xf, dnu, r["theta"], r["use_l1"])
        self.collapsed.set_data(np.r_[xs, xs + dnu], np.r_[Ys / ns, Ys / ns])
        self.model.set_data(np.r_[xf, xf + dnu], np.r_[mf, mf])
        ax1.set_xlim(0, 2 * dnu)
        ax1.relim(); ax1.autoscale_view(scalex=False)

        self.scan.set_data(r["dnu_grid"], r["logpost_grid"])
        self.smooth.set_data(r["dnu_grid"], r["logpost_grid_smooth"])
        # the fine profile uses the finer fold, so its ln P has another zero point: align the maxima
        self.fine.set_data(r["dnu_fine"], r["logpost_fine"] - np.max(r["logpost_fine"]) + np.max(r["logpost_grid_smooth"]))
        self.span.set_x(dnu - r["e_dnu"]); self.span.set_width(2 * r["e_dnu"])
        self.cat.set_xdata([r["dnu_cat"], r["dnu_cat"]]); self.best.set_xdata([dnu, dnu])
        ax2.relim(); ax2.autoscale_view()
        return self.fig


def plot_fit(r, fig=None):
    """A new diagnostic figure of the fit r (see FitFigure)."""
    return FitFigure(r["use_l1"], fig).update(r)


_BATCH_FIGURES = {}


def _batch_figure(r):
    """The worker's reusable figure (one per use_l1; not registered with pyplot), showing r."""
    f = _BATCH_FIGURES.get(r["use_l1"])
    if f is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(8, 11)); FigureCanvasAgg(fig)
        f = _BATCH_FIGURES[r["use_l1"]] = FitFigure(r["use_l1"], fig)
    return f.update(r)


# ------------------------------------------------------------------------------ cli

RESULT_COLS = ["star", "numax", "dnu_cat", "bkg", "n_comb", "dnu", "e_dnu", "eps", "e_eps", "d02", "e_d02",
               "d01", "e_d01", "h0", "h1", "h2", "w0", "w1", "w2", "V1", "e_V1", "V2", "e_V2", "V3", "e_V3",
               "A_max", "e_A_max", "logpost", "dlogL_flat", "flag"]


def summary_row(r):
    return {k: r[k] for k in RESULT_COLS}


def print_summary(r):
    print(f"{r['star']}  numax={r['numax']:.3f}  dnu_cat={r['dnu_cat']:.3f}  background={r['bkg']}")
    print(f"  Δν   = {r['dnu']:.4f} ± {r['e_dnu']:.4f} μHz")
    print(f"  ε    = {r['eps']:.3f} ± {r['e_eps']:.3f}   (prior mean {eps_prior_mean(r['dnu']):.3f})")
    print(f"  δν02 = {r['d02']:.4f} ± {r['e_d02']:.4f} μHz  ({r['d02']/r['dnu']:.3f} Δν)")
    if r["use_l1"]:
        print(f"  δν01 = {r['d01']:.4f} ± {r['e_d01']:.4f} μHz  ({r['d01']/r['dnu']:.3f} Δν)")
    print(f"  heights h0,h1,h2 = {r['h0']:.2f}, {r['h1']:.2f}, {r['h2']:.2f};  "
          f"widths w0,w1,w2 = {r['w0']:.3f}, {r['w1']:.3f}, {r['w2']:.3f} μHz")
    print(f"  visibilities V_l^2 (Stello et al. 2016)  V1 = {r['V1']:.3f} ± {r['e_V1']:.3f},  "
          f"V2 = {r['V2']:.3f} ± {r['e_V2']:.3f},  V3 = {r['V3']:.3f} ± {r['e_V3']:.3f}")
    print(f"  ΔlnL over flat model = {r['dlogL_flat']:.1f}" + (f"   flags: {r['flag']}" if r["flag"] else ""))


def run_all(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(exist_ok=True)
    csv_path = OUT_DIR / "p_asymp_fits.csv"
    df = load_overview().sort_values("dnu").reset_index(drop=True)
    index_csv = ROOT / "PDS_plots" / "index.csv"
    if index_csv.exists():
        rank = pd.read_csv(index_csv, dtype={"rank": str}).set_index("star")["rank"]
    else:
        width = len(str(len(df)))
        rank = pd.Series([f"{i+1:0{width}d}" for i in range(len(df))], index=df["star"])

    done = {}
    if csv_path.exists() and not args.force:
        old = pd.read_csv(csv_path)
        done = {row["star"]: row.to_dict() for _, row in old.iterrows()}

    rows, failed = [], []
    for i, row in df.iterrows():
        star = row["star"]
        if args.batch is not None and row["batch"] not in args.batch:
            if star in done:  # outside the requested batches: keep the existing row as is
                rows.append(done[star])
            continue
        out = OUT_DIR / f"{rank[star]}_{star}.png"
        if star in done and out.exists():
            rows.append(done[star]); continue
        try:
            r = fit_star(star, n_dnu=args.n_dnu, dnu_range=args.dnu_range, eps_sigma=args.eps_sigma,
                         use_l1=not args.no_l1, overview=df)
            fig = plot_fit(r); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
            rows.append(summary_row(r))
            print(f"[{i+1}/{len(df)}] {out.name}  dnu={r['dnu']:.4f} (cat {r['dnu_cat']:.3f})  "
                  f"eps={r['eps']:.3f}  d02={r['d02']:.3f}  [{r['bkg']}] {r['flag']}", flush=True)
        except Exception as e:
            failed.append((star, repr(e))); plt.close("all")
            print(f"[{i+1}/{len(df)}] {star} FAILED: {e!r}", flush=True)
        pd.DataFrame(rows, columns=RESULT_COLS).to_csv(csv_path, index=False)
    # final write: rows carried over after the last new fit would otherwise be dropped
    pd.DataFrame(rows, columns=RESULT_COLS).to_csv(csv_path, index=False)

    print(f"\nwrote {csv_path} ({len(rows)} stars)")
    if failed:
        print(f"{len(failed)} star(s) failed:")
        for star, err in failed:
            print(f"  {star}: {err}")



# ------------------------------------------------------------------------------ folder mode

DNU_SCALING = (0.263, 0.772)   # Δν ≈ 0.263 νmax^0.772 (Stello et al. 2009), for stars without a catalogue Δν
DNU_RANGE_SCALING = 0.15       # ... scanned over ± this fraction (the relation scatters by ~5-10%)
FOLDER_COLS = RESULT_COLS + ["dnu_source", "dnu_range", "eps_prior"]


def _fit_folder_one(job):
    """Worker for --bg-dir: fit one star from its S/B spectrum, save the figure. Returns (row, msg)."""
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    star = job["star"]
    t0 = time.time()
    try:
        d = pd.read_parquet(job["path"])
        nu = d["freq_uHz"].to_numpy()
        snr, combs = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu0"])
        bkg = None
        if job.get("ps_path") and Path(job["ps_path"]).exists():      # background level = power / (S/B), for A_max
            ps = pd.read_parquet(job["ps_path"])
            if len(ps) == len(d) and np.allclose(ps["freq_uHz"].to_numpy()[[0, -1]], nu[[0, -1]]):
                with np.errstate(divide="ignore", invalid="ignore"):
                    bkg = dict(level=ps["psd"].to_numpy() / d["snr"].to_numpy(), sig_env=job["sig_env"],
                               nyquist=job["nyquist"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fit_star(star, data=(nu, snr, job["numax"], job["dnu0"]), data_is_snr=True, combs=combs,
                         **job["kw"], dnu_range=job["dnu_range"], bkg=bkg)
        eps_prior = job["kw"].get("eps_mean")
        eps_prior = float(eps_prior_mean(r["dnu"])) if eps_prior is None else float(eps_prior)
        if job["plot_path"]:
            _batch_figure(r).savefig(job["plot_path"], dpi=120, bbox_inches="tight")
        row = dict(summary_row(r), dnu_source=job["dnu_source"], dnu_range=job["dnu_range"], eps_prior=eps_prior)
        return row, (f"{star}  Δν={r['dnu']:.4f} (guess {job['dnu0']:.3f}, {job['dnu_source']})  "
                     f"ε={r['eps']:.3f}  δν02={r['d02']:.3f}  {r['flag']}  [{time.time() - t0:.1f} s]")
    except Exception as e:
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"


def _folder_jobs(args):
    from .batch import star_name, stars_in
    bg_dir = Path(args.bg_dir)
    stars = stars_in(bg_dir, ".bg.parquet") if args.all else [star_name(s) for s in args.stars]
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    guess = None
    if args.dnu_csv:
        guess = pd.read_csv(args.dnu_csv)
        guess["star"] = guess["star" if "star" in guess.columns else "KIC"].map(star_name)
        guess = guess.set_index("star")
    out_csv = Path(args.out) / "pmodes_fits.csv"
    done = set(pd.read_csv(out_csv)["star"]) if args.skip_done and out_csv.exists() else set()
    kw = dict(n_dnu=args.n_dnu, eps_sigma=args.eps_sigma, use_l1=not args.no_l1)
    ps_dir = Path(args.ps_dir) if getattr(args, "ps_dir", None) else bg_dir.parent / "ps"   # for A_max
    if not ps_dir.is_dir():
        print(f"no power spectra in {ps_dir}: A_max will be nan (--ps-dir)")
        ps_dir = None
    jobs, skipped = [], []
    for star in stars:
        if star in done:
            continue
        f = bg_dir / f"{star}.bg.parquet"
        if not f.exists() or star not in bg.index:
            skipped.append((star, "no S/B spectrum" if not f.exists() else "no background fit"))
            continue
        numax = float(bg.loc[star, "numax"])
        if guess is not None and star in guess.index and np.isfinite(guess.loc[star, "dnu"]):
            dnu0 = float(guess.loc[star, "dnu"])
            src = str(guess.loc[star, "source"]) if "source" in guess.columns else "catalogue"
            rng = float(guess.loc[star, "dnu_range"]) if "dnu_range" in guess.columns else args.dnu_range
        else:
            dnu0, src, rng = DNU_SCALING[0] * numax ** DNU_SCALING[1], "numax_scaling", DNU_RANGE_SCALING
        b = bg.loc[star]
        kw_star = kw
        preset = getattr(args, "preset", "auto")
        if preset == "dwarf" or (preset == "auto" and dnu0 > DWARF["dnu_min"]):
            teff = float(guess.loc[star, "teff"]) if guess is not None and star in guess.index \
                and "teff" in guess.columns and np.isfinite(guess.loc[star, "teff"]) else None
            kw_star = dict(kw, d02_lo=DWARF["d02_lo"], eps_half=DWARF["eps_half"] if teff is not None else None,
                           eps_mean=float(eps_dwarf(teff)) if teff is not None else DWARF["eps0"],
                           eps_sigma=DWARF["eps_sigma"] if teff is not None else DWARF["eps_sigma_no_teff"])
        jobs.append(dict(star=star, path=str(f), numax=numax, dnu0=dnu0, dnu_source=src, dnu_range=rng,
                         kw=kw_star, plot_path=str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir else None,
                         ps_path=str(ps_dir / f"{star}.psd.parquet") if ps_dir else None,
                         sig_env=float(b.get("sig_env", np.nan)), nyquist=float(b.get("nyquist", np.nan))))
    return jobs, skipped


def run_folder(args):
    from . import batch
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    jobs, skipped = _folder_jobs(args)
    for star, why in skipped:
        print(f"{star}: skipped ({why})")
    csv_path = Path(args.out) / "pmodes_fits.csv"
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(_fit_folder_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, FOLDER_COLS, sort="numax"))
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("star", nargs="?", help="star name, e.g. KIC2017541")
    p.add_argument("--all", action="store_true", help="fit every star in the overview files, write to p_asymp/")
    p.add_argument("-o", "--output", default=None, help="save the single-star figure here instead of showing")
    p.add_argument("-n", "--n-dnu", type=float, default=4, help="half-window in units of catalogue Δν (default 4)")
    p.add_argument("--dnu-range", type=float, default=0.05, help="scan Δν within ± this fraction of catalogue (default 0.05)")
    p.add_argument("--eps-sigma", type=float, default=0.1, help="σ of the Gaussian ε prior (default 0.1)")
    p.add_argument("--no-l1", action="store_true", help="drop the l=1 ridge from the model")
    p.add_argument("--force", action="store_true", help="--all: redo stars already in the CSV")
    p.add_argument("--batch", type=int, nargs="+", default=None,
                   help="--all: only fit stars in these batches, e.g. --batch 2 (rows of other stars are kept)")
    p.add_argument("--pds", default=None, help="raw PDS file for a star not in overview.txt (needs --numax and --dnu)")
    p.add_argument("--numax", type=float, default=None, help="νmax [μHz] when using --pds")
    p.add_argument("--dnu", type=float, default=None, help="catalogue Δν [μHz] when using --pds")
    p.add_argument("--update", action="store_true",
                   help="single star: write/replace its row in p_asymp/p_asymp_fits.csv and save the ranked figure there")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--bg-dir", default=None,
                   help="folder mode: S/B spectra <bg-dir>/KIC<id>.bg.parquet and <bg-dir>/background_fits.csv (νmax)")
    p.add_argument("--bg-fits", default=None, help="folder mode: background fits CSV (default <bg-dir>/background_fits.csv)")
    p.add_argument("--dnu-csv", default=None,
                   help="folder mode: Δν guesses, columns KIC (or star), dnu[, source, dnu_range]; stars without "
                        f"one use Δν = {DNU_SCALING[0]} νmax^{DNU_SCALING[1]} scanned over ±{DNU_RANGE_SCALING * 100:.0f}%%")
    p.add_argument("--ps-dir", default=None,
                   help="folder mode: power spectra <star>.psd.parquet (freq_uHz, psd) on the grid of the S/B spectra, "
                        "for the radial-mode amplitude A_max (default: the folder ps/ next to --bg-dir)")
    p.add_argument("--out", default=None, help="folder mode: write pmodes_fits.csv here")
    p.add_argument("--plot-dir", default=None, help="folder mode: write <star>.png here")
    p.add_argument("--skip-done", action="store_true", help="folder mode: skip stars already in pmodes_fits.csv")
    p.add_argument("-j", "--jobs", type=int, default=1, help="folder mode: worker processes (one thread each)")
    p.add_argument("--preset", choices=("auto", "giant", "dwarf"), default="auto",
                   help="folder mode: giant = the ε prior of red giants and δν02 > 0.07 Δν; dwarf = ε from the "
                        "`teff` column of --dnu-csv (eps_dwarf; 1.28 ± 0.3 without one) and δν02 > 0.03 Δν; "
                        f"auto (default) = dwarf where the Δν guess is above {DWARF['dnu_min']:g} μHz")
    p.add_argument("--stars", nargs="+", default=None, dest="star_list",
                   help="folder mode: fit these stars (replacing their rows), e.g. after new Δν/νmax guesses")
    args = p.parse_args()

    if args.bg_dir:
        if not args.out:
            p.error("--bg-dir needs --out")
        if not args.all and not args.star and not args.star_list:
            p.error("give a star name, --stars or --all")
        args.stars = args.star_list or ([args.star] if args.star else [])
        run_folder(args); return
    if args.all:
        run_all(args); return
    if not args.star:
        p.error("give a star name or --all")

    data = None
    if args.pds:
        if args.numax is None or args.dnu is None:
            p.error("--pds needs --numax and --dnu")
        nu, ps = np.loadtxt(args.pds, unpack=True)
        data = (nu, ps, args.numax, args.dnu)
    r = fit_star(args.star, n_dnu=args.n_dnu, dnu_range=args.dnu_range, eps_sigma=args.eps_sigma,
                 use_l1=not args.no_l1, data=data, verbose=args.verbose)
    print_summary(r)
    import matplotlib.pyplot as plt
    fig = plot_fit(r)
    if args.update:
        update_row(r, fig)
    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight"); print(f"saved {args.output}")
    elif not args.update:
        plt.show()


def update_row(r, fig):
    """Replace one star's row in p_asymp_fits.csv (keeping the file's order) and its ranked figure."""
    OUT_DIR.mkdir(exist_ok=True)
    csv_path = OUT_DIR / "p_asymp_fits.csv"
    row = pd.DataFrame([summary_row(r)], columns=RESULT_COLS)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old.reindex(columns=list(dict.fromkeys(RESULT_COLS + list(old.columns))))   # older files: new columns
        if r["star"] in set(old["star"]):
            old.loc[old["star"] == r["star"], RESULT_COLS] = row.values
            new = old
        else:
            new = pd.concat([old, row], ignore_index=True)
    else:
        new = row
    new.to_csv(csv_path, index=False)
    index_csv = ROOT / "PDS_plots" / "index.csv"
    if index_csv.exists():
        rank = pd.read_csv(index_csv, dtype={"rank": str}).set_index("star")["rank"]
        if r["star"] in rank.index:
            out = OUT_DIR / f"{rank[r['star']]}_{r['star']}.png"
            fig.savefig(out, dpi=120, bbox_inches="tight")
            print(f"updated {csv_path.name} row and {out.name}")
            return
    print(f"updated {csv_path.name} row")


if __name__ == "__main__":
    main()
