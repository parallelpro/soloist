"""Granulation background + Gaussian envelope fits; background-normalised spectra (S/B) per star.

Each star's power density spectrum (ppm²/μHz) is fitted with the standard background model by maximum
likelihood (χ² statistics with 2 degrees of freedom, NLL = Σ [ln S + P/S]):

    S(nu) = W + eta^2(nu) * [ sum_i xi a_i^2/b_i / (1+(nu/b_i)^c)
                              + P_g exp(-(nu-numax)^2 / (2 sig^2)) ]

with THREE Harvey-like components (xi = 2 sqrt(2)/pi) sharing one exponent c: a low-frequency one (i=0; activity /
long-term plateau below ~0.5 uHz) and the two granulation ones of Kallinger et al. (2014), plus white noise W,
sinc^2 apodization eta, and a Gaussian oscillation envelope. Initial guesses for the granulation terms follow the
Kallinger numax scalings, seeded with the numax guess. The third component is needed for low-numax giants: with
only two, the Gaussian envelope drifts to numax -> 0 to absorb the plateau and the real oscillation bump is left
unmodelled.

Default model: fixed knees and c = 4 (FIX_C), 8 free parameters
-----------------------------------------------------------------
The granulation knees are not free but follow the fitted νmax, b1 = 0.317 νmax^0.970 and b2 = 0.948 νmax^0.992
(Kallinger et al. 2014; KNEES, --knees), tied inside the likelihood (tie_knees: zero gradient, no knee prior,
σ(ln b_i) = e_i σ(ln νmax)), and the exponent is held at 4. --free-knees fits b1, b2 (knee prior B_PRIOR), --free-c
fits c (prior about 4, C_PRIOR), --fix-c X holds c at another value. Without the window term (below) and the
fixed knees, c = 4 with free knees lets the envelope drift away from the bump to mimic a steeper cutoff; with both
it does not. What changes against free knees:
  - the b2-knee / envelope degeneracy at νmax 15-40 μHz (Knee prior, below) cannot occur;
  - the scatter of b1, b2 at fixed νmax is zero by construction; where a star's knees differ from the scaling, the
    misfit goes into c, a1, a2 and the envelope, i.e. into the background under the modes;
  - νmax is constrained by the granulation as well as by the envelope; for stars without an envelope (no_env) it
    is a granulation-based νmax.
Why these defaults (24,173 Kepler red giants, with the window term; likelihoods without priors):
    Fixed knees with free c against free knees and free c: νmax shift fixed - free +0.6 / +1.2 / +1.1 / +0.1 / -0.1%
    at νmax 1-5 / 5-15 / 15-40 / 40-100 / 100-285 μHz (1σ 1.5 / 1.4 / 1.0 / 0.5 / 0.1%); scatter against Yu et al.
    (2018) 3.6 -> 2.5% at 1-5 μHz, unchanged elsewhere; median ΔlnL 0.4 / 0.6 / 3.1 / 3.1 / 7.2, fixed knees rejected
    at p < 0.001 for 3 / 8 / 25 / 23 / 51% of the stars: above ~15 μHz many stars' knees are measurably off the
    Kallinger scaling. Unflagged fits 19,788 (free knees 20,064).
    With c = 4 as well (0.43 s per star): extra ΔlnL over fixed knees alone 2.9 / 1.2 / 0.9 / 1.0 / 0.9 (median; free
    c 4.3 / 4.1 / 4.1 / 4.2 / 3.9), c = 4 rejected at p < 0.001 for 33 / 18 / 12 / 15 / 14%; both constraints rejected
    (3 dof) for 28 / 20 / 32 / 33 / 59%; gran_collapse 1,019 (free 2,357), c_bound none; scatter against Yu+18 at 1-5
    μHz 3.9% (fixed knees alone 2.5%); background at νmax 14% lower than free at 1-5 μHz (hbr +10%), within 5%
    above. Unflagged 19,806 in both.
    So: fewer collapsed components and tighter clean scalings at little cost in likelihood.

Spectral window (--window-file; leak_kernel, leakage)
-----------------------------------------------------
The observed spectrum is the true one convolved with the spectral window of the gapped light curve, whose
sidelobes fall only as ν^-2 (plus a floor from single missing cadences); for luminous giants the leaked
low-frequency power dominates above the knees. With a window W(ν) (soloist.lightcurves.window_spectrum: the KB95
spectrum of a unit sine at the star's time stamps, ∫W = 1, in log bins) the model adds
S_leak(ν) = ∫ S_sig(ν') ½[W(|ν-ν'|) + W(ν+ν')] dν' (S_sig = granulation components + envelope; main lobe
|ν-ν'| < LEAK_MIN_RES/T left out), with the signal piecewise linear on a 400-point log grid and W integrated exactly
over each piece, interpolated from 300 output frequencies (leak_kernel). The leaked power is part of the
background used for S/B. Without a window the model is unchanged (bit-identical).
    Simulation: red-noise light curves of known spectrum sampled at real Kepler time stamps: measured / (input +
    leak) = 0.8-1.4 above 3 μHz, 7-70 without the term.
    24,173 Kepler red giants, without the term -> with it: median c at νmax 0.5-2 / 2-5 / 5-10 μHz 2.21 / 2.84 / 3.58
    -> 3.83 / 4.18 / 4.12 (≈4.1-4.2 up to 100 μHz); collapsed second component (a2 < 0.5 a1) 80 / 45% -> 19 / 6% at
    0.5-2 / 2-5 μHz; νmax +4 / +3% there, unchanged above 10 μHz; white noise 4-7x lower at low νmax, 0.7x at 20-50
    μHz; leaked power 10-15% of the background at νmax below 200 μHz, so the envelope height-to-background is ~14%
    lower (40% lower at νmax < 5 μHz, where the envelope S/B without the term is ~1.4x Yu et al. 2018's). νmax
    against Yu et al. (2020) at 1-3 μHz: -8.5% -> -0.3%, stars > 20% off 18% -> 3%; against Yu et al. (2018)
    unchanged (-0.2 / +0.5 / +0.9% at 10-50 / 50-150 / 150-250 μHz).
    Those numbers were measured with a kernel that sampled W at the grid nodes instead of integrating it over each
    piece, which makes the leakage ripple with ν. Against that kernel the present one moves νmax by ±0.3%, σ_env by
    ±4%, the envelope height / background by -3% in the median (±10%) and the NLL by -2.7 in the median (2,500
    stars), and it removes a wiggle of the envelope FWHM against νmax (peaks near 110, 178, 220 μHz): rms of the
    ln FWHM binned medians (5% bins) about a quadratic in ln νmax at 60-240 μHz 0.038 -> 0.016 (all stars; median
    νmax and σ_env shifts < 0.3% / < 1% in every νmax range). Above 240 μHz the FWHM rises 20-25% over the trend
    (super-Nyquist reflection; --alias does not remove it when the stars are binned by the νmax their Δν implies).

High-pass filtered light curves (--highpass; highpass_frame, leak_kernel)
-------------------------------------------------------------------------
Photometry without a systematics correction (TESS QLP SAP_FLUX) is filtered with soloist.lightcurves.highpass, a
Gaussian of σ days subtracted per orbit, which multiplies the power by H²(ν) = [1 - exp(-2π²σ²ν²)]². The filter
comes before the window, so the observed spectrum is
H²(ν) [W + η² S_sig(ν)] + ∫ H²(ν') S_sig(ν') ½[W(|ν-ν'|) + W(ν+ν')] dν'. The fit is done on the spectrum divided by H²
(the same Whittle likelihood up to a constant), with the leakage kernel multiplied by H²(ν')/H²(ν), and only above
the frequency where H² = HP_MIN = 0.25 (1.08 μHz for σ = 2 d); the outputs (S/B, background, plot) are in that
frame. σ is read from the spectrum file (highpass_sigma_d) unless --highpass gives it; spectra without it are
fitted as usual.
    Check of H² on real TESS sampling (white noise on the time stamps of 3 stars of the continuous viewing zone,
    σ = 2 d): effective / analytic transfer 0.94 / 0.88 / 0.88 / 0.92 / 0.97 at 0.94 / 1.3 / 1.9 / 2.7 / 3.7 μHz,
    within 2% above 5 μHz (orbit edges remove a little more than H²); below 0.7 μHz the analytic H² is too small by
    1.2-9x (a floor of ~0.01 from the edges), hence HP_MIN.
    Synthetic spectra (model x H², σ = 2 d, νmax = 2 μHz, 4 noise realisations): νmax +7 to +10% when the filter is
    ignored, within 1.4% with it. 30 TESS red giants against Sreenivas et al. (2026): clean fits 24 -> 26, at
    catalogue νmax < 8 μHz 4 -> 6 of 9 with a median offset +9.4 -> +5.4%; unchanged above (median shift < 1%).

Priors and bounds
-----------------
No prior on νmax or σ_env. A catalogue νmax is usually measured from the same light curves, so a prior centred
on it reuses the data: the guess is only the start point (and pins νmax during stage 1 of the fit, a start-up
device). Instead, hard bounds that are physical or instrumental limits (fit_bounds, _project): νmax within the
fitted range (to Nyquist; 2 ν_N with --alias), FWHM between max(3 bins, 0.05 νmax) and νmax -- flags numax_bound /
sig_bound. --numax-prior / --sig-prior bring Gaussian priors back (ln νmax about the guess; ln σ_env about 0.66
νmax^0.88 / 2.355).
    With such priors (widths 0.1 and 0.3) -> without, 1,200 Kepler red giants across νmax (clean with the priors):
    νmax shift (median) +0.45 / +0.18 / +0.09% at 0-3 / 3-8 / 8-20 μHz, < 0.02% at 20-200 μHz, -0.2% at 240-290; σ_env
    -5.7 / -2.2 / -1.4% below 20 μHz, < 1% at 20-200, -4 to -5% above 200 μHz (the centre of that σ prior is 1.2-2x
    our FWHM); errors on νmax unchanged, on σ_env +1-8%; against Yu et al. (2018) (431 stars) offset +0.71 ->
    +0.75%, robust scatter 1.48 -> 1.45%.
    24,206 Kepler red giants (0.16 s per star): against Yu+18 for 15,976 stars clean in both, offset +0.72 ->
    +0.74%, robust scatter 1.40 -> 1.40%; unflagged 21,203 -> 20,812 (new: sig_bound 1,378 -- 595 at FWHM = νmax, 783
    at the floor; numax_bound 257, 255 of them at Nyquist; no_env 1,142 -> 917); FWHM / 0.66 νmax^0.88 of clean fits
    at 220-240 / 240-260 / 260-283 μHz 0.48 / 0.52 / 0.61 -> 0.45 / 0.46 / 0.53, so part of the FWHM rise above 240 μHz
    comes from a σ_env prior.

Knee prior (B_PRIOR = 0.1; --free-knees only)
---------------------------------------------
The second granulation term and the envelope are nearly degenerate: with a loose knee prior (0.5) about a third
of the red-clump stars (and ~10% of the RGB stars) at numax 15-40 uHz move to b2 ~ 1.6 numax, c ~ 4.6, gaining only
ΔlnL ~ 7 but lowering the background under the envelope ~1.9x (mean S/B over numax ± 2 Δν 4.5 instead of Yu et al.
2018's 2.6). Check, 320 stars with Yu et al. (2018) .seis spectra (40 per numax bin, plus 40 such clump stars),
median ours/Yu envelope S/B with prior 0.5 -> 0.1: numax 8-15 1.26 -> 1.12, 15-25 1.57 -> 1.02, 25-40 1.52 -> 1.05,
40-70 1.06 -> 1.05, 70-120 0.96 -> 0.97, 120-200 0.93 -> 0.94; b2 > 1.3 numax drops to 0 everywhere, the likelihood
cost is ΔlnL ~ 0.1-0.4 outside the clump range, and νmax moves by < 0.1% there (~2% for the stars that leave the
wrong solution). At numax 3-8 uHz the envelope S/B is ~1.4x Yu's whatever the prior (measured without the window
term, which lowers it there: see above).

Dwarfs (--preset dwarf)
-----------------------
Main-sequence stars and subgiants observed in short cadence do not follow the giant model: with fixed knees and
c = 4 the envelope of every one of 7 LEGACY stars went to its widest allowed (FWHM = νmax) to mend the granulation
profile, and νmax ended up to a factor 3 off. Their spectra show one granulation knee near 0.3 νmax^0.97 falling
off with an exponent near 2 (1.4-2.7), and a slowly falling pedestal that reaches the Nyquist frequency instead of
a second component at νmax. The preset therefore fits the knees and the exponent without the priors about the
giant scalings (widths 5 in ln b and ln c instead of 0.1 and 0.3: effectively none) and lets the exponent go down
to 1 (C_LO; a per-process constant, so one run is either giant or dwarf). With that the envelope of most stars is
found, but for 12 of 59 LEGACY stars it settled 10-25% below the modes, on a smooth shoulder of power at ~0.8 νmax
that the shared exponent (median 2.0) does not describe (the second component of Kallinger et al. has a sharper
cut-off). The preset therefore also limits the envelope FWHM to 0.6 νmax (FWHM_MAX_FRAC, per process like C_LO)
and keeps νmax within 10% of the guess (--numax-range), which is meant to come from soloist.locate: the comb of
modes, not the smoothed bump. A fit on that bound (flag numax_bound, 16 of 64 LEGACY stars) says the bump and the
comb disagree; the S/B spectrum is still usable (the shoulder stays in it as a smooth rise below νmax).
    Kepler short cadence, guesses from soloist.locate: νmax / literature median 0.998, scatter 4.3%, within 10% for
    89% of 64 LEGACY stars (the 7 others: 5 with a weak, wrong locate and 2 at 0.89) and median 0.988, scatter 2.7%,
    within 10% for 86% of 36 subgiants (3 of the 5 others from a wrong locate); exponent c median 2.0 (LEGACY) / 2.2
    (subgiants), FWHM / νmax 0.43 / 0.37, envelope height over background 0.35 / 0.76. 0.3 s per star. Everything
    else -- bounds, flags, outputs -- is as for giants.

Outputs
-------
Per star (project mode: into psd_bg/):
    <star>_snr.parquet     freq_uHz, psd, background, snr (background = W + granulation, WITHOUT the envelope --
                           the envelope is the signal, so snr = psd/background peaks at the modes)
    <star>_bgfit.png       diagnostic: PSD + model components, and S/B
plus one summary row in background_fits.csv (merged: rows of stars not refitted in this run are kept).

Flags (column `flag` of background_fits.csv, ';'-separated)
    numax_off    fitted νmax more than NUMAX_OFF (20%) from the guess. Either the guess was
                 poor (e.g. a νmax predicted from logg, where the fit often lands on the real
                 modes) or the envelope settled on something else; check the plot.
    c_bound      the shared Harvey exponent c within 0.05 of its bounds (C_LO, C_HI) = (2, 8):
                 the background shape is not a normal granulation profile (contaminant,
                 coherent pulsations, strong activity); the S/B spectrum is unreliable.
    no_env       no oscillation envelope: its height over the background at νmax,
                 hbr = η²(νmax) P_g / B(νmax) (column `hbr`), below NO_ENV_HBR (0.05), or P_g not
                 detected at NO_ENV_SNR (1) σ (σ(ln P_g) > 1). In 24,099 fits of Kepler red giants (with "the width
                 never left its σ_env prior" as the second test) 877 are flagged, 450 of them with νmax > 100 μHz,
                 mostly targets whose νmax was predicted from the Berger et al. (2020) log g (flat S/B, or a
                 harmonic comb from a binary / contaminant). Unflagged stars: hbr ≥ 0.09 at the 1st percentile.
    gran_collapse  a2 < GRAN_COLLAPSE (0.5) a1: the second granulation component has collapsed and c,
                 a1, b1 absorb its power. Kepler red giants without the window term: 10% of clean
                 fits, 67% of RGB stars at νmax < 5 μHz (leakage), 23% above 120 μHz (b2 near Nyquist),
                 17% of the secondary clump (the broad envelope takes the granulation power).
    numax_bound  νmax on a hard bound (_project): the edge of the fitted range -- at Nyquist usually a
                 super-Nyquist or near-Nyquist star (its Δν says more than this νmax), at the low edge no envelope.
    sig_bound    σ_env on a hard bound: FWHM = νmax (a broad Gaussian absorbing background power) or the
                 floor max(3 bins, 0.05 νmax) (the Gaussian narrowed onto one or two peaks: very low νmax, short
                 light curves, or a spike).
    short_lc     SHORT_LC (3) / T > b1: fewer than three frequency bins below the first granulation
                 knee, so the knees and c are set by the priors.

Folder mode (no star list needed; see soloist.batch)
    python -m soloist.background --ps-dir ps --numax-csv numax_guess.csv \\
        --bg-out bg --plot-dir bg_plot --all -j 8 [--skip-done]
reads ps/<star>.psd.parquet (freq_uHz, psd), takes the νmax guess (and optionally a per-star ln-width
numax_prior) from the CSV, and writes bg/<star>.bg.parquet (freq_uHz, snr = psd / background; --columns adds psd,
background), bg/background_fits.csv and bg_plot/<star>.png.

Project mode (star list overview.txt and spectra in PDS/; see soloist.project)
    python -m soloist.background KIC2017541 [KIC...]
    python -m soloist.background --all
    python -m soloist.background --all --batch 2
    python -m soloist.background KIC2017541 --fmin 0.05
"""
import argparse
import os
from functools import partial

import numpy as np
import pandas as pd
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import optax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .project import ROOT, load_overview, load_star

REPO_DIR = str(ROOT)
OUTDIR = os.path.join(REPO_DIR, 'psd_bg')

XI = 2.0*np.sqrt(2.0)/np.pi
# Kepler long cadence: 29.4244 min -> Nyquist 283.21 uHz. The PDS files end
# exactly there, so it is fixed rather than derived from a light curve.
NYQUIST = 1e6 / (2 * 29.4244 * 60.0)
NUMAX_PRIOR = np.inf   # width of the Gaussian prior on ln(numax) about the guess: none (inf) -- a catalogue νmax
                       # comes from the same light curves, so it is only the start point.
                       # --numax-prior X / csv brings it back (e.g. 0.1; 0.5 for log g-based guesses)
SIG_PRIOR = np.inf     # width of the Gaussian prior on ln(sig_env) about 0.66 numax^0.88 / 2.355: none
                       # (that scaling is 1.2-2x our fitted FWHM). --sig-prior X brings it back (e.g. 0.3)
FWHM_MIN_BINS = 3.0    # hard lower bound of the envelope FWHM, in frequency bins (1/T) ...
FWHM_MIN_FRAC = 0.05   # ... and as a fraction of νmax (whichever is larger). Without the σ_env prior ~8% of a
                       # 1,200-star test collapsed the envelope onto one strong peak (FWHM ~ one rebinned bin);
                       # clean production envelopes have FWHM/νmax >= 0.11 (1st percentile in every νmax range)
FWHM_MAX_FRAC = float(os.environ.get('SOLOIST_BG_FWHM_MAX', 1.0))   # largest envelope FWHM / νmax; like C_LO a
                       # per-process constant (--preset dwarf: DWARF['fwhm_max'])
LN_FWHM = np.log(2*np.sqrt(2*np.log(2))) - np.log(FWHM_MAX_FRAC)   # hard upper bound FWHM <= FWHM_MAX_FRAC νmax,
                       # i.e. ln σ <= ln νmax - LN_FWHM
NO_ENV_SNR = 1.0       # flag 'no_env' also when P_g is detected below this many σ (σ(ln P_g) > 1/NO_ENV_SNR). 2σ
                       # flagged 43 of 1,200 clean envelopes with hbr 1-9 at low νmax, where P_g trades off against
                       # σ_env and the granulation; 1σ: 8 (and 50 of the 87 production no_env)
C_PRIOR = 0.3      # width of the Gaussian prior on ln(c) about ln(4)
B_PRIOR = 0.1      # width of the Gaussian priors on ln(b1), ln(b2) about the
                   # Kallinger scalings (0.317 numax^0.97, 0.948 numax^0.99), i.e.
                   # ~10%. Was 0.5: then ~1/3 of red-clump stars (numax 15-40) took a
                   # second solution, b2 ~ 1.6 numax with c ~ 4.6, that puts the
                   # background under the envelope ~1.9x too low (see module docstring)
KNEES = (0.317, 0.970, 0.948, 0.992)   # fixed-knee model: b_i = k_i νmax^e_i (Kallinger et al. 2014; default)
FIX_C = 4.0        # default Harvey exponent, held fixed (--free-c fits it; --fix-c X another value)
NUMAX_OFF = 0.2    # flag 'numax_off' when |numax/numax_cat - 1| exceeds this
NO_ENV_HBR = 0.05  # flag 'no_env' when the envelope height / background at numax is below this
GRAN_COLLAPSE = 0.5   # flag gran_collapse below this a2/a1
SHORT_LC = 3.0        # flag short_lc when SHORT_LC / T > b1
BIN_FRAC = 0.002   # rebin the spectrum for the fit to at most 0.2% of ν per bin (0: no rebinning)
ADAM_STEPS = 4000  # adam steps of stage 2 (stage 1: max(steps // 3, 500); with --newton: max(steps // 3, 300))
NEWTON_STEPS = 0   # damped Newton steps after adam in stage 2 (stage 1: 3/5 of them); 0 = adam only (default)
NEWTON_MAX_STEP = 0.5   # trust region of a Newton step: largest change of any log-parameter
PAD_BUCKET = 1024  # the fitted spectrum is padded with zero-weight bins to a multiple of this (_setup): the
                   # likelihood, its Hessian and the adam loop are compiled once per length and worker
ADAM_BUCKET = (256, 2048)   # ... and the adam loop runs on a multiple of 256 bins where there are more than 2048
                   # (_adam_view). Kepler 4-yr spectra have 2,580 bins after rebinning (-> 2,816 instead of 3,072),
                   # most others 2,050-2,560; padding to 1024 was 25% of the mean length (now 7%) and every adam
                   # step pays for it. Only the adam loop (0.26 s to compile) is compiled for the extra lengths
DWARF = dict(c_lo=1.0, b_prior=5.0, c_prior=5.0, fmin_frac=0.0, fwhm_max=0.6, numax_range=0.10)   # --preset dwarf
FIT_FMIN = 0.1     # uHz; default lower edge of the likelihood window. These
                   # giants have numax down to ~3 uHz (granulation knee
                   # b1 ~ 1 uHz), so the floor must sit well below 1 uHz;
                   # the few bins below 0.1 uHz (rising activity/long-term
                   # power) are excluded but still shown in the plot.


def load_psd(star, overview=None):
    """freq (uHz), power (ppm^2/uHz), Nyquist, catalog numax -- from PDS/."""
    nu, power, numax, _dnu = load_star(star, overview)
    m = np.isfinite(power) & (nu > 0) & (nu <= NYQUIST)
    return nu[m], power[m], NYQUIST, numax


NAMES = ['a0', 'b0', 'a1', 'b1', 'a2', 'b2', 'Pg', 'numax', 'sig_env', 'white', 'c']
I_B1, I_B2, I_NUMAX, I_SIG, I_C = 3, 5, 7, 8, 10
C_LO, C_HI = float(os.environ.get('SOLOIST_BG_C_LO', 2.0)), 8.0   # hard bounds on the Harvey exponent (sigmoid-mapped).
                        # The lower one is fixed per process (it is compiled into the likelihood): --preset dwarf
                        # sets the environment variable before the workers start (DWARF)


def c_from_theta(tc, xp=np):
    return C_LO + (C_HI - C_LO) / (1 + xp.exp(-tc))


def theta_from_c(c):
    f = (c - C_LO) / (C_HI - C_LO)
    return float(np.log(f / (1 - f)))


def unpack(theta, xp=np):
    """theta -> physical parameters (first 10 are log-params, c is sigmoid-bounded)."""
    return xp.concatenate([xp.exp(theta[:10]), xp.array([c_from_theta(theta[10], xp)])])


def components(theta, nu, nyquist):
    """(lowfreq, granulation1, granulation2, envelope, white) in ppm^2/uHz."""
    a0, b0, a1, b1, a2, b2, pg, numax, sig, white, c = unpack(np.asarray(theta))
    eta2 = np.sinc(nu / (2*nyquist))**2
    g0 = eta2 * XI * a0**2/b0 / (1 + (nu/b0)**c)
    g1 = eta2 * XI * a1**2/b1 / (1 + (nu/b1)**c)
    g2 = eta2 * XI * a2**2/b2 / (1 + (nu/b2)**c)
    env = eta2 * pg * np.exp(-(nu - numax)**2 / (2*sig**2))
    return g0, g1, g2, env, np.full_like(nu, white)


def model(theta, nu, nyquist):
    g0, g1, g2, env, white = components(theta, nu, nyquist)
    return g0 + g1 + g2 + env + white


# ---- spectral-window leakage (see module docstring, "Spectral window")
LEAK_GRID = (1e-3, 400)      # log grid of the signal (piecewise linear between nodes): lowest ν [μHz], points
LEAK_OUT = 300               # log grid of output frequencies; the leakage (smooth in ν) is interpolated from it
LEAK_MIN_RES = 20.0          # the main lobe |Δν| < LEAK_MIN_RES / T is left out of the kernel (it is the spectrum itself)
LEAK_W_GRID = 20000          # log grid in |Δν| for the cumulative integrals of W used by leak_kernel


def _signal(tp, x, xp):
    """Granulation components + envelope (no apodisation, no white noise) at x; tp = unpack(theta)."""
    a0, bb0, a1, bb1, a2, bb2, ppg, numax, ssig, wht, c = [tp[i] for i in range(11)]
    return (XI*a0**2/bb0/(1 + (x/bb0)**c) + XI*a1**2/bb1/(1 + (x/bb1)**c)
            + XI*a2**2/bb2/(1 + (x/bb2)**c) + ppg*xp.exp(-(x - numax)**2/(2*ssig**2)))


def _signal_ln(t, tp, x, lx, xc):
    """_signal for the likelihood (jax): the same sum written with the log-parameters t (tied, as in _nll), a Harvey
    term as XI exp(2 ln a - ln b) / (1 + u), u = (x/b)^c. xc = x^c for an exponent held fixed (_fit_aux): then
    u = xc exp(-c ln b) and no term needs a power or an exponential per bin; xc None (free c): u = exp(c (ln x -
    ln b)), lx = ln x."""
    c = tp[I_C]

    def harvey(ia, ib):
        u = xc*jnp.exp(-c*t[ib]) if xc is not None else jnp.exp(c*(lx - t[ib]))
        return XI*jnp.exp(2*t[ia] - t[ib]) / (1 + u)

    return (harvey(0, 1) + harvey(2, 3) + harvey(4, 5)
            + tp[6]*jnp.exp(-(x - tp[I_NUMAX])**2/(2*tp[I_SIG]**2)))


HP_MIN = 0.25                # high-pass filtered light curves: the fit starts where the filter's H² reaches this


def highpass_frame(nu, power, sigma_d):
    """A spectrum of a light curve filtered with soloist.lightcurves.highpass(sigma_d), for the fit: (power / H²,
    fmin) with H²(ν) = [1 - exp(-2π²σ²ν²)]² the filter's power transfer function and fmin [μHz] the frequency where
    H² = HP_MIN (1.08 μHz for σ = 2 d). Below fmin the division is by HP_MIN (the spectrum stays bounded; those
    bins are not fitted and their S/B means nothing). See the module docstring, "High-pass filtered light curves"."""
    from .lightcurves import highpass_transfer
    fmin = np.sqrt(-np.log(1 - np.sqrt(HP_MIN)) / (2*np.pi**2)) / (sigma_d * 86400e-6)
    return np.asarray(power, float) / np.maximum(highpass_transfer(nu, sigma_d), HP_MIN), float(fmin)


def leak_kernel(nu, window, df, nyquist, highpass=None):
    """(K, grid, nu_out): leaked power at nu_out = K @ signal(grid), interpolated to nu (log-spaced nu_out spanning
    nu; the leakage varies smoothly). The signal is taken piecewise linear between the log-grid nodes g_j (hat
    functions φ_j), and K_ij = ∫ ½[W(|ν_i - g|) + W(ν_i + g)] φ_j(g) dg is integrated exactly, with W the one-sided
    spectral window (soloist.lightcurves.window_spectrum: bin centres, values; ½W is the two-sided kernel)
    interpolated log-log, zero inside the main lobe |Δ| < LEAK_MIN_RES * df: on each linear piece the integrand is
    W(|d|) (A + B d), so the integral follows from the cumulative C0(D) = ∫_0^D W and C1(D) = ∫_0^D d W(d) dd.
    (Sampling W at the nodes instead, K_ij = ½[...] Δg_j, is not enough: W is sharply peaked within a few μHz
    while the nodes are ~6% of ν apart, so the leakage ripples with ν: the leaked envelope at νmax comes out
    0.02-0.18 of the envelope height instead of a smooth ~0.07, the granulation leakage ±50% above 10 μHz, and the
    envelope FWHM wiggles against νmax. The exact integral is within 1% of a brute-force convolution on a df/4 grid.)
    Without a window: a zero kernel on a one-point grid (no cost, no leakage).
    highpass (σ [d] of soloist.lightcurves.highpass; None: no filter): the window acts on the filtered signal, so
    what leaks is H²(g) signal(g); and the spectrum being fitted is the observed one divided by H²(ν)
    (highpass_frame), so K_ij is multiplied by H²(g_j) / max(H²(ν_i), HP_MIN)."""
    nu = np.asarray(nu, float)
    if window is None:
        return np.zeros((2, 1)), np.ones(1), np.array([0.0, 1e9])
    c, w = (np.asarray(x, float) for x in window)
    ok = np.isfinite(w) & (w > 0)
    lc, lw = np.log(c[ok]), np.log(w[ok])
    dd = np.geomspace(LEAK_MIN_RES * df, 2.5 * nyquist, LEAK_W_GRID)       # W = 0 below the main-lobe cut
    Wd = np.exp(np.interp(np.log(dd), lc, lw))
    step = np.diff(dd)
    C0 = np.concatenate([[0.0], np.cumsum(0.5 * (Wd[1:] + Wd[:-1]) * step)])
    C1 = np.concatenate([[0.0], np.cumsum(0.5 * (dd[1:] * Wd[1:] + dd[:-1] * Wd[:-1]) * step)])

    ddiff, dC0, dC1 = np.diff(dd), np.diff(C0), np.diff(C1)
    ld0, per_ln = np.log(dd[0]), (len(dd) - 1) / np.log(dd[-1] / dd[0])

    def cum(D):
        """(C0(D), C1(D)) by linear interpolation in dd (as np.interp, zero below dd[0]). dd is log-spaced, so the
        interval of D is computed and then moved by one where rounding put it next door -- the index
        np.searchsorted gives, without the search (the kernel takes 7 ms instead of 20, bit-identical)."""
        i = np.clip(((np.log(np.maximum(D, dd[0])) - ld0) * per_ln).astype(np.intp), 0, len(dd) - 2)
        i -= D < dd[i]
        np.clip(i, 0, len(dd) - 2, out=i)
        i += D >= dd[i + 1]
        np.clip(i, 0, len(dd) - 2, out=i)
        f = np.clip((D - dd[i]) / ddiff[i], 0.0, 1.0)
        below = D < dd[0]
        return np.where(below, 0.0, C0[i] + f * dC0[i]), np.where(below, 0.0, C1[i] + f * dC1[i])

    grid = np.geomspace(LEAK_GRID[0], nyquist, LEAK_GRID[1])
    out = np.geomspace(max(nu.min(), 1e-4), nu.max(), LEAK_OUT) if len(nu) > 1 else nu.copy()   # one ν: exact row
    x, a, b = out[:, None], grid[None, :-1], grid[None, 1:]
    L = b - a
    # the offsets the hat-function integrals need, looked up once per node: b of one piece is a of the next
    # (2 lookups of 300 x 400 instead of 8 of 300 x 399)
    xg = x - grid[None, :]
    p0, p1 = cum(np.abs(xg))
    s0, s1 = cum(x + grid[None, :])
    (pa0, pa1), (pb0, pb1) = (p0[:, :-1], p1[:, :-1]), (p0[:, 1:], p1[:, 1:])
    (sa0, sa1), (sb0, sb1) = (s0[:, :-1], s1[:, :-1]), (s0[:, 1:], s1[:, 1:])
    sgn = np.sign(xg)
    sga, sgb = sgn[:, :-1], sgn[:, 1:]
    K = np.zeros((len(out), len(grid)))
    for rising in (False, True):        # on [a, b]: φ = (g - a)/L for node b (rising), (b - g)/L for node a
        sg = 1.0 if rising else -1.0
        base = -a if rising else b
        # ½W(|x - g|): d = x - g runs over [x - b, x - a]; φ = (base + sg (x - d))/L = A + B d;
        # primitive of W(|d|)(A + B d) is sign(d) A C0(|d|) + B C1(|d|)
        A, B = (base + sg * x) / L, -sg / L
        t1 = (sga * A * pa0 + B * pa1) - (sgb * A * pb0 + B * pb1)
        # ½W(x + g): s = x + g runs over [x + a, x + b]; φ = (base + sg (s - x))/L
        A2, B2 = (base - sg * x) / L, sg / L
        t2 = A2 * (sb0 - sa0) + B2 * (sb1 - sa1)
        if rising:
            K[:, 1:] += 0.5 * (t1 + t2)
        else:
            K[:, :-1] += 0.5 * (t1 + t2)
    if highpass:
        from .lightcurves import highpass_transfer
        K *= highpass_transfer(grid, highpass)[None, :] / np.maximum(highpass_transfer(out, highpass), HP_MIN)[:, None]
    return K, grid, out


def leakage(theta, nu, nyquist, window, df, kernel=None, highpass=None):
    """Power leaked by the window to ν [ppm²/μHz] (zeros without a window). kernel: leak_kernel(nu, ...) already
    built for this ν (the per-star job builds it once for the output, the plot and the S/B). highpass: as
    leak_kernel (used when the kernel is built here)."""
    if window is None:
        return np.zeros(len(np.atleast_1d(nu)))
    nu = np.atleast_1d(np.asarray(nu, float))
    K, grid, out = kernel if kernel is not None else leak_kernel(nu, window, df, nyquist, highpass)
    return np.interp(nu, out, K @ _signal(unpack(np.asarray(theta)), grid, np))


def tie_knees(t, kf, xp=jnp):
    """kf = (fix, ln k1, e1, ln k2, e2, alias, fix_c, θ_c): with fix = 1 the knees follow νmax, ln b_i = ln k_i +
    e_i ln νmax (the fixed-knee model); with fix_c = 1 the exponent is held at the value whose sigmoid parameter is
    θ_c (--fix-c); otherwise theta is returned unchanged. In jax the tied parameters get zero gradient."""
    lb1, lb2 = kf[1] + kf[2]*t[I_NUMAX], kf[3] + kf[4]*t[I_NUMAX]
    if xp is np:
        t = np.array(t, float)
        if kf[0] > 0:
            t[I_B1], t[I_B2] = lb1, lb2
        if kf[6] > 0:
            t[I_C] = kf[7]
        return t
    t = t.at[I_B1].set(jnp.where(kf[0] > 0, lb1, t[I_B1])).at[I_B2].set(jnp.where(kf[0] > 0, lb2, t[I_B2]))
    return t.at[I_C].set(jnp.where(kf[6] > 0, kf[7], t[I_C]))


def _nll(t, nu, p, wts, aux, centers, w, kf):
    """Whittle (chi^2 2-dof) NLL + log-space Gaussian priors. wts = 1 for data, 0 for padding.
    centers = (ln numax0, ln sig0, ln c0, ln b1_0, ln b2_0); w = prior widths (numax, sig, c, b).
    aux: per-star constants from _fit_aux -- η²(ν), ln ν, ν^c; the leakage kernel with its signal grid and the
    linear interpolation from its output grid to ν; the reflected frequencies of --alias. They are fixed per star,
    so nothing of them is recomputed at an adam step; aux['leak'] / aux['refl'] None switch that term off
    statically (it is not traced). kf: knee tying (tie_knees); with tied knees the knee prior is off.
    Per likelihood + gradient (3,072 bins, window term, default model, one thread): 0.068 ms (0.50 ms without the
    per-star constants, the stored ν^c, the single division for ln S + P/S and the interpolation adjoint of
    _interp; the same values to rounding)."""
    t = tie_knees(t, kf)
    tp = unpack(t, jnp)
    c = tp[I_C]
    eta2, lnu, xc = aux['data']
    s = tp[9] + eta2*_signal_ln(t, tp, nu, lnu, xc)
    if aux['leak'] is not None:                             # spectral-window leakage
        lk, grid, lgrid, gridc, i0, frac, seg = aux['leak']
        leak = lk @ _signal_ln(t, tp, grid, lgrid, gridc)
        s = s + (_interp(leak, i0, frac, *seg) if seg is not None else leak[i0]*(1 - frac) + leak[i0 + 1]*frac)
    if aux['refl'] is not None:                             # super-Nyquist reflection (--alias)
        fr, lfr, frc, eta2_fr = aux['refl']
        s = s + eta2_fr*_signal_ln(t, tp, fr, lfr, frc)
    prior = (0.5*((t[I_NUMAX] - centers[0])/w[0])**2
             + 0.5*((t[I_SIG] - centers[1])/w[1])**2
             + (1 - kf[6])*0.5*((jnp.log(c) - centers[2])/w[2])**2
             + (1 - kf[0])*0.5*((t[I_B1] - centers[3])/w[3])**2
             + (1 - kf[0])*0.5*((t[I_B2] - centers[4])/w[3])**2)
    inv = 1 / s                                             # one division per bin for ln S + P/S and its gradient
    return jnp.sum(wts*(jnp.log(s) + p*inv)) + prior


@jax.custom_vjp
def _interp(leak, i0, frac, seg, seg_frac):
    """The leakage at the fitted bins, linearly interpolated from the kernel's output grid (bin in interval i0, at
    fraction frac of it). Its adjoint -- for each output node the sum of the bins' cotangents times their weights
    -- is by default a scatter-add over all bins (16 μs of a 104 μs gradient); here it is taken as sums over the
    table of _segments, the few consecutive bins of each interval (5 μs). Reverse mode only: the Hessian and the
    Newton steps use the plain expression (seg None in _nll)."""
    return leak[i0]*(1 - frac) + leak[i0 + 1]*frac


def _interp_fwd(leak, i0, frac, seg, seg_frac):
    return leak[i0]*(1 - frac) + leak[i0 + 1]*frac, (seg, seg_frac)


def _interp_bwd(res, ct):
    seg, seg_frac = res
    zero = jnp.zeros(1, ct.dtype)
    rows = jnp.concatenate([ct, zero])[seg]                 # cotangents of the bins of each interval
    hi = jnp.sum(rows*seg_frac, axis=1)                     # share of the interval's upper node
    return jnp.concatenate([jnp.sum(rows, axis=1) - hi, zero]) + jnp.concatenate([zero, hi]), None, None, None, None


_interp.defvjp(_interp_fwd, _interp_bwd)


def _segments(i0, frac, real, nseg):
    """For the adjoint of the leakage interpolation (_interp): (nseg, L) indices of the fitted bins that lie in
    each interval of the output grid (i0 = interval of each bin, real = not padding), filled up with len(i0) -- the
    index of a zero appended to the summed array -- and the bins' interpolation weights frac in the same layout.
    Each interval holds a run of consecutive bins, at most ~14 with the default rebinning; L is a multiple of 16 so
    that stars share the compiled likelihood. None (-> the default adjoint) where that table would be large (no
    rebinning) or the bins are not in order."""
    n = int(np.sum(real))
    if not (np.all(real[:n]) and np.all(np.diff(i0[:n]) >= 0)):
        return None
    count = np.bincount(i0[:n], minlength=nseg)
    width = int(np.ceil(max(count.max(), 1) / 16)) * 16
    if nseg * width > 4 * len(i0):
        return None
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    k = np.arange(width)
    seg = np.where(k[None, :] < count[:, None], start[:, None] + k[None, :], len(i0))
    return jnp.asarray(seg), jnp.asarray(np.concatenate([frac, [0.0]])[seg])


def _fit_aux(nu, wts, nyquist, leak=None, alias=False, c=None):
    """Per-star constants of the likelihood (_nll), a dict:
        data  (η²(ν), ln ν, ν^c)
        refl  (2ν_N - ν, its log, its c-th power, η² there), None without alias
        leak  (kernel, signal grid, its log, its c-th power, i0, frac, None), None without a window; the
              argument leak = (kernel, signal grid, output grid) from leak_kernel, (i0, frac) the linear
              interpolation from the output grid to ν (clamped at the ends, as jnp.interp); the last entry is the
              table for the reverse-mode adjoint of the interpolation, set in _adam_view
    c: the exponent if held fixed -- then the c-th powers are stored and no Harvey term needs an exponential per
    bin; None (free c): they are None."""
    nu = np.asarray(nu, float)
    power = (lambda x: jnp.asarray(x**c)) if c is not None else (lambda x: None)
    aux = dict(data=(jnp.asarray(np.sinc(nu / (2*nyquist))**2), jnp.asarray(np.log(nu)), power(nu)),
               refl=None, leak=None)
    if alias:
        fr = 2*nyquist - nu
        aux['refl'] = (jnp.asarray(fr), jnp.asarray(np.log(fr)), power(fr),
                       jnp.asarray(np.sinc(fr / (2*nyquist))**2))
    if leak is not None:
        lk, grid, nout = (np.asarray(x, float) for x in leak)
        i0 = np.clip(np.searchsorted(nout, nu, side='right') - 1, 0, len(nout) - 2)
        frac = np.clip((nu - nout[i0]) / (nout[i0 + 1] - nout[i0]), 0.0, 1.0)
        aux['leak'] = (jnp.asarray(lk), jnp.asarray(grid), jnp.asarray(np.log(grid)), power(grid),
                       jnp.asarray(i0), jnp.asarray(frac), None)
    return aux


def _adam_view(data, aux):
    """(nu, p, wts) and aux for the adam loop: cut to the shorter padding of ADAM_BUCKET (the padding is at the
    end, so this is a slice), with the table of _segments for the interpolation adjoint (_interp). The Hessian
    and the Newton steps keep the full arrays and the plain adjoint (forward mode)."""
    wts = np.asarray(data[2])
    n = int(np.sum(wts > 0))
    bucket = ADAM_BUCKET[0] if n > ADAM_BUCKET[1] else PAD_BUCKET
    m = min(int(np.ceil(n / bucket)) * bucket, len(wts))
    cut = lambda x: None if x is None else x[:m]
    view = dict(data=tuple(cut(x) for x in aux['data']),
                refl=None if aux['refl'] is None else tuple(cut(x) for x in aux['refl']), leak=None)
    if aux['leak'] is not None:
        lk, grid, lgrid, gridc, i0, frac, _ = aux['leak']
        seg = _segments(np.asarray(i0)[:m], np.asarray(frac)[:m], wts[:m] > 0, lk.shape[0] - 1)
        view['leak'] = (lk, grid, lgrid, gridc, i0[:m], frac[:m], seg)
    return tuple(x[:m] for x in data[:3]), view


def _project(t, bounds):
    """Hard bounds (projection after each step): ln νmax in [bounds[0], bounds[1]] (the fitted data range; up to
    2 ν_N with --alias), FWHM from max(FWHM_MIN_BINS bins, FWHM_MIN_FRAC νmax) up to νmax.
    Physical/instrumental limits, not measurements; fits that end on one are flagged numax_bound / sig_bound."""
    lnu = jnp.clip(t[I_NUMAX], bounds[0], bounds[1])
    lo = jnp.maximum(bounds[2], lnu + np.log(FWHM_MIN_FRAC) - LN_FWHM)
    return t.at[I_NUMAX].set(lnu).at[I_SIG].set(jnp.clip(t[I_SIG], lo, lnu - LN_FWHM))


@jax.jit
def _adam(theta, nu, p, wts, aux, centers, w, kf, lr, n_steps, bounds):
    """n_steps of adam inside one compiled loop, each step projected on the hard bounds (_project). Returns the
    best (pre-update) theta, its NLL, and whether any NLL was non-finite (divergence). n_steps is a traced loop
    bound, so both stages of the fit share one compiled program per spectrum length (a scan with a static length
    was compiled once per stage: ~0.25 s per length and worker; same steps, bit-identical result)."""
    opt = optax.adam(lr)

    def body(_, carry):
        th, state, best_t, best_v, bad = carry
        v, g = jax.value_and_grad(_nll)(th, nu, p, wts, aux, centers, w, kf)
        upd, state = opt.update(g, state, th)
        better = v < best_v                                   # False for NaN
        best_t = jnp.where(better, th, best_t)
        best_v = jnp.where(better, v, best_v)
        bad = bad | ~jnp.isfinite(v)
        return _project(optax.apply_updates(th, upd), bounds), state, best_t, best_v, bad

    theta = _project(theta, bounds)
    init = (theta, opt.init(theta), theta, jnp.asarray(jnp.inf, theta.dtype), jnp.asarray(False))
    _, _, best_t, best_v, bad = jax.lax.fori_loop(0, n_steps, body, init)
    return best_t, best_v, bad


@partial(jax.jit, static_argnames=('n_steps',))
def _newton(theta, nu, p, wts, aux, centers, w, kf, n_steps, max_step, bounds):
    """n_steps damped Newton steps from theta (the polish after adam): step = -V diag(1/(|e| + λ)) V^T g with
    (e, V) the eigen-decomposition of the Hessian (|e|: saddle-free, so a step never climbs along negative
    curvature), the largest log-parameter change capped at max_step (trust region: in nearly flat directions,
    e.g. P_g of a weak envelope, the quadratic model would jump onto the P_g -> 0 plateau), accepted only if the
    NLL drops (λ /3 on success, x4 on failure). Tied parameters have zero gradient and Hessian rows, so they do
    not move. The Hessian of the 11 log-parameters costs ~10 gradients; near the optimum the steps converge
    quadratically where adam needs thousands of steps for the last ~0.1 in NLL. Returns (theta, NLL)."""
    args = (nu, p, wts, aux, centers, w, kf)
    f = lambda t: _nll(t, *args)

    def body(carry, _):
        t, v, lam = carry
        g = jax.grad(f)(t)
        h = jax.hessian(f)(t)
        e, vec = jnp.linalg.eigh(0.5 * (h + h.T))
        step = -vec @ ((vec.T @ g) / (jnp.abs(e) + lam))
        step = step * jnp.minimum(1.0, max_step / (jnp.max(jnp.abs(step)) + 1e-300))
        tn = _project(t + step, bounds)
        vn = f(tn)
        ok = jnp.isfinite(vn) & (vn < v)
        return (jnp.where(ok, tn, t), jnp.where(ok, vn, v), jnp.where(ok, jnp.maximum(lam / 3, 1e-8), lam * 4)), None

    (t, v, _), _ = jax.lax.scan(body, (theta, f(theta), jnp.asarray(1.0, theta.dtype)), None, length=n_steps)
    return t, v


_hessian = jax.jit(jax.hessian(_nll))
_nll_jit = jax.jit(_nll)


def _rebin(nu, p, frac):
    """Average neighbouring bins in groups no wider than frac * ν (log-spaced edges);
    returns mean ν, mean power and the number of bins m of each group."""
    edges = np.geomspace(nu[0], nu[-1] * (1 + 1e-12), int(np.ceil(np.log(nu[-1] / nu[0]) / np.log1p(frac))) + 1)
    g = np.searchsorted(edges, nu, side='right')
    _, start, m = np.unique(g, return_index=True, return_counts=True)
    return np.add.reduceat(nu, start) / m, np.add.reduceat(p, start) / m, m.astype(float)


def _pad(x, n, value):
    return np.concatenate([x, np.full(n - len(x), value, dtype=float)])


def fit_star(nu, power, nyquist, numax_guess, steps=ADAM_STEPS, learning_rate=2e-2,
             fmin=FIT_FMIN, numax_prior=NUMAX_PRIOR, sig_prior=SIG_PRIOR,
             c_prior=C_PRIOR, b_prior=B_PRIOR, bin_frac=BIN_FRAC, window=None, fix_knees=True, knees=KNEES,
             alias=False, fix_c=FIX_C, newton_steps=NEWTON_STEPS, max_step=NEWTON_MAX_STEP, highpass=None,
             numax_range=None):
    """MAP background fit by gradient descent in jax (optax.adam on the
    log-parameters -- the chi^2-2dof NLL is smooth, so gradients beat
    simplex methods here); returns theta (log-params), its 1-sigma errors and the NLL.

    Priors: by default none on νmax and σ_env (numax_guess is the start point only) and hard
    bounds instead (fit_bounds, _project). Optional Gaussian priors in log space: ln numax about the guess
    (numax_prior), ln sig_env about 0.66 numax^0.88 / 2.355 (sig_prior); with --free-c ln c about ln 4 (c_prior), with
    --free-knees ln b1, ln b2 about the Kallinger knee scalings (b_prior; it picks the right one of two nearly equal
    solutions near numax ~ 30).

    highpass (σ [d]): the light curve was filtered with soloist.lightcurves.highpass. Then `power` must be the
    spectrum already divided by the filter's transfer function and fmin its lower limit (both from highpass_frame);
    here it only changes the leakage kernel (leak_kernel).

    Speed: the likelihood, the adam loop (one compiled jax loop) and the Hessian are compiled once per
    process and length bucket (the fitted spectrum is padded with zero-weight bins to a
    multiple of 1024; PAD_BUCKET, ADAM_BUCKET). With bin_frac > 0 the spectrum is averaged over neighbouring bins up to
    a width of bin_frac * ν (native resolution where that is narrower than a bin); a mean of m
    bins is χ² with 2m dof, so the NLL term is m (ln S + P̄/S) -- exact where S is constant
    across the merged bins, and the background varies on scales ≫ 0.2% of ν. That cuts a
    Kepler spectrum from ~32k to ~5k bins. bin_frac=0 fits every bin.
    What keeps it fast: per-star constants (η², ln ν, ν^c for a fixed c, the leakage interpolation weights)
    precomputed (_fit_aux), Harvey terms in log form (_signal_ln), one division per bin for ln S + P/S, the
    interpolation adjoint as sums over a table (_interp), the adam loop on a shorter padding (_adam_view), the
    --alias term not traced when off, leak_kernel built once per star with a computed index instead of a search,
    one figure per process with raw spectra drawn as min/max per bin, one thread per worker
    (batch.single_thread_env). Likelihood + gradient 0.068 ms (3,072 bins), fit 0.37 s, leak_kernel 7 ms, plot
    0.10 s; one star in a single process 0.51 s, 0.60 s per star per worker (median) with 8 workers on a shared
    machine. What is left is ~40% the two products with the 300 x 400 leakage kernel per step (XLA's matrix-vector
    product, 0.11 ns per multiply-add on one thread). Tried and not adopted: the kernel in single precision
    (another 8% per star; νmax moves by 2e-6 in the median and one flagged star of 299 changed its minimum), a
    hand-written gradient (no faster than jax's with the adjoint above), the products as two-row matrix products
    (faster only because XLA then used a second thread)."""
    theta, centers, data = _setup(nu, power, nyquist, numax_guess, fmin, bin_frac)
    nfit = np.asarray(data[0])[np.asarray(data[2]) > 0]
    df = float(np.median(np.diff(nu[:200])))
    leak = leak_kernel(nfit, window, df, nyquist, highpass) if window is not None else None
    bounds = fit_bounds(np.asarray(nu)[np.asarray(nu) > fmin], nyquist, df, alias)
    if numax_range:                                     # νmax kept within this fraction of the start value
        b = np.array(bounds, float)
        b[0] = max(b[0], np.log(numax_guess * (1 - numax_range)))
        b[1] = min(b[1], np.log(numax_guess * (1 + numax_range)))
        bounds = jnp.asarray(b)
    return fit_star_body(theta, centers, data, steps, learning_rate, numax_prior, sig_prior,
                         c_prior, b_prior, leak=leak, knees=knees if fix_knees else None, alias=alias, fix_c=fix_c,
                         newton_steps=newton_steps, max_step=max_step, bounds=bounds)


def fit_bounds(nu_fit, nyquist, df, alias=False):
    """Hard bounds of _project: (ln νmax_lo, ln νmax_hi, ln σ_env_lo) -- νmax within the fitted frequencies (up to
    2 ν_N with --alias, where the envelope may sit above Nyquist), FWHM at least FWHM_MIN_BINS bins."""
    hi = 2*nyquist if alias else float(np.max(nu_fit))
    return jnp.asarray([np.log(np.min(nu_fit)), np.log(hi), np.log(FWHM_MIN_BINS*df) - LN_FWHM])


def _setup(nu, power, nyquist, numax_guess, fmin=FIT_FMIN, bin_frac=BIN_FRAC):
    """Start point (Kallinger et al. 2014 scalings, log-params), prior centres and the padded,
    rebinned spectrum (nu, p, weights, nyquist) for fit_star."""
    sel = nu > fmin
    nu_s, p_s = np.asarray(nu[sel], float), np.asarray(power[sel], float)

    # Kallinger et al. (2014) scalings for the start point
    a_gran = 3382.0 * numax_guess**-0.609
    b1 = 0.317 * numax_guess**0.970
    b2 = 0.948 * numax_guess**0.992
    sig = 0.66 * numax_guess**0.88 / 2.355
    white = float(np.median(power[nu > 0.9*nyquist]))
    near = np.abs(nu_s - numax_guess) < 2*sig
    pg = max(float(np.median(p_s[near])) - white,
             0.1*white) if near.any() else white
    # low-frequency component: knee a decade below b1, amplitude set so its
    # plateau matches the excess power at the lowest fitted frequencies
    b0 = 0.1*b1
    low = nu_s < 3*b0
    p_low = float(np.median(p_s[low])) if low.sum() > 3 else \
        float(np.median(p_s[:20]))
    p_low = max(p_low - 2*XI*a_gran**2/b1, 0.1*p_low)
    a0 = np.sqrt(p_low*b0/XI)

    theta = jnp.concatenate([jnp.log(jnp.array([a0, b0, a_gran, b1, a_gran, b2, pg,
                                                numax_guess, sig, white])),
                             jnp.array([theta_from_c(4.0)])])
    centers = jnp.array([np.log(numax_guess), np.log(sig), np.log(4.0), np.log(b1), np.log(b2)])

    if bin_frac and bin_frac > 0:
        nu_b, p_b, m_b = _rebin(nu_s, p_s, bin_frac)
    else:
        nu_b, p_b, m_b = nu_s, p_s, np.ones(len(nu_s))
    n = len(nu_b)
    n_pad = int(np.ceil(n / PAD_BUCKET)) * PAD_BUCKET               # length bucket
    data = (jnp.asarray(_pad(nu_b, n_pad, nu_b[-1])), jnp.asarray(_pad(p_b, n_pad, 0.0)),
            jnp.asarray(_pad(m_b, n_pad, 0.0)), jnp.asarray(float(nyquist)))
    return theta, centers, data


def fit_star_body(theta, centers, data, steps, learning_rate, numax_prior, sig_prior, c_prior, b_prior,
                  leak=None, knees=None, alias=False, fix_c=None, newton_steps=0, max_step=NEWTON_MAX_STEP,
                  bounds=None):
    """The two-stage adam (+ Newton polish) run and the Hessian errors of fit_star (see there). leak = (kernel,
    signal grid, output grid) of the spectral-window term (leak_kernel, for the fitted bins); None: no leakage.
    knees = (k1, e1, k2, e2): tie b1, b2 to νmax (fixed-knee model; 9 free parameters); None: free knees.
    newton_steps > 0 (option, not the default): each stage ends with damped Newton steps (_newton; stage 1 gets 3/5
    of them) and stage 1 runs max(steps // 3, 300) adam steps; newton_steps = 0 (default) is the adam-only fit, stage 1
    max(steps // 3, 500) steps. Test (1,200 Kepler red giants, --steps 500 --newton 25 against the default):
    0.20 s per star, identical for 97%, but 18 stars worse by ΔNLL > 1 (up to 2,440; numax_off stars whose basin
    depends on the long adam path -- still 12 of 37 with --steps 2000), so it is not the default."""
    nu_f, p_f, wts, ny = data
    if bounds is None:                                  # no hard bounds
        bounds = jnp.asarray([-np.inf, np.inf, -np.inf])
    aux = _fit_aux(nu_f, wts, float(ny), leak, alias, fix_c)
    adam_data, adam_aux = _adam_view((nu_f, p_f, wts), aux)
    kn = [1.0, np.log(knees[0]), knees[1], np.log(knees[2]), knees[3]] if knees is not None else [0.0] * 5
    kc = [1.0, float(theta_from_c(fix_c))] if fix_c is not None else [0.0, 0.0]
    kf = jnp.asarray(kn + [float(alias)] + kc)

    def run(theta, w, n_steps, n_newton):
        """adam from theta, keeping the best point; on divergence (a non-finite NLL) restart
        from the best point with a 3x smaller learning rate (at most twice); then n_newton Newton steps."""
        w = jnp.asarray(w, float)
        best_t, best_v = theta, np.inf
        for attempt in range(3):
            t, v, bad = _adam(theta, *adam_data, adam_aux, centers, w, kf,
                              jnp.asarray(learning_rate / 3**attempt), n_steps, bounds)
            if float(v) < best_v:
                best_t, best_v = t, float(v)
            if not bool(bad):
                break
            theta = best_t
        if n_newton and np.isfinite(best_v):
            best_t, _ = _newton(best_t, nu_f, p_f, wts, aux, centers, w, kf, n_newton,
                                jnp.asarray(max_step, float), bounds)
        return best_t

    # stage 1: numax pinned near the start (catalogue) value, σ_env near the scaling -> a robust background
    # solution (a start-up device; these widths do not enter the final fit);
    # stage 2: release with the requested priors (by default none on νmax and σ_env)
    w_final = jnp.asarray((numax_prior, sig_prior, c_prior, b_prior), float)
    n1 = max(steps // 3, 300 if newton_steps else 500)
    theta = run(theta, (0.02, 0.1, 0.02, b_prior), n1, round(0.6 * newton_steps))
    best_theta = run(theta, w_final, steps, newton_steps)
    best_value = float(_nll_jit(best_theta, nu_f, p_f, wts, aux, centers, w_final, kf))

    # 1-sigma errors on the log-parameters from the Hessian at the optimum (over the free parameters; tied
    # knees get σ(ln b_i) = e_i σ(ln νmax))
    hess = np.asarray(_hessian(best_theta, nu_f, p_f, wts, aux, centers, w_final, kf))
    tied = ([I_B1, I_B2] if knees is not None else []) + ([I_C] if fix_c is not None else [])
    free = [i for i in range(len(best_theta)) if i not in tied]
    err = np.full(len(best_theta), np.nan)
    try:
        err[free] = np.sqrt(np.abs(np.diag(np.linalg.inv(hess[np.ix_(free, free)]))))
    except np.linalg.LinAlgError:
        pass
    if knees is not None:
        err[I_B1], err[I_B2] = knees[1] * err[I_NUMAX], knees[3] * err[I_NUMAX]
    if fix_c is not None:
        err[I_C] = 0.0
    return tie_knees(np.asarray(best_theta), np.asarray(kf), np), err, best_value


def smooth(nu, p, width_uhz):
    n = max(int(round(width_uhz / np.median(np.diff(nu)))), 1)
    kernel = np.ones(n) / n
    return np.convolve(p, kernel, mode='same')


PLOT_DPI = 180
PLOT_BINS = 2000     # diagnostic plot: the raw spectra are drawn as the min and max in this many bins of the x axis
_PLOT = {}           # the diagnostic figure of this process and its artists, reused from star to star


def _minmax(x, y, lo, hi, n, log=False):
    """(x, y) of a densely sampled line reduced for drawing: x (ascending) is cut into n equal bins between lo and
    hi (equal in ln x if log) and each bin with several points is replaced by two, (its first x, lowest y) and
    (its last x, highest y). With bins narrower than a pixel the drawn line covers the same pixels. Returned
    unchanged where that would not save points."""
    t, a, b = (np.log(x), np.log(lo), np.log(hi)) if log else (x, lo, hi)
    k = np.floor((t - a) * (n / (b - a)))
    start = np.flatnonzero(np.concatenate([[True], k[1:] != k[:-1]]))
    if 2 * len(start) >= len(x):
        return x, y
    last = np.concatenate([start[1:], [len(x)]]) - 1
    xs = np.column_stack([x[start], x[last]]).ravel()
    ys = np.column_stack([np.minimum.reduceat(y, start), np.maximum.reduceat(y, start)]).ravel()
    keep = np.column_stack([np.ones(len(start), bool), last > start]).ravel()      # a lone point once
    return xs[keep], ys[keep]


def _plot_figure():
    """The diagnostic figure (two panels) with its lines, built once per process: updating the lines of an
    existing figure skips the axes, tick, legend and layout set-up of a new one (0.28 -> 0.10 s per plot together
    with _minmax)."""
    fig = _PLOT.get('fig')
    if fig is not None and plt.fignum_exists(fig.number):
        return _PLOT
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=[8, 7], dpi=PLOT_DPI)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.96, bottom=0.068, hspace=0.235)
    line = {}
    line['raw'], = ax1.loglog([], [], color='0.8', lw=0.5)
    for key, fmt, lw, label in (('smooth', 'k-', 0.8, 'PSD (1 $\\mu$Hz smooth)'), ('g0', 'C1:', 1, 'low-freq'),
                                ('g1', 'C0--', 1, 'granulation 1'), ('g2', 'C0-.', 1, 'granulation 2'),
                                ('env', 'C2--', 1, 'envelope'), ('white', 'C7:', 1, 'white'),
                                ('leak', 'C4:', 1, 'window leakage'), ('total', 'C3-', 1.2, 'total')):
        line[key], = ax1.loglog([], [], fmt, lw=lw, label=label)
    line['numax'] = ax1.axvline(1.0, color='C2', lw=0.8, alpha=0.6)
    ax1.set_ylabel('PSD [ppm$^2/\\mu$Hz]')
    line['snr'], = ax2.plot([], [], color='0.8', lw=0.5)
    line['snr_smooth'], = ax2.plot([], [], color='k', lw=0.8)
    line['snr_env'], = ax2.plot([], [], 'C2--', lw=1)
    ax2.axhline(1, color='C3', lw=0.8)
    ax2.set_xlabel('frequency [$\\mu$Hz]')
    ax2.set_ylabel('S/B')
    ax2.set_title('background-normalized spectrum (envelope window)')
    _PLOT.clear()
    _PLOT.update(fig=fig, ax1=ax1, ax2=ax2, line=line, legend=None)
    return _PLOT


def diagnostic_plot(star, nu, power, theta, nyquist, outpath, fmin=FIT_FMIN, window=None, df=None, leak=None):
    """PSD with the model components, and the S/B around νmax. leak: the leaked power at nu, if already computed.
    Drawn into one figure per process (_plot_figure) with fixed margins; the raw spectra as min/max per bin
    (_minmax), the smooth curves on ~3000 log-spaced points."""
    g0, g1, g2, env, white = components(theta, nu, nyquist)
    if leak is None:
        leak = leakage(theta, nu, nyquist, window, df if df else float(np.median(np.diff(nu[:200]))))
    total = g0 + g1 + g2 + env + white + leak
    background = g0 + g1 + g2 + white + leak
    numax_fit = np.exp(theta[I_NUMAX])
    plot = _plot_figure()
    fig, ax1, ax2, line = plot['fig'], plot['ax1'], plot['ax2'], plot['line']

    k = np.unique(np.geomspace(1, len(nu), 3000).astype(int) - 1)
    line['raw'].set_data(*_minmax(nu, power, nu[0], nu[-1], PLOT_BINS, log=True))
    for key, y in (('smooth', smooth(nu, power, 1.0)), ('g0', g0), ('g1', g1), ('g2', g2), ('env', env),
                   ('white', white), ('total', total)):
        line[key].set_data(nu[k], y[k])
    has_leak = bool(leak.any())
    kl = k[leak[k] > 0]
    line['leak'].set_data(nu[kl], leak[kl])
    line['leak'].set_visible(has_leak)
    line['numax'].set_xdata([numax_fit, numax_fit])
    if plot['legend'] != has_leak:                      # the legend changes only with the leakage entry
        keys = [key for key in ('smooth', 'g0', 'g1', 'g2', 'env', 'white', 'leak', 'total') if key != 'leak' or has_leak]
        ax1.legend(handles=[line[key] for key in keys], fontsize=8, ncol=2, loc='upper right')   # the empty corner
        plot['legend'] = has_leak
    ax1.relim(visible_only=True)
    ax1.autoscale_view(scalex=True, scaley=False)
    ax1.set_ylim(np.median(power[nu > 0.9*nyquist])*0.3, np.max(power)*2)
    ax1.set_title(f'{star}: background fit '
                  f'($\\nu_{{max}}$={numax_fit:.1f} $\\mu$Hz)')

    snr = power / background
    lo, hi = max(numax_fit - 6*np.exp(theta[I_SIG]), fmin), numax_fit + 6*np.exp(theta[I_SIG])
    w = (nu >= lo) & (nu <= hi)                         # only the shown range is drawn (smoothing on the full array)
    line['snr'].set_data(*_minmax(nu[w], snr[w], lo, hi, PLOT_BINS))
    line['snr_smooth'].set_data(nu[w], smooth(nu, snr, 0.5)[w])
    line['snr_env'].set_data(nu[w], (1 + env/background)[w])
    ax2.relim()
    ax2.autoscale_view()
    ax2.set_xlim(lo, hi)

    if str(outpath).lower().endswith('.png'):           # RGB PNG straight from the canvas (no alpha channel to encode)
        from PIL import Image
        fig.canvas.draw()
        Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).save(outpath, format='png',
                                                                            dpi=(PLOT_DPI, PLOT_DPI))
    else:
        fig.savefig(outpath, dpi=PLOT_DPI)


def _load_ps(path):
    """A --ps-dir spectrum: (nu, power, attrs) with non-finite / non-positive-frequency bins dropped; attrs is the
    file's metadata (soloist.lightcurves.write_psd), e.g. highpass_sigma_d."""
    d = pd.read_parquet(path)
    nu, power = d['freq_uHz'].to_numpy(), d['psd'].to_numpy()
    m = np.isfinite(power) & (nu > 0)
    return nu[m], power[m], dict(d.attrs or {})


def _fit_one(job):
    """Worker: fit one star and write its outputs. job = dict(star, source, numax_guess,
    numax_prior, spec_path, plot_path, spec_cols, opt); source is ('ps', path) or
    ('arrays', nu, power, nyquist). Returns (row or None, message)."""
    import time
    star, opt = job['star'], job['opt']
    t0 = time.time()
    try:
        hp, fmin = job.get('highpass'), opt['fmin']
        if opt.get('fmin_frac'):                        # lower edge as a fraction of the νmax guess
            fmin = max(fmin, opt['fmin_frac'] * job['numax_guess'])
        if job['source'][0] == 'ps':
            nu, power, attrs = _load_ps(job['source'][1])
            nyquist = NYQUIST if abs(nu[-1] / NYQUIST - 1) < 0.01 else float(nu[-1])
            if hp == 'auto':                            # the filter the spectrum's light curve went through
                hp = attrs.get('highpass_sigma_d')
        else:
            _, nu, power, nyquist = job['source']
        hp = float(hp) if hp not in (None, 'auto') and float(hp) > 0 else None
        if hp:                                          # from here on: the spectrum divided by the filter's H²
            power, f_hp = highpass_frame(nu, power, hp)
            fmin = max(fmin, f_hp)
        numax_guess, numax_prior = job['numax_guess'], job['numax_prior']
        fit = opt.get('fit', fit_star)                  # a caller may pass its own fit function
        window = job.get('window')
        wkw = {'window': window} if window is not None else {}
        if hp:
            wkw['highpass'] = hp
        theta, theta_err, nll_value = fit(nu, power, nyquist, numax_guess, steps=opt['steps'],
                                          fmin=fmin, numax_prior=numax_prior,
                                          sig_prior=opt['sig_prior'], b_prior=opt.get('b_prior', B_PRIOR),
                                          bin_frac=opt['bin_frac'], **wkw, **opt.get('fit_kw', {}))
        g0, g1, g2, env, white = components(theta, nu, nyquist)
        df = float(np.median(np.diff(nu[:200])))
        kernel = leak_kernel(nu, window, df, nyquist, hp) if window is not None else None   # once per star
        leak = leakage(theta, nu, nyquist, window, df, kernel)  # zeros without a window
        background = g0 + g1 + g2 + white + leak                # leaked power is noise at ν
        cols = {'freq_uHz': nu, 'psd': power, 'background': background, 'snr': power / background}
        pd.DataFrame({k: cols[k] for k in job['spec_cols']}).to_parquet(job['spec_path'], compression='zstd')
        if job['plot_path']:
            diagnostic_plot(star, nu, power, theta, nyquist, job['plot_path'], fmin=fmin, window=window, df=df,
                            leak=leak)

        phys = unpack(theta)
        # delta method: log-params -> v*e; sigmoid-bounded c -> dc/dtheta * e
        dphys = np.r_[phys[:10], (C_HI - C_LO) * (phys[10] - C_LO) / (C_HI - C_LO)
                      * (1 - (phys[10] - C_LO) / (C_HI - C_LO))]
        row = {'star': star, **dict(zip(NAMES, phys)),
               **{f'e_{n}': d*e for n, d, e in zip(NAMES, dphys, theta_err)},
               'nyquist': nyquist, 'nll': nll_value,
               'numax_catalog': numax_guess, 'numax_prior': numax_prior}
        if hp:
            row['highpass_d'] = hp
        leak_numax = float(leakage(theta, np.array([row['numax']]), nyquist, window, df, highpass=hp)[0])
        bg_at_numax = (sum(x[0] for x in components(theta, np.array([row['numax']]), nyquist)[:3]) + row['white']
                       + leak_numax)
        row['window'] = window is not None
        row['leak_numax'] = leak_numax / bg_at_numax            # fraction of the background at νmax that is leakage
        row['hbr'] = float(np.sinc(row['numax'] / (2*nyquist))**2 * row['Pg'] / bg_at_numax)
        flags = []
        e_lnpg = theta_err[6]                                   # σ(ln P_g); P_g / σ(P_g) = 1 / σ(ln P_g)
        if row['hbr'] < NO_ENV_HBR or not (np.isfinite(e_lnpg) and e_lnpg < 1 / NO_ENV_SNR):
            flags.append('no_env')
        lo_nu, hi_nu, lo_sig = np.asarray(fit_bounds(nu[nu > fmin], nyquist, df,
                                                     opt.get('fit_kw', {}).get('alias', False)))
        nr = opt.get('fit_kw', {}).get('numax_range')
        if nr:                                                  # the range around the guess (fit_star)
            lo_nu, hi_nu = max(lo_nu, np.log(numax_guess * (1 - nr))), min(hi_nu, np.log(numax_guess * (1 + nr)))
        if min(theta[I_NUMAX] - lo_nu, hi_nu - theta[I_NUMAX]) < 1e-3:
            flags.append('numax_bound')
        lo_sig = max(lo_sig, theta[I_NUMAX] + np.log(FWHM_MIN_FRAC) - LN_FWHM)
        if min(theta[I_SIG] - lo_sig, theta[I_NUMAX] - LN_FWHM - theta[I_SIG]) < 1e-3:
            flags.append('sig_bound')
        if abs(row['numax']/numax_guess - 1) > NUMAX_OFF:
            flags.append('numax_off')
        if row['c'] > C_HI - 0.05 or row['c'] < C_LO + 0.05:
            flags.append('c_bound')
        if row['a2'] < GRAN_COLLAPSE * row['a1']:
            flags.append('gran_collapse')
        if SHORT_LC * df > row['b1']:
            flags.append('short_lc')
        row['flag'] = ';'.join(flags)
        return row, (f'{star}: numax {row["numax"]:.2f} (guess {numax_guess:.2f}), '
                     f'white {row["white"]:.3f}, b0/b1/b2 {row["b0"]:.2f}/{row["b1"]:.2f}/{row["b2"]:.2f} uHz, '
                     f'sig_env {row["sig_env"]:.2f} uHz, c {row["c"]:.2f} {row["flag"]}  '
                     f'[{time.time() - t0:.1f} s]')
    except Exception as e:
        plt.close('all')
        return None, f'{star}: FAILED {e!r}'


def _ps_jobs(args, opt):
    """Jobs for --ps-dir mode: spectra <ps-dir>/<star>.psd.parquet, νmax guesses from --numax-csv."""
    from pathlib import Path
    from .batch import star_name, stars_in
    ps_dir = Path(args.ps_dir)
    stars = stars_in(ps_dir, '.psd.parquet') if args.all else [star_name(s) for s in args.stars]
    guess = pd.read_csv(args.numax_csv)
    guess['star'] = guess['star' if 'star' in guess.columns else 'KIC'].map(star_name)
    guess = guess.set_index('star')
    has_prior = 'numax_prior' in guess.columns
    plot_dir = Path(args.plot_dir) if args.plot_dir else None
    windows = load_windows(args.window_file) if getattr(args, 'window_file', None) else {}
    jobs, skipped = [], []
    for star in stars:
        spec_path = Path(args.bg_out) / f'{star}.bg.parquet'
        if args.skip_done and spec_path.exists():
            continue
        f = ps_dir / f'{star}.psd.parquet'
        g = guess['numax'].get(star, np.nan)
        if not f.exists() or not np.isfinite(g):
            skipped.append((star, 'no spectrum' if not f.exists() else 'no numax guess'))
            continue
        mode = str(args.numax_prior).lower()
        if mode == 'csv':
            prior = float(guess['numax_prior'].get(star, 0.1)) if has_prior else 0.1
        else:
            prior = _prior_width(mode)
        jobs.append(dict(star=star, source=('ps', str(f)), numax_guess=float(g), numax_prior=prior,
                         spec_path=str(spec_path), plot_path=str(plot_dir / f'{star}.png') if plot_dir else None,
                         spec_cols=args.columns.split(','), opt=opt, window=windows.get(star),
                         highpass=_highpass_arg(getattr(args, 'highpass', 'auto'))))
    return jobs, skipped


def _highpass_arg(v):
    """--highpass value: 'auto' (from the spectrum file) or σ in days (0: none)."""
    return 'auto' if str(v).lower() == 'auto' else float(v)


def _prior_width(mode):
    """--numax-prior value -> width ('none' -> inf)."""
    return np.inf if mode in ('none', 'inf') else float(mode)


def load_windows(path):
    """{star: (bin centres, W)} from a window file (see --window-file)."""
    from .lightcurves import WINDOW_EDGES
    centres = np.sqrt(WINDOW_EDGES[1:] * WINDOW_EDGES[:-1])
    d = pd.read_parquet(path).set_index('star')
    return {s: (centres, row.to_numpy(float)) for s, row in d.iterrows()}


def _overview_jobs(args, stars, overview, opt):
    jobs, skipped = [], []
    names_all = set(overview['star'])
    for star in stars:
        if star not in names_all:
            skipped.append((star, 'not in the overview files'))
            continue
        try:
            nu, power, nyquist, numax_guess = load_psd(star, overview)
        except Exception as e:
            skipped.append((star, repr(e)))
            continue
        jobs.append(dict(star=star, source=('arrays', nu, power, nyquist), numax_guess=numax_guess,
                         numax_prior=_prior_width(str(args.numax_prior).lower()),
                         spec_path=os.path.join(args.outdir, f'{star}_snr.parquet'),
                         plot_path=os.path.join(args.plot_dir or args.outdir, f'{star}_bgfit.png'),
                         spec_cols=['freq_uHz', 'psd', 'background', 'snr'], opt=opt))
    return jobs, skipped


def make_parser(description=__doc__):
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stars', nargs='*', help='star names, e.g. KIC2017541 (with --ps-dir a bare KIC number also works)')
    parser.add_argument('--all', action='store_true', help='all stars in the overview files (sorted by dnu), '
                        'or with --ps-dir every spectrum in that folder')
    parser.add_argument('--batch', type=int, nargs='+', default=None,
                        help='restrict --all to these batches, e.g. --batch 2 (default: all batches)')
    parser.add_argument('--fmin', type=float, default=FIT_FMIN,
                        help=f'lower edge of the fitted frequency range [uHz] (default {FIT_FMIN})')
    parser.add_argument('--steps', type=int, default=ADAM_STEPS,
                        help=f'adam steps of stage 2 (default {ADAM_STEPS})')
    parser.add_argument('--newton', type=int, default=NEWTON_STEPS,
                        help=f'damped Newton steps after adam in each stage (default {NEWTON_STEPS}: adam only). '
                             'Tested as a speed-up with --steps 500 --newton 25: 5x faster, identical for '
                             '97%% of stars, but some numax_off stars end in a worse minimum (see _newton)')
    parser.add_argument('--bin-frac', type=float, default=BIN_FRAC,
                        help=f'fit a spectrum rebinned to at most this fraction of ν per bin (default {BIN_FRAC}; 0 = every bin)')
    parser.add_argument('--numax-prior', default='none',
                        help='Gaussian prior on ln(numax) about the guess: none (default; the guess is only the start '
                             'point), a width (e.g. 0.1), or csv (the per-star numax_prior column of --numax-csv, '
                             '0.1 where missing)')
    parser.add_argument('--sig-prior', type=float, default=SIG_PRIOR,
                        help='width of the ln(sig_env) prior about 0.66 numax^0.88/2.355 (default inf: none)')
    parser.add_argument('--b-prior', type=float, default=B_PRIOR,
                        help=f'width of the ln(b1), ln(b2) priors about the Kallinger knee scalings (default {B_PRIOR})')
    parser.add_argument('--free-knees', action='store_true',
                        help='fit the knees b1, b2 (with the --b-prior about the Kallinger scalings) instead of the '
                             'default fixed-knee model b_i = k_i numax^e_i (--knees)')
    parser.add_argument('--fix-knees', action='store_true', help='the default; kept for old commands')
    parser.add_argument('--free-c', action='store_true',
                        help=f'fit the shared Harvey exponent c (prior about 4, width C_PRIOR) instead of holding it at {FIX_C:g}')
    parser.add_argument('--fix-c', type=float, nargs='?', const=FIX_C, default=FIX_C,
                        help=f'hold c at this value (default {FIX_C:g})')
    parser.add_argument('--alias', action='store_true',
                        help='add the signal reflected across the Nyquist frequency, η²(2ν_N-ν) S_sig(2ν_N-ν) (test)')
    parser.add_argument('--knees', default=','.join(map(str, KNEES)),
                        help='k1,e1,k2,e2 for --fix-knees (default Kallinger et al. 2014: %(default)s)')
    parser.add_argument('--outdir', default=OUTDIR, help='overview mode: output folder (default psd_bg/)')
    parser.add_argument('--ps-dir', default=None,
                        help='read spectra <ps-dir>/KIC<id>.psd.parquet (freq_uHz, psd) instead of the overview/PDS')
    parser.add_argument('--numax-csv', default=None,
                        help='--ps-dir: νmax guesses, columns KIC (or star), numax[, numax_prior]')
    parser.add_argument('--bg-out', default=None,
                        help='--ps-dir: write <star>.bg.parquet and background_fits.csv here')
    parser.add_argument('--plot-dir', default=None, help='write the diagnostic plots here (--ps-dir: <star>.png)')
    parser.add_argument('--columns', default='freq_uHz,snr',
                        help='--ps-dir: columns of <star>.bg.parquet, from freq_uHz,psd,background,snr '
                             '(default freq_uHz,snr: the psd is in --ps-dir, the background follows from '
                             'background_fits.csv)')
    parser.add_argument('--skip-done', action='store_true', help='--ps-dir: skip stars whose output exists')
    parser.add_argument('--window-file', default=None,
                        help='--ps-dir: spectral windows (parquet: star + one column per log bin of '
                             'soloist.lightcurves.WINDOW_EDGES, from window_spectrum); stars in it get the '
                             'leakage term, the others are fitted without it')
    parser.add_argument('--highpass', default='auto',
                        help='--ps-dir: σ [d] of the Gaussian high-pass the light curves were filtered with '
                             '(soloist.lightcurves.highpass); the model is multiplied by its transfer function and '
                             'the fit starts where that reaches 0.25. auto (default): highpass_sigma_d in the '
                             'spectrum file\'s metadata, if any; 0: no filter')
    parser.add_argument('--preset', choices=('giant', 'dwarf'), default='giant',
                        help='giant (default): fixed knees and c = 4. dwarf: for main-sequence stars and subgiants '
                             'in short cadence -- free knees and exponent without priors about the giant scalings, '
                             'exponent down to 1 (module docstring, "Dwarfs")')
    parser.add_argument('--numax-range', type=float, default=None,
                        help='keep νmax within this fraction of the guess (a hard bound, flag numax_bound at its '
                             'edge; default none). For guesses from soloist.locate, which finds the modes by their '
                             'spacing: with --preset dwarf the default is DWARF["numax_range"]; 0 = no bound')
    parser.add_argument('--fmin-frac', type=float, default=None,
                        help='lower edge of the fitted range as a fraction of the νmax guess (with --fmin: the larger)')
    parser.add_argument('-j', '--jobs', type=int, default=1, help='worker processes (one thread each)')
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    kn = tuple(float(v) for v in args.knees.split(','))
    if len(kn) != 4:
        parser.error('--knees needs four numbers k1,e1,k2,e2')
    if args.free_knees and args.fix_knees:
        parser.error('--free-knees and --fix-knees exclude each other')
    opt = dict(steps=args.steps, fmin=args.fmin, sig_prior=args.sig_prior, b_prior=args.b_prior,
               bin_frac=args.bin_frac, fmin_frac=args.fmin_frac,
               fit_kw=dict(fix_knees=not args.free_knees, knees=kn, alias=args.alias,
                           fix_c=None if args.free_c else args.fix_c, newton_steps=args.newton))
    if args.numax_range:
        opt['fit_kw']['numax_range'] = args.numax_range
    if args.preset == 'dwarf':
        if args.numax_range is None:
            opt['fit_kw']['numax_range'] = DWARF['numax_range']
        global C_LO, FWHM_MAX_FRAC, LN_FWHM
        C_LO, FWHM_MAX_FRAC = DWARF['c_lo'], DWARF['fwhm_max']      # this process ...
        LN_FWHM = np.log(2*np.sqrt(2*np.log(2))) - np.log(FWHM_MAX_FRAC)
        os.environ['SOLOIST_BG_C_LO'] = str(C_LO)        # ... and the workers (spawned: they import the module anew)
        os.environ['SOLOIST_BG_FWHM_MAX'] = str(FWHM_MAX_FRAC)
        opt.update(b_prior=DWARF['b_prior'], fmin_frac=DWARF['fmin_frac'] if args.fmin_frac is None else args.fmin_frac)
        opt['fit_kw'].update(fix_knees=False, fix_c=None, c_prior=DWARF['c_prior'])
    run_cli(parser, args, opt)


def run_cli(parser, args, opt):
    """Build the jobs (--ps-dir or project mode), fit them (batch.run) and merge background_fits.csv."""
    from . import batch
    if not args.stars and not args.all:
        parser.error('give star names or --all')

    if args.ps_dir:
        if not (args.numax_csv and args.bg_out):
            parser.error('--ps-dir needs --numax-csv and --bg-out')
        os.makedirs(args.bg_out, exist_ok=True)
        if args.plot_dir:
            os.makedirs(args.plot_dir, exist_ok=True)
        jobs, skipped = _ps_jobs(args, opt)
        out = args.bg_out
    else:
        os.makedirs(args.outdir, exist_ok=True)
        if args.plot_dir:
            os.makedirs(args.plot_dir, exist_ok=True)
        overview = load_overview().sort_values('dnu').reset_index(drop=True)
        if args.all:
            sel = overview if args.batch is None else overview[overview['batch'].isin(args.batch)]
            stars = sel['star'].tolist()
        else:
            stars = args.stars
        jobs, skipped = _overview_jobs(args, stars, overview, opt)
        out = args.outdir
    for star, why in skipped:
        print(f'{star}: skipped ({why})')
    csv_path = os.path.join(out, 'background_fits.csv')
    print(f'{len(jobs)} stars to fit', flush=True)
    rows, failed, dt = batch.run(_fit_one, jobs, args.jobs, save=lambda rows: batch.merge_csv(csv_path, rows, float_format=None))
    batch.report(len(jobs), rows, failed, dt, args.jobs, out)


if __name__ == '__main__':
    main()
