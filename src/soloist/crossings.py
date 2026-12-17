"""Mode identification of main-sequence stars and subgiants: l=0 and l=2 on a smooth ridge, then the l=1 modes from
one asymptotic relation -- the p modes of the pattern, and the g modes coupled to them.

    python -m soloist.crossings --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --out crossings \
        --plot-dir crossings_plot --all -j 6

Folder mode (see soloist.batch), stars with Δν > 25 μHz only (soloist.seedfit.DWARF_DNU; --dnu-min). Inputs per
star: the S/B spectrum bg/<star>.bg.parquet, νmax from bg/background_fits.csv, Δν / ε / δν02 / δν01 from the pmodes
table, and Teff (--teff-csv) for the ε prior of the ridge. find_crossings() takes plain arrays.
soloist.modeid runs this module as one of its two engines (the other, soloist.gmodes, is for giants) and decides
the regime a star ends with; run on its own, the module writes the same table and lists.

Procedure
---------
1. Ridge. Two candidates for the l=0 / l=2 ridge: the one of soloist.pmodes, and the best of find_ridge(), which
   scores pairs of Lorentzians on a regular pattern in the spectrum itself (nothing assumed about l=1; the ε
   expected from Teff or, for giants, from Δν, as a weight). The pmodes ridge is the default; find_ridge takes over
   when its ridge scores RIDGE_OVER times higher, and is tried second, with the l=1 model deciding, when it scores
   RIDGE_TRY times higher. A second ridge is adopted only when its fit is better by RIDGE_DLNL in ln L on the
   common window, has g modes and a smoother l=0 ridge (or by RIDGE_DLNL3 with g modes): flag `ridge_second`.
   Gate: a star in which no ridge scores RIDGE_MIN has no regular l=0 / l=2 pattern. It gets regime `weak`, flag
   `no_ridge` and no mode list (find_crossings(gate=False) goes on with the pmodes values, flag `ridge_weak`).
2. l=0 and l=2 in a way that cannot take up an l=1 mode (_Star._l02). One Lorentzian each per order is fitted
   freely (soloist.seedfit.fit_modes); their frequencies, heights and widths are smoothed over the orders (ν_0 a
   parabola in n, δν02 a line, ln H0 a parabola and ln Γ0 a line in ν, one height ratio and one width ratio for
   l=2, outliers left out), and every order is fitted again within L02_BOX of the smooth values. This keeps an
   l=1 mode next to an l=0 mode from being taken for it, and an l=1 mode on top of an l=2 mode from being
   swallowed by the l=2 fit. With l=0 and l=2 fixed, what is left of the spectrum is l=1.
3. l=1: one description for every star, the asymptotic relation
       tan θ_p = q tan θ_g,   q = q0 exp(slope (ν - ν_mid) / ν_mid)
   with θ_p = π (n*(ν + δν01) - 1/2), n* the smooth radial ridge and δν01 a parabola in n (small: D01_RANGE at
   νmax, B_BOX and C_BOX per order and per order²), and θ_g = π (1 / (ΔΠ1 ν) - ε_g) - π/2: pure g modes at periods
   ΔΠ1 (n + ε_g), none above the first (_Star._phases). ζ of a mode as Ong & Gehan (2023) define it, with the
   derivatives of the phases actually used (_Star.asym_modes). Linewidth Γ0(ν) w1 (1 - ζ) and the same height for
   all modes (power ∝ 1 - ζ), h1 H0(ν), with H0, Γ0 the smooth radial heights and widths and h1, w1 two numbers
   per star. No rotation. The spectrum is binned to BIN Δν; likelihood of the template (χ² with 2 n degrees of
   freedom per bin of n).
   The search is global (_Star.asym_search): peaks of the spectrum divided by the l=0 / l=2 model -> their phase
   mismatch on a grid of (ΔΠ1, ε_g) for a few (q0, slope, δν01) -> likelihood of the spectrum for the best
   ASYM_NEVAL -> the best ASYM_NPOL polished with all nine parameters. The regime follows from the result:
       ms            no solution with g modes in the window gains DLNL_G in ln L over p modes alone;
       postms_late   g modes at periods ΔΠ1 (n + ε_g);
       postms_early  the same relation and the same q(ν), with the 1 to FREE_G g modes of the window each at its
                     own period, within min(FREE_TOL[0], FREE_TOL[1] / n) ΔΠ1 of the series (n = order of the g
                     mode), kept when that gains DLNL_FREE in ln L per g mode (_Star.asym_free).
   (soloist.modeid sets its own boundary between early and late, by the number of g modes per radial order.)
4. Snap (_snap): each l=1 mode of a star with g modes is scanned within min(SNAP_BOX Δν, 0.4 of the gap to its
   neighbours), everything else fixed, and moved onto the power next to it when that gains SNAP_DLNL in ln L.
5. List: the whole pattern of the model over the range searched, νmax ± 1.25 FWHM of the envelope
   (soloist.seedfit.range_from_numax), m = 0 only. Nothing is clipped to where power is seen: at low frequency
   the g modes are close together, so there are many, and the columns `gain` and `seen` say which of them the
   spectrum shows.

Outputs
-------
<out>/crossings_fits.csv, one row per star:
    regime           ms / postms_early / postms_late / weak
    dnu, eps, d02    Δν, ε and median δν02 [μHz] of the adopted ridge;  n_dnu = half-width of the range in Δν
    ridge            the ridge adopted: pmodes, ridge (find_ridge; ridge2 = its second), none;  ridge_score = the
                     best score;  dlnL_ridge = ln L of the first candidate minus the second on their common window
                     (> 0: the first is right);  rough, rough_alt = rms of the free l=0 frequencies about their
                     parabola, in Δν, for the two
    n_g, density     number of g modes in the window, and per radial order (between the first and last radial mode)
    nu_g             frequencies of the pure g modes [μHz], joined by ';'
    dpi, eps_g       ΔΠ1 [s] and ε_g (mod 1) of the relation
    q, q_slope       q at ν_mid, the mean radial frequency, and the slope of ln q in (ν - ν_mid) / ν_mid
    dlnL             gain in ln L of the adopted l=1 model over p modes alone;  dlnL_asym = that of the relation
    h1, w1           l=1 height and width factors
    d01, d01_slope, d01_curv   δν01 [μHz] at νmax, per order, per order² (ν_π = ν_0(n + 1/2) - δν01)
    l02_excess       l=0 / l=2 modes of the free fit that were stronger than, or away from, the smooth ridge allows
                     (frequencies; not calibrated: it fires in most stars)
    flag             no_ridge, ridge_second, ridge_weak, few_l0 (fewer than MIN_L0 radial modes: no l=1 search)
    The columns e_nu_g, coup, dlnL_g, dlnL_free, n_free, dlnL_next, dlnL_comb, n_comb and the flags g_edge,
    coup_bound, capped belong to the coupling matrix (below) and are empty or zero by default.
<out>/modes/<star>_modes.csv: l, m (0), n_p, n_g, nu, zeta, nu_model (l=1 before the snap), gain, seen. The l=1
    list (n_p = order of the nearest uncoupled p mode, n_g = minus the order of the nearest pure g mode, 0 where
    there is none) and the l=0 and l=2 modes on the smooth ridge. `gain` = ln L a Lorentzian gains within SEEN_TOL Δν
    of the mode (l=1: in the spectrum divided by the l=0 / l=2 model), `seen` = gain >= SEEN_MIN. A weak star has
    no file.
<plot-dir>/<star>.png: echelle diagram with the modes of the list, the uncoupled p modes and the g modes.

Validation
----------
Kepler short cadence, 112 stars with Δν > 25 μHz: 64 LEGACY stars (Lund et al. 2017), 36 subgiants of Li et al.
(2020) and 12 more with reference mode lists. Reference: our own lists where there is one, else Li et al., else
Lund et al.; a reference mode counts when it lies within half a Δν of the range of the list's modes of its degree,
and is matched when a listed mode of the same degree lies within a given fraction of Δν.
    - gate: 10 stars are `weak`, all LEGACY stars with Δν > 110 μHz. (With the pmodes ridge as a fallback 7 of them
      came out right and 3, KIC 7970740, 8379927 and 11772920, wrong, with nothing to tell them apart.)
    - the lists of the other 102: l=0 86%, l=1 83%, l=2 75% of the reference modes within 2% of Δν, and 95 / 92 /
      92% within 5%. LEGACY (54 stars) 85 / 85 / 70% within 2%; the subgiants of Li et al. 84 / 78 / 87%; the 12
      others 100 / 89 / 86%.
    - regimes: LEGACY 54 ms; Li et al. subgiants 8 postms_early, 27 postms_late, 1 ms; the 12 others 10
      postms_late, 2 ms.
    - ridge: on these stars the pmodes ridge and find_ridge are each right about as often on their own; the rule
      of step 1 takes find_ridge for 5 stars and the second candidate for 2, and their l=0 modes are those of the
      reference lists (7-10 of 9-13 within 2% of Δν).
    - example, KIC 10972873 (one g mode in the window): ΔΠ1 355 s, q 0.10, g mode at 1042 μHz; 10 of the 11
      reference l=1 modes within 0.5 μHz of the list.
    - the form of the relation was chosen on published frequencies alone (61 stars): an exponential q(ν) and a
      trend of δν01 are what matter; constant q is enough with seven or more g modes in the window, and q falls
      steeply with frequency in stars with one to three. The form of a departure from equal period spacing
      matters little.
    - simulations (tests/test_crossings.py): a spectrum made with the relation gives ΔΠ1 within 6% and more than
      85% of the visible l=1 modes within 2% of Δν; a star without g modes is ms; noise alone is weak.
Time: 4 s per star (67 s for 112 stars with 6 workers).

Known limitations
-----------------
    - The ridge. Of the 102 stars three have no l=0 mode of the list within 2% of Δν of a reference mode: KIC
      7668623 (the other ridge taken), KIC 8026226 and 10593351 (a wrong Δν from soloist.pmodes). In the hottest
      stars, with their broad modes, half of the l=0 modes or fewer are matched (KIC 2837475, 11253226, 9812850).
      A weak star goes no further.
    - Subgiants with a few g modes per window: about half of the reference l=1 modes within 2% of Δν in KIC
      7174707 (6 of 11), 11771760 (5 of 10), 6313425 (6 of 11), 12508433 (9 of 16) and 10873176 (5 of 10). KIC
      8561221 and 8018599 (Δν 28-30 μHz) are called ms with 1 of 5 and 1 of 4.
    - The list is m = 0 only: rotation is left to soloist.peakbag. A coupling that varies from mode to mode other
      than through q(ν) is not modelled.

The coupling matrix (find_crossings(matrix=True); not the default)
-------------------------------------------------------------------
The other description of few g modes (Deheuvels & Michel 2010; Benomar et al. 2012): uncoupled p modes π on the
pattern, ν_π(n) = ν_0(n + 1/2) - δν01(n), g modes γ at free frequencies ν_γ,j, each coupled to every π mode with
one strength. The l=1 frequencies are the square roots of the eigenvalues of

    | diag(ν_π²)   C  |                C_nj = δ_j ν_γ,j
    | C^T   diag(ν_γ²) |

so that δ_j [μHz] is the smallest separation of the two branches of an avoided crossing; ζ of a mode = the summed
squares of its γ components. g modes are added one at a time (ν_γ scanned between the first and last detected
radial mode in steps of STEP Δν for a few coupling strengths, the best candidates polished with everything else
free) while one more gains DLNL_ADD, up to MAX_G; then each is taken out of the final model and the weakest below
DLNL_G dropped, until all that are left pass. Their periods are used as a guide (_spacing, _smooth_series): of two
g modes much closer than the median spacing the weaker goes, one is tried where the series predicts it, and the
spacing must change gradually. The asymptotic relation is fitted as well and taken when its ln L is higher.
It is not the default because, with free frequencies, it can add g modes that have no peak of their own (two of
three in KIC 10972873), and the lists are no better: with the matrix competing against the relation by ln L, as
many reference l=1 modes were within 2% and within 5% of Δν. simulate() makes spectra with it.

Tried and not adopted
---------------------
- g modes on a rigid period comb inside the coupling matrix, Π_n = ΔΠ1 (n + ε_g), δ_n = (2/π) ν_n sqrt(q Δν ΔΠ1)
  (_Star.comb_search): on 12 of the denser subgiants ln L was below that of free g modes for 11, and fewer
  published modes were matched.
- One level of 60 in ln L for adding and for keeping a g mode of the coupling matrix: 58% of the published l=1
  modes within 0.5 μHz of the list, against 64% with DLNL_ADD = 15 and DLNL_G = 60. (Pruning at 20 gave 11 of the
  64 LEGACY stars g modes, with gains up to 48; at 60 none has one.)
- The test between two ridges for every star: it prefers the wrong ridge for 13 of 60 main-sequence stars (F
  stars, by up to 390 in ln L), hence the conditions of step 1.
- A range that follows where modes are seen (up to νmax ± 9 Δν) instead of a function of νmax. The range used
  is 6.8 Δν either side for the main-sequence stars and 6.3 for the subgiants (medians) and holds 93% of the
  reference modes.
- Limits on the g modes taken from stellar models, on 48 subgiants with 575 reference l=1 modes: ε_g within
  1.45-2.05 counted from the first g mode (EPS_G) gives 80% instead of 82% within 2% of Δν (22 stars change, as
  many for the better as for the worse); FREE_TOL gives the same lists as one box, FREE_BOX, for every order, and
  is kept.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

BIN = 0.003            # bin width of the spectrum, in Δν
WING, WING_MIN = 16.0, 0.25   # a mode of the template is evaluated within this many linewidths of it, at least this much (Δν)
STEP = 0.01            # step of the ν_γ scan, in Δν (the best candidates are polished)
D_GRID = (0.04, 0.1, 0.22, 0.5)     # coupling strengths δ / Δν of the scan
D_BOUNDS = (0.008, 1.0)                    # ... and the limits of the fit
DLNL_ADD = 15.0        # the search goes on while one more g mode gains this much in ln L ...
DLNL_G = 60.0          # ... and a g mode is kept when taking it out of the final model costs this much (Validation)
G_RANGE = 0.25         # g modes are searched from this far (Δν) below the first detected radial mode to above the last
N_POLISH = 3           # candidates of a scan polished before the best is taken
G_SEP = 0.05           # smallest separation of two g modes, in Δν
MIN_L0 = 4             # detected radial modes needed for a search
DENSE = 1.0            # g modes per order from which the asymptotic description is used
PAD = 3                # uncoupled p modes kept this many orders beyond the fitted ones
SMOOTH = 1.5           # radial heights and linewidths are smoothed over this many Δν
H1, W1 = (0.3, 4.0), (0.3, 3.0)            # limits of the l=1 height and width factors
D01_RANGE, B_BOX, C_BOX = (-0.03, 0.08), 0.005, 0.001   # uncoupled p modes = the radial ridge at n + 1/2 minus a small
                       # δν01: δν01 / Δν at νmax within this range, whatever soloist.pmodes gave, and its change per
                       # order and per order² within these. (With wider limits, a slope of up to 0.035 per order, the p
                       # modes of the dense stars moved by several μHz to make up for couplings the matrix cannot
                       # describe, and the modes sat on no peak.)
L02_BOX = ((0.012, 0.015), (2.0, 1.8), 1.6)   # second fit of l=0, l=2: frequency within this (Δν) of the smooth
                       # pattern, height below this times the smooth one, width within this factor
DPI_RANGE = (60.0, 600.0)                  # ΔΠ1 of the period comb [s]
COMB_STEP, COMB_NEPS, COMB_Q = 0.04, 12, (0.12, 0.35)   # scan: phase step over the window, ε_g values, q values
COMB_PAD = 1.0         # comb g modes kept this far (Δν) beyond the search range
REG_MIN, REG_GAIN, REG_TOL = 0.5, 180.0, 0.3   # period series of the g modes (_spacing): closest pair allowed, in
                       # median spacings; gain that protects a g mode of such a pair; where a predicted one may sit
DLNL_FILL = 20.0       # gain in ln L needed by a g mode the period series predicts
SNAP_BOX, SNAP_DLNL = 0.04, 5.0          # last step: an l=1 mode may move this far (Δν) onto the power next to it
SERIES_W, SERIES_SCAN = 3000.0, 0.4       # smooth period series (_smooth_series): weight of the penalty, scan half-range
RIDGE_DLNL3 = 500.0    # ... or better by this much with g modes, whatever the roughness (in a dense star the free l=0 fits
                       # jump to l=1 neighbours and the roughness says little: KIC 10147635)
RIDGE_DLNL2, RIDGE_ROUGH2 = np.inf, 0.5  # ... or, whatever its kind, better by this with an l=0 ridge twice as smooth.
                       # OFF (inf). Tried at 50: it corrected KIC 5950854 (l=1 0 -> 7 of 7 published modes) and
                       # 7970740, but took the half-order alternative for KIC 9098294 and 11772920, where soloist.pmodes has
                       # l=1 right and l=0 about 0.05 Δν off (l=1 7 of 8 and 5 of 7 -> none), and swapped KIC 11253226.
LATE_MIN, LATE_TOL = 4, 0.2   # postms_late: this many g modes inside, every period spacing within this of the median
FREE_G, FREE_BOX, DLNL_FREE = 3, 0.45, 8.0   # g modes in the window up to which each gets its own period; how far from the
                       # series it may go (ΔΠ1) at most; gain in ln L per freed g mode needed to keep that
FREE_TOL = (0.3, 1.5)  # ... and how far the g mode of order n may go: min(FREE_TOL[0], FREE_TOL[1] / n) ΔΠ1 (None: FREE_BOX
                       # for every order). From the isolated g modes (γ modes) of stellar models, whose periods depart from
                       # the series most at low order. Test on 48 subgiants with 575 reference l=1 modes: the same lists
                       # as with FREE_BOX for all (82% within 2% of Δν); FREE_G = 12 moves one mode in each of two stars.
EPS_G = None           # range of ε_g, with the first g mode at P = ΔΠ1 (1 + ε_g) (None: any phase, reported mod 1).
                       # OFF. The models' range (1.45, 2.05) was tried: 80% instead of 82% within 2% of Δν
                       # (22 stars change, as many for the better as for the worse; with one g mode ΔΠ1 moves by a third).
G_EPS = 1.65           # ε_g of the models' g modes counted from the first one: the order of a g mode is round(P / ΔΠ1 - G_EPS)
ASYM_MIN_G = 2         # with this many g modes in the coupling model the asymptotic relation is fitted as well ...
ASYM_MARGIN = 0.0      # ... and adopted (postms_late) when its ln L is within this of the coupling model's
ASYM_DPI, ASYM_Q, ASYM_QS = (60.0, 1500.0), (0.08, 0.2, 0.45), (0.0, -3.0, -6.0)   # its ΔΠ1 range [s]; q0 and q slopes of the search
ASYM_NEVAL, ASYM_NPOL = 150, 8              # candidates given the spectrum likelihood, and polished
PEAK_W, PEAK_H = (1.0, 0.5, 0.25), (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)   # peaks(): widths (radial linewidths), heights
SEEN_MIN, SEEN_TOL = 10.0, 0.01            # a listed mode is `seen` when a Lorentzian gains this much within this far (Δν) of it
PEAK_MIN, PEAK_SEP, PEAK_WMAX = 10.0, 0.012, 80.0   # ... smallest gain in ln L, separation (Δν), largest weight in the search
MAX_G = 5              # g modes added one at a time at most: a star that needs more is for the asymptotic relation
                       # (and each one costs a scan and three fits: the dense stars took minutes)
RIDGE_OVER, RIDGE_TRY = 2.0, 1.15       # find_ridge against the pmodes ridge: taken outright / tried second above these score ratios
RIDGE_MIN, RIDGE_SECOND = 20.0, 0.75        # find_ridge score below which the pmodes ridge is used; second ridge tried above this
                                           # fraction of the first one's score
LATE_MARGIN = 0.0      # (rigid comb model, not used) ln L of the comb within this of the model with free g modes
RIDGE_DNU_SIG, RIDGE_EPS_SIG = 0.007, (0.2, 0.1)   # ... weights of the score: Gaussian in Δν / input - 1, and in ε - prior
RIDGE_BIN, RIDGE_DNU, RIDGE_EPS, RIDGE_GIANT = 0.0025, 0.015, 0.40, 40.0   # find_ridge: bin (Δν), Δν range, ε within this of
                       # the prior, giant ε relation used without a Teff below this Δν [μHz]
RIDGE_W, RIDGE_H = (0.004, 0.01, 0.025, 0.06), (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)   # ... widths (Δν) and heights of the maps
RIDGE_ALPHA = (0.0, 0.0015, 0.003, 0.0045)   # ... curvatures
RIDGE_D02 = 0.09       # δν02 / Δν assumed for the other identification of the ridges
RIDGE_DLNL, RIDGE_ROUGH = 100.0, 0.7       # the ridges are swapped when the other identification is better by this
                       # in ln L, has g modes, and its l=0 ridge is smoother by this factor
COLS = ["star", "numax", "dnu", "n_dnu", "eps", "d02", "n_orders", "regime", "n_g", "density", "nu_g", "e_nu_g", "coup", "dlnL_g",
        "dlnL", "dlnL_free", "n_free", "dlnL_asym", "dlnL_comb", "n_comb", "dpi", "eps_g", "q", "q_slope", "dlnL_next", "ridge", "ridge_score", "dlnL_ridge",
        "rough", "rough_alt", "alt", "l02_excess", "h1", "w1", "d01", "d01_slope", "d01_curv", "time", "flag"]


def coupled(nu_pi, nu_g, delta):
    """Frequencies and ζ of the modes of π modes nu_pi (..., K) coupled to γ modes nu_g (..., J) with strengths
    delta (..., J) [μHz]. Returns nu (..., K + J) ascending, zeta and the eigenvectors (columns)."""
    nu_pi, nu_g, delta = np.atleast_1d(nu_pi), np.atleast_1d(nu_g), np.atleast_1d(delta)
    K, J = nu_pi.shape[-1], nu_g.shape[-1]
    shape = np.broadcast_shapes(nu_pi.shape[:-1], nu_g.shape[:-1])
    A = np.zeros(shape + (K + J, K + J))
    i = np.arange(K)
    A[..., i, i] = nu_pi ** 2
    for j in range(J):
        A[..., K + j, K + j] = nu_g[..., j] ** 2
        c = np.broadcast_to(delta[..., j] * nu_g[..., j], shape)[..., None]
        A[..., :K, K + j] = c
        A[..., K + j, :K] = c
    w, v = np.linalg.eigh(A)
    return np.sqrt(np.clip(w, 0.0, None)), np.sum(v[..., K:, :] ** 2, axis=-2), v


def gain_maps(nu, s, widths, heights):
    """ln L gained by a Lorentzian of FWHM Γ and height H (on a baseline of 1) centred on every point of the uniform
    grid nu: Σ [s (1 - 1/m) - ln m], m = 1 + H L. Shape (len(widths), len(heights), len(nu)). One convolution each."""
    step = float(nu[1] - nu[0])
    out = np.empty((len(widths), len(heights), len(nu)))
    for i, g in enumerate(widths):
        half = int(min(np.ceil(6.0 * g / step), len(nu) // 2 - 1))
        L = 1.0 / (1.0 + 4.0 * (np.arange(-half, half + 1) * step / g) ** 2)
        for j, h in enumerate(heights):
            m = 1.0 + h * L
            out[i, j] = np.convolve(s, (1.0 - 1.0 / m)[::-1], mode="same") - np.sum(np.log(m))
    return out


def eps_prior(dnu, teff=None):
    """ε expected for the radial ridge: the smaller of the Teff relation of main-sequence stars and subgiants
    (soloist.pmodes.eps_dwarf) and the Δν relation of red giants (0.610 + 0.625 log10 Δν), which meet around
    Δν ~ 40 μHz at 5300 K. Without a Teff: the giant relation below RIDGE_GIANT μHz, else None (no prior)."""
    from .pmodes import eps_dwarf
    giant = 0.610 + 0.625 * np.log10(dnu)
    if teff is not None and np.isfinite(teff):
        return float(min(eps_dwarf(teff), giant))
    return float(giant) if dnu < RIDGE_GIANT else None


def find_ridge(nu, snr, numax, dnu, teff=None, n_out=3, eps_ref=None):
    """Δν, ε, curvature and δν02 of the l=0 / l=2 ridge from the spectrum alone (first step of the identification).

    The spectrum (νmax ± 6 Δν, binned to RIDGE_BIN Δν) is turned into maps of the ln L a Lorentzian gains at every
    frequency (gain_maps, a few widths, the best height at each point). A hypothesis (Δν within ± RIDGE_DNU of the
    input, ε over the whole order, α, δν02) puts an l=0 mode at Δν (n + ε + α/2 (n - νmax/Δν)²) and an l=2 mode
    δν02 below in every order within νmax ± 4.3 Δν; its score is the sum of what the pairs gain, weighted with the
    envelope, with a bonus for orders in which both modes are there (a single l=1 mode is not a pair). Nothing is
    assumed about l=1. The half-order ambiguity of main-sequence stars (the l=1 ridge is as regular as the l=0
    one) is left to the prior: with eps_prior() only ε within RIDGE_EPS of it are considered.
    Returns up to n_out candidates, best first: dicts dnu, eps, alpha, d02, score, plus `free` = the best score
    without the prior and its ε (a check)."""
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)
    ok = np.isfinite(snr) & (nu > numax - 6.0 * dnu) & (nu < numax + 6.0 * dnu)
    x, y = nu[ok], snr[ok]
    nb = max(int(RIDGE_BIN * dnu / np.median(np.diff(x))), 1)
    n = len(x) // nb
    xb, yb = x[:n * nb].reshape(n, nb).mean(1), y[:n * nb].reshape(n, nb).mean(1)
    G = np.clip(gain_maps(xb, yb, [w * dnu for w in RIDGE_W], RIDGE_H).max(1), 0.0, None)      # (width, N)
    dnus = dnu * (1.0 + np.linspace(-RIDGE_DNU, RIDGE_DNU, 81))
    eps = np.arange(0.0, 1.0, 0.01)
    alphas = np.array(RIDGE_ALPHA)
    d02s = np.arange(0.045, 0.136, 0.01)
    k = np.arange(-6, 7)
    sig = 0.66 * numax ** 0.88 / 2.355 * 1.5
    best = np.full((len(dnus), len(eps)), -np.inf)
    arg = np.zeros((len(dnus), len(eps), 2), int)
    for ia, al in enumerate(alphas):
        # radial orders counted from the one nearest νmax: n = n_c + k, with n_c + ε = νmax/Δν + (ε - frac) ...
        nc = np.floor(numax / dnus)[:, None, None]                                  # (D, 1, 1)
        nn = nc + k[None, None, :] + eps[None, :, None]                             # n + ε  (D, E, K)
        f0 = dnus[:, None, None] * (nn + 0.5 * al * (nn - numax / dnus[:, None, None]) ** 2)
        w = np.exp(-0.5 * ((f0 - numax) / sig) ** 2) * (np.abs(f0 - numax) < 4.3 * dnu)
        for iw in range(G.shape[0]):
            g0 = np.interp(f0, xb, G[iw], left=0.0, right=0.0)
            for i2, d2 in enumerate(d02s):
                if d2 < 1.5 * RIDGE_W[iw]:                    # the l=2 template must not sit on the l=0 mode itself
                    continue
                g2 = np.interp(f0 - d2 * dnus[:, None, None], xb, G[iw], left=0.0, right=0.0)
                sc = np.sum(w * (g0 + g2 + np.minimum(g0, 3.0 * g2)), axis=2)
                up = sc > best
                best[up] = sc[up]
                arg[up] = (ia, i2)
    # ridges = maxima of the score that put the modes at different places near νmax. (ε and Δν trade off along one
    # ridge: 1% in Δν is 0.2 in ε at n = 20. The prior is therefore applied to the ε of each ridge at its own best
    # Δν, not to every grid point: with the latter the l=1 ridge of an F star came in through a slightly wrong Δν.)
    phase = (numax / dnus[:, None] - eps[None, :]) % 1.0
    pr = eps_prior(dnu, teff)
    # the giant relation is tighter than the Teff relation of the dwarfs (it is the one in force when it is the smaller)
    sig_pr = RIDGE_EPS_SIG[1] if (pr is not None and abs(pr - (0.610 + 0.625 * np.log10(dnu))) < 1e-9) else RIDGE_EPS_SIG[0]
    best = best * np.exp(-0.5 * ((dnus[:, None] / dnu - 1.0) / RIDGE_DNU_SIG) ** 2)   # the input Δν is good to a fraction of a per cent
    fams = []
    for i in np.argsort(-best, axis=None)[:20000]:
        a, b = np.unravel_index(i, best.shape)
        if any(abs((phase[a, b] - f["phase"] + 0.5) % 1.0 - 0.5) < 0.08 for f in fams):
            continue
        base = pr if pr is not None else 1.3
        fams.append(dict(dnu=float(dnus[a]), eps=float(eps[b] + np.round(base - eps[b])), alpha=float(alphas[arg[a, b, 0]]),
                         d02=float(d02s[arg[a, b, 1]] * dnus[a]), score=float(best[a, b]), phase=float(phase[a, b])))
        if len(fams) >= 8:
            break
    out = [f for f in fams if pr is None or abs(f["eps"] - pr) < RIDGE_EPS]
    if pr is not None:                                        # the ε prior as a weight: it separates the two ridges of an F
        for f in out:                                         # star (0.45 apart, alike in score), not ridges 0.1 apart
            f["score_prior"] = f["score"] * float(np.exp(-0.5 * ((f["eps"] - pr) / sig_pr) ** 2))
        out.sort(key=lambda f: -f["score_prior"])
    out = out[:n_out]
    for c in out:
        c["free"] = (fams[0]["score"], fams[0]["eps"], fams[0]["dnu"])
    if eps_ref is not None:                                   # the ridge of soloist.pmodes, scored the same way (appended)
        near = np.abs((phase - (numax / dnu - eps_ref) % 1.0 + 0.5) % 1.0 - 0.5) < 0.06
        a, b = np.unravel_index(np.argmax(np.where(near, best, -np.inf)), best.shape)
        base = pr if pr is not None else 1.3
        ref = dict(dnu=float(dnus[a]), eps=float(eps[b] + np.round(base - eps[b])), alpha=float(alphas[arg[a, b, 0]]),
                   d02=float(d02s[arg[a, b, 1]] * dnus[a]), score=float(best[a, b]), phase=float(phase[a, b]), ref=True)
        ref["score_prior"] = ref["score"] * (float(np.exp(-0.5 * ((ref["eps"] - pr) / sig_pr) ** 2)) if pr is not None else 1.0)
        out.append(ref)
    return out


def _robust_poly(x, y, deg, floor, max_drop=3):
    """Polynomial through (x, y); the worst point is dropped while it is more than 3 max(MAD, floor) off (at most
    max_drop times). Returns the coefficients and the mask of the points kept."""
    ok = np.isfinite(y)
    c = np.array([0.0])
    for _ in range(max_drop + 1):
        d = min(deg, int(ok.sum()) - 2)
        if d < 0:
            c = np.array([np.median(y[ok])]) if ok.any() else c
            break
        c = np.polyfit(x[ok], y[ok], d) if d > 0 else np.array([np.median(y[ok])])
        res = np.abs(y - np.polyval(c, x))
        bad = ok & (res > 3.0 * max(1.4826 * np.median(res[ok]), floor))
        if not bad.any():
            break
        ok = ok.copy()
        ok[np.argmax(np.where(bad, res, -1.0))] = False
    return c, ok


def _lor(x, f, lnh, lng, res_w):
    g = np.exp(lng) + res_w
    return np.exp(lnh) / (1.0 + 4.0 * ((x - f) / g) ** 2)


class _Star:
    """Binned spectrum, the smooth l=0 / l=2 model and the l=1 template likelihood of one star."""

    def __init__(self, r, d01, d02):
        self.dnu, self.rad, self.orders = float(r["dnu"]), r["rad"], np.asarray(r["orders"])
        nu, s, res = r["nu"], r["snr"], r["res"]
        edges = np.asarray(r["edges"])
        i0, i1 = np.searchsorted(nu, [edges[0], edges[-1]])
        nb = max(int(BIN * self.dnu / res), 1)
        n = (i1 - i0) // nb
        cut = lambda a: a[i0:i0 + n * nb].reshape(n, nb).mean(1)
        self.nb, self.nu, self.s, self.res_w = nb, cut(nu), cut(s), nb * res
        self.lo, self.hi = float(nu[i0]), float(nu[i0 + n * nb - 1])
        self.d01 = float(d01)
        self._l02(r["modes"], edges, float(d02))
        # uncoupled p modes: the smooth radial pattern at n + 1/2, from PAD orders below the first to PAD above
        self.n_pi = np.arange(self.orders[0] - 1 - PAD, self.orders[-1] + PAD + 1)
        self.pi0 = np.polyval(self.c_f0, self.n_pi + 0.5)
        self.u = self.n_pi + 0.5 - self.rad["nmax"]
        self.grid = np.linspace(self.pi0[0], self.pi0[-1], 400)
        gc = np.clip(self.grid, self.f0s[0], self.f0s[-1])
        self.lnH, self.lnG = np.polyval(self.c_h, gc), np.polyval(self.c_g, gc)
        self.f0 = self.l02.loc[self.l02["det0"], "f0"].to_numpy()
        self.g_lo, self.g_hi = ((max(self.f0.min() - G_RANGE * self.dnu, self.lo), min(self.f0.max() + G_RANGE * self.dnu, self.hi))
                                if len(self.f0) else (self.lo, self.hi))

    def _l02(self, md, edges, d02):
        """l=0 and l=2 that cannot take up an l=1 mode: frequencies, heights and linewidths of the free fit (one of
        each per order) are smoothed over the orders -- ν_0 a parabola in n, δν02 a line, ln H0 a parabola and
        ln Γ0 a line in ν, one height ratio and one width ratio for l=2, outliers left out -- and every order is
        fitted again within L02_BOX of these."""
        dnu, n = self.dnu, self.orders.astype(float)
        sd = md[md["id"] == "p"]
        t0 = sd[sd["l"] == 0].drop_duplicates("order").set_index("order").reindex(self.orders)
        t2 = sd[sd["l"] == 2].drop_duplicates("order").set_index("order").reindex(self.orders)
        base = t0["base"].fillna(t2["base"]).fillna(1.0).to_numpy(float)
        det0 = t0["detected"].fillna(False).to_numpy(bool)
        det2 = t2["detected"].fillna(False).to_numpy(bool)
        f0, f2 = t0["fc"].to_numpy(float), t2["fc"].to_numpy(float)
        nan = lambda ok, v: np.where(ok, v, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            lh0, lh2 = np.log(t0["height"].to_numpy(float)), np.log(t2["height"].to_numpy(float))
            lg0, lg2 = np.log(t0["gamma"].to_numpy(float)), np.log(t2["gamma"].to_numpy(float))
        many = int(det0.sum()) >= 11                           # a wide range: the ridge and the widths are not parabola and line
        self.c_f0, _ = _robust_poly(n, nan(det0, f0), 3 if many else 2, 0.004 * dnu)
        if len(self.c_f0) < 2:                               # fewer than three radial modes: the input pattern
            from .gmodes import radial_freq
            self.c_f0 = np.polyfit(n, radial_freq(n, self.rad), 1)
        f0s = np.polyval(self.c_f0, n)
        self.rough = float(np.sqrt(np.mean((f0 - f0s)[det0] ** 2)) / dnu) if det0.any() else np.nan
        c_d, _ = _robust_poly(n, nan(det0 & det2, f0 - f2), 1, 0.006 * dnu)
        d02s = np.polyval(c_d, n) if np.any(det0 & det2) else np.full(len(n), d02)
        f2s = f0s - np.clip(d02s, 0.03 * dnu, 0.25 * dnu)
        self.c_h, _ = _robust_poly(f0s, nan(det0, lh0), 2, 0.25)
        if len(self.c_h) == 3 and self.c_h[0] > 0:           # an envelope does not curve upwards
            self.c_h, _ = _robust_poly(f0s, nan(det0, lh0), 1, 0.25)
        lh0s = np.polyval(self.c_h, f0s)
        v2 = np.nanmedian(nan(det2, lh2 - lh0s)) if det2.any() else np.log(0.5)
        self.c_g, _ = _robust_poly(f0s, nan(det0, lg0), 2 if many else 1, 0.2)
        lg0s = np.polyval(self.c_g, f0s)
        g2 = np.nanmedian(nan(det2, lg2 - lg0s)) if det2.any() else 0.0
        bf, bh, bg = L02_BOX
        grp = np.clip(np.searchsorted(edges, self.nu, side="right") - 1, 0, len(n) - 1)
        self.base = base[grp]
        rows, self._box = [], []
        for k in range(len(n)):
            lo = [f0s[k] - bf[0] * dnu, -3.0, lg0s[k] - np.log(bg), f2s[k] - bf[1] * dnu, -3.0, lg0s[k] + g2 - np.log(bg)]
            hi = [f0s[k] + bf[0] * dnu, lh0s[k] + np.log(bh[0]), lg0s[k] + np.log(bg), f2s[k] + bf[1] * dnu,
                  lh0s[k] + v2 + np.log(bh[1]), lg0s[k] + g2 + np.log(bg)]
            lo[1], lo[4] = min(lo[1], hi[1] - 2.0), min(lo[4], hi[4] - 2.0)   # a steep envelope at the edge orders
            p0 = np.array([f0[k], lh0[k], lg0[k], f2[k], lh2[k], lg2[k]])
            p0 = np.clip(np.where(np.isfinite(p0), p0, 0.5 * (np.array(lo) + np.array(hi))), np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            self._box.append((np.array(lo), np.array(hi), p0))
            cap0 = bool(np.isfinite(lh0[k]) and (lh0[k] > hi[1] + 0.2 or abs(f0[k] - f0s[k]) > 1.5 * bf[0] * dnu) and det0[k])
            cap2 = bool(np.isfinite(lh2[k]) and (lh2[k] > hi[4] + 0.2 or abs(f2[k] - f2s[k]) > 1.5 * bf[1] * dnu) and det2[k])
            rows.append(dict(order=int(n[k]), f0=p0[0], f2=p0[3], det0=bool(det0[k]), det2=bool(det2[k]), cap0=cap0, cap2=cap2,
                             free0=f0[k], free2=f2[k]))
        self.l02 = pd.DataFrame(rows)
        self.f0s, self.f2s = f0s, f2s
        self.refit_l02(None)

    def refit_l02(self, x):
        """Every order's l=0 and l=2 fitted within their boxes, with the l=1 modes of x (None: none) in the model."""
        rest = np.zeros(len(self.nu)) if x is None else self.model(x)[0] - self.fixed
        self.fixed = self.base.copy()
        for k, (lo, hi, p0) in enumerate(self._box):
            sel = (self.nu > self.f2s[k] - 0.08 * self.dnu) & (self.nu < self.f0s[k] + 0.08 * self.dnu)
            p = p0
            if sel.sum() > 12:
                xx, y, b = self.nu[sel], self.s[sel], self.base[sel] + rest[sel]

                def nll(q):
                    m = b + _lor(xx, q[0], q[1], q[2], self.res_w) + _lor(xx, q[3], q[4], q[5], self.res_w)
                    return float(np.sum(np.log(m) + y / m))

                p = minimize(nll, p0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=80)).x
                self._box[k] = (lo, hi, p)
            self.fixed += _lor(self.nu, p[0], p[1], p[2], self.res_w) + _lor(self.nu, p[3], p[4], p[5], self.res_w)
            self.l02.loc[k, ["f0", "f2"]] = p[0], p[3]

    # parameters: x = [ln h1, ln w1, a, b, c (Δν), ν_γ / Δν (J), ln(δ / Δν) (J)]
    def start(self):
        return np.array([np.log(1.5), 0.0, float(np.clip(self.d01 / self.dnu, D01_RANGE[0] + 0.005, D01_RANGE[1] - 0.005)), 0.0, 0.0])

    def bounds(self, J):
        return ([(np.log(H1[0]), np.log(H1[1])), (np.log(W1[0]), np.log(W1[1])), D01_RANGE,
                 (-B_BOX, B_BOX), (-C_BOX, C_BOX)]
                + [(self.g_lo / self.dnu - 0.1, self.g_hi / self.dnu + 0.1)] * J
                + [(np.log(D_BOUNDS[0]), np.log(D_BOUNDS[1]))] * J)

    def modes(self, X):
        """X (B, 5 + 2 J) -> frequencies (B, K + J), ζ, eigenvectors."""
        X = np.atleast_2d(X)
        J = (X.shape[1] - 5) // 2
        pi = self.pi0[None, :] - self.dnu * (X[:, 2:3] + X[:, 3:4] * self.u[None, :] + X[:, 4:5] * self.u[None, :] ** 2)
        if J == 0:
            return pi, np.zeros_like(pi), None
        return coupled(pi, X[:, 5:5 + J] * self.dnu, np.exp(X[:, 5 + J:]) * self.dnu)

    def model(self, X):
        X = np.atleast_2d(X)
        f, zeta, _ = self.modes(X)
        g = np.exp(X[:, 1:2] + np.interp(f, self.grid, self.lnG)) * (1.0 - zeta)
        gp = g + self.res_w
        h = np.exp(X[:, 0:1] + np.interp(f, self.grid, self.lnH)) * g / gp
        m = np.repeat(self.fixed[None, :], len(X), axis=0)
        step = self.nu[1] - self.nu[0]
        for k in range(f.shape[1]):
            if f[:, k].max() < self.lo - 1.0 * self.dnu or f[:, k].min() > self.hi + 1.0 * self.dnu:
                continue
            # only the bins within WING widths of the mode (of any row): the far wings of a Lorentzian of height h
            # are below h / (1 + 4 WING²), 0.1% of it
            half = max(WING * float(gp[:, k].max()), WING_MIN * self.dnu)
            i0 = max(int((f[:, k].min() - half - self.nu[0]) / step), 0)
            i1 = min(int((f[:, k].max() + half - self.nu[0]) / step) + 2, len(self.nu))
            if i1 > i0:
                m[:, i0:i1] += h[:, k:k + 1] / (1.0 + 4.0 * ((self.nu[None, i0:i1] - f[:, k:k + 1]) / gp[:, k:k + 1]) ** 2)
        return m

    def nll(self, X, chunk=256):
        X = np.atleast_2d(X)
        out = np.empty(len(X))
        for i in range(0, len(X), chunk):
            m = self.model(X[i:i + chunk])
            out[i:i + chunk] = self.nb * np.sum(np.log(m) + self.s[None, :] / m, axis=1)
        return out

    def fit(self, x0, maxiter=60, pen=None):
        J = (len(x0) - 5) // 2
        b = np.array(self.bounds(J))
        x0 = np.clip(x0, b[:, 0] + 1e-9, b[:, 1] - 1e-9)
        h = np.r_[1e-4, 1e-4, 1e-5, 1e-5, 1e-6, np.full(J, 2e-5), np.full(J, 1e-4)]

        def fg(x):                                           # forward differences, one batched call
            X = np.vstack([x, x + np.diag(h)])
            v = self.nll(X) + (np.array([pen(q) for q in X]) if pen is not None else 0.0)
            return v[0], (v[1:] - v[0]) / h

        o = minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=b, options=dict(maxiter=maxiter))
        return o.x, float(o.fun)

    def scan(self, x):
        """ln L gain of one more g mode on the grid of (ν_γ, δ), the other parameters as they are."""
        J = (len(x) - 5) // 2
        fg = np.arange(self.g_lo, self.g_hi, STEP * self.dnu) / self.dnu
        if J:
            fg = fg[np.all(np.abs(fg[:, None] - x[None, 5:5 + J]) > G_SEP, axis=1)]
        F, D = np.meshgrid(fg, np.log(D_GRID), indexing="ij")
        X = np.repeat(x[None, :], F.size, axis=0)
        X = np.hstack([X[:, :5 + J], F.reshape(-1, 1), X[:, 5 + J:], D.reshape(-1, 1)])
        gain = (self.nll(x)[0] - self.nll(X)).reshape(F.shape)
        return fg * self.dnu, gain, X.reshape(F.shape + (-1,))

    # ---- g modes on a period comb (the asymptotic g modes): Π_n = ΔΠ1 (n + ε_g), δ_n = (2/π) ν_n sqrt(q Δν ΔΠ1)
    def comb(self, dpi, eg, q):
        lo, hi = self.g_lo - COMB_PAD * self.dnu, self.g_hi + COMB_PAD * self.dnu
        n = np.arange(max(int(np.ceil(1e6 / (dpi * hi) - eg)), 1), int(np.floor(1e6 / (dpi * lo) - eg)) + 1)
        f = 1e6 / (dpi * (n + eg))
        return f, (2.0 / np.pi) * f * np.sqrt(q * self.dnu * 1e-6 * dpi), n

    def comb_x(self, x5, dpi, eg, q):
        f, d, _ = self.comb(dpi, eg, q)
        return np.r_[x5[:5], f / self.dnu, np.log(np.clip(d / self.dnu, 1e-4, None))]

    def comb_search(self, x5, seeds=()):
        """Best (ΔΠ1, ε_g, q) of the comb, then polished with the p-mode parameters. Candidates: every pair of the
        g modes found one by one (`seeds`, μHz) taken as k = 1, 2, 3 periods apart, and a coarse scan.
        Returns x (free layout), nll, (ΔΠ1, ε_g, q), the scan profile (ΔΠ1, gain)."""
        span = 1e6 / self.g_lo - 1e6 / self.g_hi                       # period range of the window [s]
        dpis = [DPI_RANGE[0]]
        while dpis[-1] < min(DPI_RANGE[1], span / 1.5):
            dpis.append(dpis[-1] * (1.0 + COMB_STEP * dpis[-1] / span))
        par = [(d, e, q) for d in dpis for e in np.arange(0.0, 1.0, 1.0 / COMB_NEPS) for q in COMB_Q]
        n_scan = len(par)
        P = 1e6 / np.asarray(seeds, float)
        for i in range(len(P)):
            for j in range(len(P)):
                for k in (1, 2, 3):
                    d = abs(P[i] - P[j]) / k
                    if i != j and DPI_RANGE[0] <= d <= DPI_RANGE[1]:
                        par += [(d, (P[i] / d) % 1.0, q) for q in COMB_Q]
        X = [self.comb_x(x5, *p) for p in par]
        val = np.empty(len(par))
        L = np.array([len(x) for x in X])
        for n in np.unique(L):
            k = np.flatnonzero(L == n)
            val[k] = self.nll(np.vstack([X[i] for i in k]))
        nll0 = float(self.nll(x5[:5])[0])
        prof = (nll0 - val[:n_scan]).reshape(len(dpis), -1).max(1)
        b5 = self.bounds(0)
        best, taken = None, []
        for i in np.argsort(val):
            d = par[i][0]
            if any(abs(np.log(d / t)) < 0.03 for t in taken):
                continue
            taken.append(d)

            def f(p):
                return float(self.nll(self.comb_x(p[:5], np.exp(p[5]), p[6], np.exp(p[7])))[0])

            p0 = np.r_[x5[:5], np.log(par[i][0]), par[i][1], np.log(par[i][2])]
            o = minimize(f, p0, method="L-BFGS-B", options=dict(maxiter=40, eps=1e-5),
                         bounds=b5 + [(np.log(0.9 * DPI_RANGE[0]), np.log(1.1 * DPI_RANGE[1])), (-0.5, 1.5), (np.log(0.01), np.log(0.9))])
            if best is None or o.fun < best[1]:
                best = (o.x, float(o.fun))
            if len(taken) >= 2 * N_POLISH:
                break
        p = best[0]
        dpi, eg, q = float(np.exp(p[5])), float(p[6] % 1.0), float(np.exp(p[7]))
        return self.comb_x(p[:5], np.exp(p[5]), p[6], q), best[1], (dpi, eg, q), (np.array(dpis), prof)

    # ---- the asymptotic relation tan θ_p = q tan θ_g: p = [ln h1, ln w1, a, b, c, ln ΔΠ1, ε_g, ln q0, q slope]
    def _phases(self, nu, p):
        """θ_p = π (n*(ν + δν01) - 1/2), n* the smooth radial ridge (θ_p = π n at the uncoupled p modes);
        θ_g = π x - π/2 with x = 1 / (ΔΠ1 ν) - ε_g, pure g modes at x = 1, 2, ... and none above the first (x held at
        1/2 below it); q = q0 exp(slope (ν - ν_mid) / ν_mid) (on published frequencies a constant q is enough
        with seven or more g modes in the window, q falls steeply with frequency in stars with one to three)."""
        if not hasattr(self, "_ag"):
            self._ag = np.arange(self.lo - 0.5 * self.dnu, self.hi + 0.5 * self.dnu, min(0.05, 0.002 * self.dnu))
            self._nn = np.linspace(self.orders[0] - PAD - 3.0, self.orders[-1] + PAD + 3.0, 4000)
            self._fn = np.polyval(self.c_f0, self._nn)
            self._nu_mid = float(np.mean(self.f0s))
            self._ns = np.interp(self._ag, self._fn, self._nn)                  # n*(ν) and dn*/dν on the root grid
            self._dns = 1.0 / np.polyval(np.polyder(self.c_f0), self._ns)
        if nu is self._ag:
            ns, dns = self._ns, self._dns
        else:
            ns = np.interp(nu, self._fn, self._nn)
            dns = 1.0 / np.polyval(np.polyder(self.c_f0), ns)
        u = ns - self.rad["nmax"]
        # n*(ν + δν01) to first order in the small δν01 (the ridge is a parabola with a curvature of ~0.002 per order)
        tp = np.pi * (ns + dns * self.dnu * (p[2] + p[3] * u + p[4] * u * u) - 0.5)
        if len(p) > 9:
            # the same relation with every g mode of the window at its own period (p[9:], orders self._gk): the order
            # x is linear in period between them and continues with the spacing ΔΠ1 beyond the first and the last
            P, k, y, dpi = np.asarray(p[9:]), self._gk, 1e6 / nu, np.exp(p[5])
            x = np.where(y < P[0], k[0] - (P[0] - y) / dpi, np.where(y > P[-1], k[-1] + (y - P[-1]) / dpi, np.interp(y, P, k)))
        else:
            x = 1e6 / (np.exp(p[5]) * nu) - p[6]
        q = np.clip(np.exp(p[7] + p[8] * (nu - self._nu_mid) / self._nu_mid), 0.005, 0.99)
        return tp, np.pi * np.maximum(x, 0.5) - 0.5 * np.pi, q, x

    def asym_modes(self, p):
        """Roots of F = sin θ_p cos θ_g - q cos θ_p sin θ_g. Returns ν, ζ, θ_p, x.

        ζ as Ong & Gehan (2023, ApJ 946, 92) define it, the response of the mode to a shift of the pure g modes at
        fixed F (their eqs. 10 and 14): ζ = (ν_g² / ν²) dν/dν_g = [1 + (F_θp θ_p' + F_q q') / (F_θg θ_g')]^-1, primes
        = d/dν. On a root that is
            ζ = [1 + (q θ_p' - q' sin θ_p cos θ_p) / (|θ_g'| (q² cos² θ_p + sin² θ_p))]^-1
        With θ_p' = π / Δν, θ_g' = -π / (ν² ΔΠ1) and q' = 0 it is their eq. (11), ζ = [1 + (ν² ΔΠ1 / Δν) q / (q² cos² θ_p
        + sin² θ_p)]^-1, the form of Mosser et al. (2015). The derivatives are
        those of the phases actually used: the curved ridge and δν01(ν) in θ_p', own periods in θ_g', the slope of q
        (which Ong & Gehan leave out). ζ = 0 where there is no g mode (x < 1/2)."""
        self._phases(np.array([self.lo]), p)
        nu = self._ag
        tp, tg, q, x = self._phases(nu, p)
        F = np.sin(tp) * np.cos(tg) - q * np.cos(tp) * np.sin(tg)
        k = np.flatnonzero(F[:-1] * F[1:] < 0)
        f = nu[k] - F[k] * (nu[k + 1] - nu[k]) / (F[k + 1] - F[k])
        tpf, xf, qf = np.interp(f, nu, tp), np.interp(f, nu, x), np.interp(f, nu, q)
        h = nu[k + 1] - nu[k]                                   # derivatives over the grid step that holds the root
        dtp, dtg, dq = (tp[k + 1] - tp[k]) / h, (tg[k + 1] - tg[k]) / h, (q[k + 1] - q[k]) / h
        s, c = np.sin(tpf), np.cos(tpf)
        with np.errstate(divide="ignore", invalid="ignore"):
            zeta = 1.0 / (1.0 + np.maximum(qf * dtp - dq * s * c, 0.0) / (np.abs(dtg) * (qf ** 2 * c ** 2 + s ** 2)))
        return f, np.where((xf < 0.5) | ~np.isfinite(zeta), 0.0, zeta), tpf, xf

    def asym_model(self, p):
        f, zeta, _, _ = self.asym_modes(p)
        g = np.exp(p[1] + np.interp(f, self.grid, self.lnG)) * (1.0 - zeta)
        gp = g + self.res_w
        h = np.exp(p[0] + np.interp(f, self.grid, self.lnH)) * g / gp
        m = self.fixed.copy()
        step = self.nu[1] - self.nu[0]
        for k in range(len(f)):
            half = max(WING * gp[k], WING_MIN * self.dnu)
            i0, i1 = max(int((f[k] - half - self.nu[0]) / step), 0), min(int((f[k] + half - self.nu[0]) / step) + 2, len(self.nu))
            if i1 > i0:
                m[i0:i1] += h[k] / (1.0 + 4.0 * ((self.nu[i0:i1] - f[k]) / gp[k]) ** 2)
        return m

    def asym_nll(self, p):
        m = self.asym_model(p)
        return float(self.nb * np.sum(np.log(m) + self.s / m))

    def peaks(self):
        """Peaks of the spectrum divided by the l=0 / l=2 model: frequencies and the ln L a Lorentzian gains there
        (gain_maps; widths PEAK_W times the radial linewidth), strongest first, at least PEAK_SEP Δν apart."""
        r = self.s / self.fixed
        g0 = float(np.exp(np.median(self.lnG)))
        gm = gain_maps(self.nu, r, [g0 * w + self.res_w for w in PEAK_W], PEAK_H).max((0, 1))
        # one peak per mode: a resolved mode is a forest of spikes, which the narrow templates would each take
        excl = max(int(max(PEAK_SEP * self.dnu, 1.5 * g0) / (self.nu[1] - self.nu[0])), 2)
        taken = np.zeros(len(gm), bool)
        f, w = [], []
        for i in np.argsort(-gm):
            if gm[i] < PEAK_MIN:
                break
            if not taken[i]:
                f.append(self.nu[i])
                w.append(gm[i])
                taken[max(i - excl, 0):i + excl + 1] = True
        return np.array(f), np.array(w)

    def asym_search(self, x, seeds=()):
        """Best asymptotic solution, searched globally. The peaks of the l=1 spectrum (peaks()) stand in for the
        mode frequencies: for every (ΔΠ1, ε_g) of a grid and a few (q0, q slope, δν01), the phase mismatch
        θ_p - arctan(q tan θ_g) at the peaks, weighted with their significance and capped, is summed (a search
        tested on the published frequencies of 61 stars). Solutions must have about as many g
        modes between the first and last peak as there are peaks beyond the p modes (or, with three or more, up
        to four times as many: in a dense star most g-dominated modes are not seen). The best ASYM_NEVAL get the
        likelihood of the spectrum, the best ASYM_NPOL of those are polished with all nine parameters.
        x: the fit without g modes (h1, w1, δν01). Returns a dict, or None with fewer than three peaks."""
        pf, pw = self.peaks()
        if len(pf) < 3:
            return None
        dnu = self.dnu
        self._phases(pf, np.r_[x[:5], 5.0, 0.0, -1.0, 0.0])
        w = np.minimum(pw, PEAK_WMAX)
        pi = self.modes(x[:5])[0][0]
        lo_f, hi_f = pf.min() - 0.25 * dnu, pf.max() + 0.25 * dnu
        n_need = max(int(np.sum(pw > 2.0 * PEAK_MIN)) - int(np.sum((pi > lo_f) & (pi < hi_f))), 0)
        dpis = [ASYM_DPI[0]]
        while dpis[-1] < ASYM_DPI[1]:
            dpis.append(dpis[-1] * (1.0 + 0.05 * dpis[-1] * lo_f * 1e-6))
        dpis = np.array(dpis)
        eps = np.arange(0.0, 1.0, 0.04) if EPS_G is None else np.arange(EPS_G[0], EPS_G[1], 0.04)
        xg = 1e6 / (dpis[:, None, None] * pf[None, None, :]) - eps[None, :, None]
        tg = np.pi * np.maximum(xg, 0.5) - 0.5 * np.pi
        sg, cg = np.sin(tg), np.cos(tg)
        n_gm = (np.maximum(1e6 / (dpis[:, None] * lo_f) - eps[None, :], 0.5)
                - np.maximum(1e6 / (dpis[:, None] * hi_f) - eps[None, :], 0.5))
        bands = [(n_gm < max(n_need - 2.0, 0.5)) | (n_gm > n_need + 2.2)]
        if n_need >= 3:
            bands.append((n_gm <= n_need + 2.2) | (n_gm > 4.0 * n_need + 6.0))
            bands.append((n_gm < 0.5) | (n_gm >= n_need - 2.0))            # fewer than the peaks suggest (noise peaks)
        cap = (0.12 * np.pi) ** 2
        cands = []
        for a in np.unique(np.clip(x[2] + np.array([-0.02, 0.0, 0.02]), D01_RANGE[0] + 1e-3, D01_RANGE[1] - 1e-3)):
            for q0 in ASYM_Q:
                for qs in ASYM_QS:
                    p = np.r_[x[0], x[1], a, x[3], x[4], 5.0, 0.0, np.log(q0), qs]
                    tp, _, q, _ = self._phases(pf, p)
                    r = tp[None, None, :] - np.arctan2(q[None, None, :] * sg, cg)
                    c0 = np.sum(w[None, None, :] * np.minimum(((r + 0.5 * np.pi) % np.pi - 0.5 * np.pi) ** 2, cap), axis=2)
                    for ib, bad in enumerate(bands):
                        cost = np.where(bad, np.inf, c0)
                        for i in np.argsort(cost, axis=None)[:6]:
                            ia, ie = np.unravel_index(i, cost.shape)
                            if np.isfinite(cost[ia, ie]):
                                cands.append((cost[ia, ie], ib, np.r_[p[:5], np.log(dpis[ia]), eps[ie], p[7], p[8]]))
        starts = []
        for ib in range(len(bands)):
            seen = []
            for c, jb, p in sorted([c for c in cands if c[1] == ib], key=lambda c: c[0]):
                key = (round(p[5] / 0.01), round(p[6] / 0.08))
                if key not in seen:
                    seen.append(key)
                    starts.append(p)
                if len(seen) >= ASYM_NEVAL // len(bands):
                    break
        # and what the g modes of the coupling model suggest: every pair taken as 1, 2 or 3 period spacings apart
        P = 1e6 / np.asarray(seeds, float)
        for i in range(len(P)):
            for j in range(len(P)):
                for k in (1, 2, 3):
                    d = abs(P[i] - P[j]) / k
                    if i != j and ASYM_DPI[0] <= d <= ASYM_DPI[1]:
                        e = (P[i] / d) % 1.0
                        if EPS_G is not None:
                            e += np.ceil(EPS_G[0] - e)
                            if e >= EPS_G[1]:
                                continue
                        starts += [np.r_[x[:5], np.log(d), e, np.log(q0), qs] for q0 in ASYM_Q for qs in ASYM_QS[:2]]
        if not starts:
            return None
        val = np.array([self.asym_nll(p) for p in starts])
        b5 = self.bounds(0)
        best = None
        for i in np.argsort(val)[:ASYM_NPOL]:
            p0 = starts[i]
            o = minimize(self.asym_nll, p0, method="L-BFGS-B", options=dict(maxiter=50, eps=1e-5),
                         bounds=b5 + [(np.log(0.8 * ASYM_DPI[0]), np.log(1.2 * ASYM_DPI[1])),
                                      (p0[6] - 0.6, p0[6] + 0.6) if EPS_G is None else (EPS_G[0] - 0.02, EPS_G[1] + 0.02),
                                      (np.log(0.01), np.log(0.95)), (-8.0, 8.0)])
            if best is None or o.fun < best[1]:
                best = (o.x, float(o.fun))
        p = best[0]
        f, zeta, tp, xf = self.asym_modes(p)
        dpi, eg = float(np.exp(p[5])), float(p[6])
        kk = np.arange(max(int(np.ceil(1e6 / (dpi * self.g_hi) - eg)), 1), int(np.floor(1e6 / (dpi * self.g_lo) - eg)) + 1)
        return dict(p=p, nll=best[1], f=f, zeta=zeta, n_p=np.round(tp / np.pi).astype(int),
                    n_g=-np.where(xf >= 0.5, np.round(xf), 0.0).astype(int), nu_g=1e6 / (dpi * (kk + eg)), dpi=dpi,
                    eps_g=eg % 1.0, q=float(np.exp(p[7])), q_slope=float(p[8]), n_peaks=len(pf))

    def asym_free(self, am):
        """The asymptotic solution `am` with its few g modes freed in period: same relation, same q(ν), but each g mode
        from one order above the window to one below at its own period, within FREE_BOX ΔΠ1 of the series (the
        g modes of an early subgiant have their own periods, the nearer to equal spacing the lower the frequency).
        Returns a dict like asym_search's, or None when there is no g mode in the window or more than FREE_G."""
        dpi, eg, p9 = float(np.exp(am["p"][5])), float(am["p"][6]), np.asarray(am["p"][:9], float)
        k_in = np.arange(max(int(np.ceil(1e6 / (dpi * self.g_hi) - eg)), 1), int(np.floor(1e6 / (dpi * self.g_lo) - eg)) + 1)
        if not 1 <= len(k_in) <= FREE_G:
            return None
        k = np.arange(max(k_in[0] - 1, 1), k_in[-1] + 2)
        self._gk = k.astype(float)
        P0 = dpi * (k + eg)
        b = self.bounds(0) + [(p9[5] - 0.3, p9[5] + 0.3), (p9[6] - 1e-6, p9[6] + 1e-6), (np.log(0.01), np.log(0.95)), (-8.0, 8.0)]
        # how far each may go: by its order in the models' count (the low orders depart most, the high ones hardly)
        n_mod = np.maximum(np.round(k + eg - G_EPS), 1.0)
        tol = np.full(len(k), FREE_BOX) if FREE_TOL is None else np.minimum(np.minimum(FREE_TOL[0], FREE_TOL[1] / n_mod), FREE_BOX)
        b += [(v - w * dpi, v + w * dpi) for v, w in zip(P0, tol)]
        o = minimize(self.asym_nll, np.r_[p9, P0], method="L-BFGS-B", options=dict(maxiter=60, eps=1e-5), bounds=b)
        p = o.x
        f, zeta, tp, xf = self.asym_modes(p)
        fg = 1e6 / p[9:]
        ins = (fg > self.g_lo) & (fg < self.g_hi)
        return dict(p=p, nll=float(o.fun), f=f, zeta=zeta, n_p=np.round(tp / np.pi).astype(int),
                    n_g=-np.where(xf >= 0.5, np.round(xf), 0.0).astype(int), nu_g=fg[ins], dpi=dpi, eps_g=eg % 1.0,
                    q=float(np.exp(p[7])), q_slope=float(p[8]), n_peaks=am.get("n_peaks", 0), free=True, gk=self._gk.copy())

    def window_nll(self, x, lo, hi):
        k = (self.nu >= lo) & (self.nu <= hi)
        m = self.model(x)[0][k]
        return float(self.nb * np.sum(np.log(m) + self.s[k] / m))


def _drop(x, j):
    J = (len(x) - 5) // 2
    return np.delete(x, [5 + j, 5 + J + j])


def _spacing(S, x, nll, verbose=False):
    """The g modes as a series in period (not equally spaced in an early subgiant, but each with
    its own period, the nearer to equal spacing the higher n_g, i.e. the lower the frequency). With two or more
    g modes: (a) of two that are less than REG_MIN of the median spacing apart, the weaker goes if it gains less
    than REG_GAIN; (b) a g mode is tried where the series predicts one -- in a gap of about twice the median
    spacing, and one step beyond either end (with the spacing of that end) -- and kept at DLNL_FILL, a lower
    level than for a g mode found anywhere, as long as it stays within REG_TOL of the predicted period."""
    for _ in range(8):
        J = (len(x) - 5) // 2
        if J < 2:
            break
        P = 1e6 / (x[5:5 + J] * S.dnu)
        o = np.argsort(P)
        d = np.diff(P[o])
        m = float(np.median(d))
        if J >= 3 and d.min() < REG_MIN * m:
            i = int(np.argmin(d))
            tests = {j: S.fit(_drop(x, j)) for j in (o[i], o[i + 1])}
            j = min(tests, key=lambda q: tests[q][1])
            if tests[j][1] - nll < REG_GAIN:
                x, nll = tests[j]
                continue
        cands = [(P[o][0] - d[0], d[0]), (P[o][-1] + d[-1], d[-1])]
        for i, di in enumerate(d):
            k = int(round(di / m))
            if k >= 2 and di > 1.6 * m:
                cands += [(P[o][i] + q * di / k, di / k) for q in range(1, k)]
        best = None
        for pc, sp in cands:
            if not S.g_lo < 1e6 / pc < S.g_hi:
                continue
            fg = 1e6 / np.linspace(pc - REG_TOL * sp, pc + REG_TOL * sp, 31) / S.dnu
            F, D = np.meshgrid(fg, np.log(D_GRID), indexing="ij")
            X = np.repeat(x[None, :], F.size, axis=0)
            X = np.hstack([X[:, :5 + J], F.reshape(-1, 1), X[:, 5 + J:], D.reshape(-1, 1)])
            xc, nc = S.fit(X[int(np.argmin(S.nll(X)))])
            if abs(1e6 / (xc[5 + J] * S.dnu) - pc) < 1.2 * REG_TOL * sp and (best is None or nc < best[1]):
                best = (xc, nc)
        if best is None or nll - best[1] < DLNL_FILL:
            break
        if verbose:
            print(f"  g mode predicted by the period series at {best[0][5 + J] * S.dnu:.1f}: gain {nll - best[1]:.1f}")
        x, nll = best
    return x, nll


def _series_pen(S, x):
    """Penalty for a period spacing that does not change gradually along the series of g modes: SERIES_W times the
    summed squares of the second differences of ΔP, in units of the median ΔP."""
    J = (len(x) - 5) // 2
    d = np.diff(np.sort(1e6 / (x[5:5 + J] * S.dnu)))
    return SERIES_W * float(np.sum((np.diff(d, 2) / np.median(d)) ** 2)) if J >= 4 else 0.0


def _smooth_series(S, x, nll, verbose=False):
    """Four or more g modes: their periods must make a series whose spacing changes gradually, ΔP decreasing
    towards its asymptotic value (the star that showed the need: KIC 8702606). Each
    g mode in turn is scanned over ± SERIES_SCAN median spacings with the others fixed, on ln L plus the penalty
    of _series_pen, then all are refitted with it; kept if ln L plus penalty improves."""
    J = (len(x) - 5) // 2
    if J < 4:
        return x, nll
    pen = lambda q: _series_pen(S, q)
    best = (x.copy(), nll + pen(x))
    for _ in range(2):
        xn = best[0].copy()
        for j in np.argsort(xn[5:5 + J]):
            P = 1e6 / (xn[5:5 + J] * S.dnu)
            m = float(np.median(np.diff(np.sort(P))))
            X = np.repeat(xn[None, :], 41, axis=0)
            X[:, 5 + j] = 1e6 / np.linspace(P[j] - SERIES_SCAN * m, P[j] + SERIES_SCAN * m, 41) / S.dnu
            ok = (X[:, 5 + j] * S.dnu > S.g_lo) & (X[:, 5 + j] * S.dnu < S.g_hi)
            if not ok.any():
                continue
            X = X[ok]
            xn = X[int(np.argmin(S.nll(X) + np.array([pen(q) for q in X])))]
        xn, val = S.fit(xn, pen=pen)
        if val < best[1] - 1e-3:
            best = (xn, val)
        else:
            break
    if verbose and not np.allclose(best[0], x):
        print("  period series smoothed: ν_γ", np.round(np.sort(best[0][5:5 + J] * S.dnu)[::-1], 1))
    return best[0], float(S.nll(best[0])[0])


def _fit_id(nu, snr, numax, dnu, eps, d02, d01, star, dlnl_g, dlnl_add, verbose, comb_model=False, n_dnu=None, matrix=False):
    """One identification of the ridges (eps, d02, d01): smooth l=0 / l=2, then the l=1 models: without g modes,
    the asymptotic relation and, with matrix=True, g modes at free frequencies (comb_model=True: on a period comb)."""
    from . import seedfit as pb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pb.fit_modes(nu, snr, numax, dnu, eps, d02, d01=d01, star=star, multiplets=False, rotation=False,
                         n_dnu=pb.N_DNU if n_dnu is None else n_dnu)
    S = _Star(r, d01, d02)
    flags, scans = [], []
    x = S.start()
    n_l0 = len(S.f0)
    if n_l0 < MIN_L0:
        flags.append("few_l0")
        nll0 = float(S.nll(x)[0])
    else:
        x, nll0 = S.fit(x)
    x0 = x.copy()
    nll, gains, next_gain = nll0, [], np.nan
    n_max = min(len(S.orders), MAX_G) if matrix else 0
    while n_l0 >= MIN_L0 and matrix:
        J = (len(x) - 5) // 2
        if J >= n_max:
            flags.append("capped")
            break
        fg, gain, X = S.scan(x)
        prof = gain.max(1)
        scans.append((fg, prof))
        best = None
        taken = []
        for i in np.argsort(-prof):                          # the best few separate maxima
            if any(abs(fg[i] - f) < 0.15 * S.dnu for f in taken):
                continue
            taken.append(fg[i])
            xc, nc = S.fit(X[i, int(np.argmax(gain[i]))])
            if best is None or nc < best[1]:
                best = (xc, nc)
            if len(taken) >= N_POLISH:
                break
        next_gain = nll - best[1]
        if verbose:
            print(f"  g mode {J + 1}: scan {prof.max():.1f} at {fg[np.argmax(prof)]:.1f}, fitted gain {next_gain:.1f}")
        if next_gain < dlnl_add:
            break
        x, nll = best
        next_gain = np.nan
    n_tried, xt = (len(x) - 5) // 2, x.copy()
    if n_tried:                                              # polish: l=0, l=2 again with the l=1 modes in the model,
        S.refit_l02(x)                                       # then the l=1 models again
        x0, nll0 = S.fit(x0)
        x, nll = S.fit(x)
    # every g mode tested in the final model; the weakest one below the level is dropped, and again
    while (len(x) - 5) // 2:
        J = (len(x) - 5) // 2
        tests = [S.fit(_drop(x, j)) for j in range(J)]
        gains = [t[1] - nll for t in tests]
        j = int(np.argmin(gains))
        if gains[j] >= dlnl_g:
            break
        x, nll = tests[j]
        gains = []
    if (len(x) - 5) // 2 >= 2:
        x, nll = _spacing(S, x, nll, verbose)
        x, nll = _smooth_series(S, x, nll, verbose)
        gains = [S.fit(_drop(x, j))[1] - nll for j in range((len(x) - 5) // 2)]
    asym = None
    if n_l0 >= MIN_L0:                                        # the asymptotic relation, searched globally
        asym = S.asym_search(x0, x[5:5 + (len(x) - 5) // 2] * S.dnu)
        if asym is not None and len(asym["nu_g"]):
            fr = S.asym_free(asym)                            # few g modes: each at its own period
            if fr is not None and asym["nll"] - fr["nll"] >= DLNL_FREE * len(fr["nu_g"]):
                asym = fr
            elif fr is not None:
                S._gk = None
        if verbose and asym is not None:
            print(f"  asymptotic: ΔΠ1 {asym['dpi']:.1f} s, ε_g {asym['eps_g']:.2f}, q {asym['q']:.2f} (slope {asym['q_slope']:+.1f}), "
                  f"{len(asym['nu_g'])} g modes, gain {nll0 - asym['nll']:.1f} (coupling model: {nll0 - nll:.1f} with {(len(x) - 5) // 2} g modes)")
    comb = None
    if comb_model and n_tried >= 1 and n_l0 >= MIN_L0:        # g modes on a rigid period comb (not used: module docstring)
        xf = x if (len(x) - 5) // 2 >= 2 else xt
        xc, nc, par, prof = S.comb_search(x0, xf[5:5 + (len(xf) - 5) // 2] * S.dnu)
        fc = xc[5:5 + (len(xc) - 5) // 2] * S.dnu
        comb = dict(x=xc, nll=nc, dpi=par[0], eps_g=par[1], q=par[2], prof=prof,
                    n_in=int(np.sum((fc > S.f0.min()) & (fc < S.f0.max()))))
        if verbose:
            print(f"  comb: ΔΠ1 {par[0]:.1f} s, ε_g {par[1]:.2f}, q {par[2]:.2f}, {comb['n_in']} g modes inside, "
                  f"gain {nll0 - nc:.1f} (free: {nll0 - nll:.1f} with {(len(x) - 5) // 2})")
    return dict(S=S, pb=r, x_free=x, nll_free=nll, gains=gains, x0=x0, nll0=nll0, next_gain=next_gain, comb=comb, asym=asym,
                flags=flags, scans=scans, eps=float(eps), d02=float(d02), d01=float(d01))


def _ridge_score(nu, snr, numax, dnu, eps, star):
    """How much power a smooth l=0 / l=2 ridge at this ε takes up (ln L of the smooth ridge model over the baseline)
    and the roughness of its free l=0 frequencies. Cheap: no l=1 model."""
    from . import seedfit as pb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pb.fit_modes(nu, snr, numax, dnu, eps, RIDGE_D02 * dnu, d01=0.02 * dnu, star=star, multiplets=False, rotation=False)
    S = _Star(r, 0.02 * dnu, RIDGE_D02 * dnu)
    return float(S.nb * np.sum(np.log(S.base) + S.s / S.base - np.log(S.fixed) - S.s / S.fixed)), S.rough


def _snap(S, f, zeta, x5):
    """Each l=1 mode of the list moved onto the power next to it (a model frequency that is a little off snaps
    into the strong peak beside it): its frequency is scanned within min(SNAP_BOX Δν, 0.4 of the gap to its
    neighbours) with everything else fixed, and moved when that gains SNAP_DLNL in ln L."""
    g = np.exp(x5[1] + np.interp(f, S.grid, S.lnG)) * (1.0 - zeta)
    gp = g + S.res_w
    h = np.exp(x5[0] + np.interp(f, S.grid, S.lnH)) * g / gp
    comp = h[:, None] / (1.0 + 4.0 * ((S.nu[None, :] - f[:, None]) / gp[:, None]) ** 2)
    m = S.fixed + comp.sum(0)
    fs = f.copy()
    gap = np.minimum(np.r_[np.inf, np.diff(f)], np.r_[np.diff(f), np.inf])
    for k in np.argsort(-h):
        if not S.lo < f[k] < S.hi:
            continue
        box = min(SNAP_BOX * S.dnu, 0.4 * gap[k])
        cand = f[k] + np.linspace(-box, box, 41)
        rest = m - comp[k]
        trial = h[k] / (1.0 + 4.0 * ((S.nu[None, :] - cand[:, None]) / gp[k]) ** 2)
        v = S.nb * np.sum(np.log(rest[None, :] + trial) + S.s[None, :] / (rest[None, :] + trial), axis=1)
        j = int(np.argmin(v))
        if v[20] - v[j] > SNAP_DLNL:
            fs[k] = cand[j]
            m = rest + trial[j]
            comp[k] = trial[j]
    return fs


def find_crossings(nu, snr, numax, dnu, eps=None, d02=None, d01=None, star="star", dlnl_g=DLNL_G, dlnl_add=DLNL_ADD,
                   verbose=False, teff=None, dnu_min=None, n_dnu=None, gate=True, matrix=False):
    """Mode identification of one star (module docstring). nu, snr: the spectrum divided by its background [μHz];
    dnu: a Δν good to 1.5% (soloist.pmodes); eps, d02, d01: the pmodes values (their ridge is the default candidate;
    without them the ridge is find_ridge's alone); teff for the ε prior; gate=False: a star without a regular
    pattern is fitted on the pmodes values; matrix=True: the coupling matrix with g modes at free frequencies as
    well. Returns a dict: the row (COLS), `pred` (the list: DataFrame l, m, n_p, n_g, nu, zeta, ..., star; None for
    a weak star) and what the figure needs."""
    from . import seedfit as pb
    t0 = time.time()
    if not dnu > (pb.DWARF_DNU if dnu_min is None else dnu_min):
        raise ValueError(f"{star}: Δν = {dnu:.2f} μHz, soloist.crossings is for Δν > {pb.DWARF_DNU:g} (use soloist.gmodes)")
    # Ridge candidates. The ridge of soloist.pmodes is the default (on the 126 test stars it is right about as often
    # as find_ridge: 102 against 97); find_ridge replaces it only when its best ridge scores RIDGE_OVER times higher
    # (105 right), and is tried second, with the l=1 model deciding, when it scores RIDGE_TRY times higher.
    found = find_ridge(nu, snr, numax, dnu, teff, n_out=2, eps_ref=eps)
    ref = found.pop() if eps is not None else None
    sp = lambda c: c.get("score_prior", c["score"])
    found = [c for c in found if c["score"] >= RIDGE_MIN]
    same = lambda a, b: abs((a["phase"] - b["phase"] + 0.5) % 1.0 - 0.5) < 0.08
    cands, first, second = [], "ridge", "ridge2"
    if ref is not None and ref["score"] >= RIDGE_MIN:
        other = [c for c in found if not same(c, ref)]
        if other and sp(other[0]) > RIDGE_OVER * sp(ref):      # the pmodes ridge stays in as the second candidate: a dense
            cands, second = [other[0], ref], "pmodes"         # subgiant taken for a star without g modes on the new
        else:                                                 # ridge is put back by the l=1 model (KIC 6531928, 11717120)
            cands, first, second = [ref] + [c for c in other[:1] if sp(c) > RIDGE_TRY * sp(ref)], "pmodes", "ridge"
    elif found:
        cands = [found[0]] + [c for c in found[1:2] if c["score"] >= RIDGE_SECOND * found[0]["score"]]
    ridge_score = max([c["score"] for c in found] + ([ref["score"]] if ref is not None else []) + [0.0])
    if not cands and gate:
        # no regular l=0 / l=2 pattern in the spectrum: the star goes no further. Of the 126 test
        # stars 10 are below RIDGE_MIN, all LEGACY stars with Δν > 110 μHz; with the pmodes ridge as a fallback 7 of
        # them came out right and 3 (KIC 7970740, 8379927, 11772920) wrong, with nothing to tell them apart.
        row = {c: np.nan for c in COLS}
        row.update(star=star, numax=numax, dnu=dnu, regime="weak", n_g=0, ridge="none", ridge_score=ridge_score,
                   time=time.time() - t0, flag="no_ridge", nu_g="", e_nu_g="", coup="", dlnL_g="", alt="", l02_excess="")
        return dict(row, pred=None)
    if cands:
        # δν02 of the pmodes ridge from pmodes itself, unless that sits at one of its limits
        d02_of = lambda c: d02 if (c.get("ref") and d02 is not None and 0.035 * dnu < d02 < 0.2 * dnu) else c["d02"]
        runs = [(c["dnu"], c["eps"], d02_of(c), 0.02 * c["dnu"]) for c in cands]
    elif eps is not None and d02 is not None:
        runs, first = [(dnu, eps, d02, d01 if d01 is not None else 0.02 * dnu)], "pmodes_weak"
    else:
        raise ValueError(f"{star}: no l=0 / l=2 ridge found and no pmodes values given")
    pick = lambda a: ("late" if a["comb"] is not None and a["comb"]["n_in"] >= LATE_MIN
                      and a["comb"]["nll"] < a["nll_free"] + LATE_MARGIN else "free")

    def best(a):                                             # the model a run ends with: (x of the coupling matrix or
        if pick(a) == "late":                                # None, ln L, has g modes)
            return a["comb"]["x"], a["comb"]["nll"], True
        J = (len(a["x_free"]) - 5) // 2
        am = a.get("asym")
        if am is not None and len(am["nu_g"]) and ((J == 0 and a["nll0"] - am["nll"] >= dlnl_g) or (J > 0 and am["nll"] < a["nll_free"] + ASYM_MARGIN)):
            return None, am["nll"], True
        return a["x_free"], a["nll_free"], J > 0

    def wnll(a, lo, hi):
        x_, _, _ = best(a)
        S_ = a["S"]
        k_ = (S_.nu >= lo) & (S_.nu <= hi)
        m_ = (S_.model(x_)[0] if x_ is not None else S_.asym_model(a["asym"]["p"]))[k_]
        return float(S_.nb * np.sum(np.log(m_) + S_.s[k_] / m_))

    n_dnu = pb.range_from_numax(numax, dnu) if n_dnu is None else float(n_dnu)     # νmax ± 1.25 FWHM of the envelope
    A = _fit_id(nu, snr, numax, runs[0][0], runs[0][1], runs[0][2], runs[0][3], star, dlnl_g, dlnl_add, verbose, n_dnu=n_dnu, matrix=matrix)
    which, d_ridge, rough_alt, kind_alt = first, np.nan, np.nan, ""
    if len(runs) > 1:
        # the second ridge is taken only on strong evidence: better by RIDGE_DLNL
        # in ln L with g modes and a smoother l=0 ridge, or by RIDGE_DLNL3 with g modes
        try:
            B = _fit_id(nu, snr, numax, runs[1][0], runs[1][1], runs[1][2], runs[1][3], star, dlnl_g, dlnl_add, False, n_dnu=n_dnu, matrix=matrix)
            lo, hi = max(A["S"].lo, B["S"].lo), min(A["S"].hi, B["S"].hi)
            d_ridge = wnll(B, lo, hi) - wnll(A, lo, hi)       # > 0: the first ridge is right
            rough_alt, kind_alt = B["S"].rough, ("postms" if best(B)[2] else "ms")
            ra = A["S"].rough if np.isfinite(A["S"].rough) else np.inf
            if ((d_ridge < -RIDGE_DLNL and kind_alt == "postms" and B["S"].rough < RIDGE_ROUGH * ra)
                    or (d_ridge < -RIDGE_DLNL3 and kind_alt == "postms")):
                A, which = B, second
        except Exception:
            pass
    S, flags = A["S"], list(A["flags"])
    kind = pick(A)
    x, nll = (A["comb"]["x"], A["comb"]["nll"]) if kind == "late" else (A["x_free"], A["nll_free"])
    J = (len(x) - 5) // 2
    f, zeta, v = (a[0] if a is not None else None for a in S.modes(x))
    K = len(S.n_pi)
    nu_g = x[5:5 + J] * S.dnu
    coup = np.exp(x[5 + J:]) * S.dnu
    order = np.argsort(-nu_g)
    rank = np.empty(J, int)
    rank[order] = np.arange(1, J + 1)
    if kind == "late":
        rank = S.comb(A["comb"]["dpi"], A["comb"]["eps_g"], A["comb"]["q"])[2]
    if J:
        n_p = S.n_pi[np.argmax(v[:K] ** 2, axis=0)]
        n_g = -rank[np.argmax(v[K:] ** 2, axis=0)]
    else:
        n_p, n_g = S.n_pi, np.zeros(K, int)
    asym = A.get("asym")
    dlnl_asym = A["nll0"] - asym["nll"] if asym is not None else np.nan
    if kind == "free" and best(A)[0] is None:
        kind, x, nll = "asym", asym["p"][:5], asym["nll"]
        f, zeta, n_p, n_g, nu_g = asym["f"], asym["zeta"], asym["n_p"], asym["n_g"], asym["nu_g"]
        J = len(nu_g)
        coup, order = np.full(J, np.nan), np.argsort(-nu_g)
    f_model = f.copy()
    if J:
        f = _snap(S, f, zeta, x[:5])
    keep = (f > S.lo) & (f < S.hi)
    l02 = S.l02
    pred = pd.concat([
        pd.DataFrame(dict(l=1, m=0, n_p=n_p[keep], n_g=n_g[keep], nu=f[keep], zeta=zeta[keep], nu_model=f_model[keep])),
        pd.DataFrame(dict(l=0, m=0, n_p=l02["order"], n_g=0, nu=l02["f0"], zeta=0.0)),
        pd.DataFrame(dict(l=2, m=0, n_p=l02["order"] - 1, n_g=0, nu=l02["f2"], zeta=0.0))], ignore_index=True)
    pred["star"] = star
    # is there power at each listed mode? `gain` = ln L a Lorentzian gains at its frequency (gain_maps; the best of a
    # few widths and heights, within SEEN_TOL Δν): for l=1 in the spectrum divided by the l=0 / l=2 model, for l=0 and
    # l=2 in the spectrum divided by the baseline. The list is the whole pattern of the model over the range searched
    # (at low frequency the g modes are close together, so there are many); `seen` marks the modes the data show.
    g0w = [float(np.exp(np.median(S.lnG))) * w_ + S.res_w for w_ in PEAK_W]
    g1 = S.nb * gain_maps(S.nu, S.s / S.fixed, g0w, PEAK_H).max((0, 1))          # × bins per binned point: ln L
    g02 = S.nb * gain_maps(S.nu, S.s / S.base, g0w, PEAK_H).max((0, 1))
    tol = max(int(SEEN_TOL * S.dnu / (S.nu[1] - S.nu[0])), 1)
    idx = np.clip(np.searchsorted(S.nu, pred["nu"].to_numpy()), 0, len(S.nu) - 1)
    pred["gain"] = [float((g1 if l_ == 1 else g02)[max(i - tol, 0):i + tol + 1].max()) for i, l_ in zip(idx, pred["l"])]
    pred["seen"] = pred["gain"] >= SEEN_MIN
    n_l0 = len(S.f0)
    f_lo, f_hi = (S.f0.min(), S.f0.max()) if n_l0 else (S.lo, S.hi)
    inside = (nu_g > f_lo) & (nu_g < f_hi)
    n_ord = max(int(round((f_hi - f_lo) / S.dnu)), 1)
    density = float(inside.sum()) / n_ord
    gains = A["gains"] if kind == "free" else []
    e_g = np.full(J, np.nan)
    if kind == "free":
        for j in range(J):                                   # curvature of ln L in ν_γ, the rest fixed
            h = 0.002
            d = np.zeros(len(x))
            d[5 + j] = h
            c = (S.nll(np.vstack([x + d, x - d])).sum() - 2.0 * nll) / h ** 2
            e_g[j] = S.dnu / np.sqrt(c) if c > 0 else np.nan
        if J and not inside.all():
            flags.append("g_edge")
        if J and np.any((coup < 1.05 * D_BOUNDS[0] * S.dnu) | (coup > 0.95 * D_BOUNDS[1] * S.dnu)):
            flags.append("coup_bound")
    if which == second and len(runs) > 1:
        flags.append("ridge_second")
    if which == "pmodes_weak":
        flags.append("ridge_weak")
    Pin = np.sort(1e6 / nu_g[inside]) if J else np.array([])
    dP = np.diff(Pin)
    regular = bool(len(Pin) >= LATE_MIN and np.all(np.abs(dP / np.median(dP) - 1.0) < LATE_TOL))
    exc = np.r_[l02.loc[l02["cap0"], "free0"].to_numpy(), l02.loc[l02["cap2"], "free2"].to_numpy()]
    join = lambda a, fmt, o=None: ";".join(fmt % v_ for v_ in (np.asarray(a)[o] if o is not None else np.asarray(a))) if len(a) else ""
    cb = A["comb"]
    sel = order[inside[order]] if kind == "late" else order
    row = dict(star=star, numax=numax, dnu=S.dnu, n_dnu=n_dnu, eps=float(S.rad["eps"]), d02=float(np.median(l02["f0"] - l02["f2"])), n_orders=len(S.orders),
               regime="ms" if J == 0 else "postms_early" if (kind == "free" or (kind == "asym" and asym.get("free"))) else "postms_late",
               n_g=int(inside.sum()) if kind == "late" else J, density=density,
               nu_g=join(nu_g, "%.3f", sel), e_nu_g=join(e_g, "%.3f", sel) if kind == "free" else "",
               coup=join(coup, "%.3f", sel) if kind != "asym" else "", dlnL_asym=dlnl_asym, dlnL_g=join(gains, "%.1f", order) if len(gains) == J and kind == "free" else "",
               dlnL=A["nll0"] - nll, dlnL_free=A["nll0"] - A["nll_free"], n_free=(len(A["x_free"]) - 5) // 2,
               dlnL_comb=A["nll0"] - cb["nll"] if cb else np.nan, n_comb=cb["n_in"] if cb else 0,
               dpi=asym["dpi"] if kind == "asym" else cb["dpi"] if cb else float(np.median(dP)) if len(dP) else np.nan,
               eps_g=asym["eps_g"] if kind == "asym" else cb["eps_g"] if cb else np.nan,
               q=asym["q"] if kind == "asym" else cb["q"] if cb else np.nan, q_slope=asym["q_slope"] if kind == "asym" else np.nan,
               dlnL_next=A["next_gain"], ridge=which, ridge_score=ridge_score, dlnL_ridge=d_ridge, rough=S.rough, rough_alt=rough_alt, alt=kind_alt,
               l02_excess=join(np.sort(exc), "%.1f"),
               h1=float(np.exp(x[0])), w1=float(np.exp(x[1])), d01=float(x[2] * S.dnu), d01_slope=float(x[3] * S.dnu),
               d01_curv=float(x[4] * S.dnu), time=time.time() - t0, flag=";".join(flags))
    return dict(row, pred=pred, x=x, S=S, scans=A["scans"], pb=A["pb"], nu_g_arr=nu_g, pi=S.modes(x[:5])[0][0], comb=cb)


def simulate(seed=0, numax=1000.0, dnu=55.0, eps=1.3, d02=4.5, d01=2.0, nu_g=(), coup=(), gamma=1.2, height=25.0,
             res=0.03, n_orders=5):
    """S/B spectrum of a subgiant: l=0 and l=2 on the pattern, l=1 = the p modes of the pattern coupled to g modes
    at nu_g with strengths coup [μHz] (module docstring), Γ = gamma (1 - ζ), equal heights (visibilities 1, 1.5,
    0.5) in a Gaussian envelope, χ² (2 dof) noise. Returns nu, snr, truth (DataFrame l, nu, zeta)."""
    rng = np.random.default_rng(seed)
    env = 0.66 * numax ** 0.88 / 2.355
    n0 = int(round(numax / dnu - eps))
    nu = np.arange(numax - (n_orders + 1.5) * dnu, numax + (n_orders + 1.5) * dnu, res)
    n = np.arange(n0 - n_orders - 3, n0 + n_orders + 4)
    f0 = (n + eps) * dnu
    f1, zeta, _ = coupled(f0 + 0.5 * dnu - d01, np.asarray(nu_g, float), np.asarray(coup, float)) if len(nu_g) \
        else (f0 + 0.5 * dnu - d01, np.zeros(len(n)), None)
    m = np.ones(len(nu))
    rows = []
    for l, fs, v, z in ((0, f0, 1.0, np.zeros(len(n))), (2, f0 - d02, 0.5, np.zeros(len(n))), (1, f1, 1.5, zeta)):
        for f, zz in zip(fs, z):
            G = gamma * (1.0 - zz)
            H = height * v * np.exp(-0.5 * ((f - numax) / env) ** 2) * G / (G + res)
            m += H / (1.0 + 4.0 * ((nu - f) / (G + res)) ** 2)
            rows.append(dict(l=l, nu=f, zeta=zz))
    return nu, m * rng.exponential(1.0, len(nu)), pd.DataFrame(rows)


def plot_fit(r, path=None):
    import matplotlib.pyplot as plt
    S, p = r["S"], r["pb"]
    dnu = S.dnu
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 6.5), gridspec_kw=dict(width_ratios=(1.25, 1)))
    nu, s = p["nu"], p["snr"]
    k = max(int(0.01 * dnu / p["res"]), 1)
    n = len(nu) // k
    nus, ss = nu[:n * k].reshape(n, k).mean(1), s[:n * k].reshape(n, k).mean(1)
    off = (p["rad"]["eps"] - 0.25) * dnu                      # l=0 at a quarter of the width
    x, row = (nus - off) % dnu, np.floor((nus - off) / dnu)
    for q in np.unique(row):
        sel = row == q
        o = np.argsort(x[sel])
        y = off + q * dnu
        ax.pcolormesh(x[sel][o], [y, y + dnu], ss[sel][o][None, :-1], cmap="Greys", vmin=0.5,
                      vmax=np.percentile(ss, 99.7), shading="flat", rasterized=True)
    ech = lambda f: ((f - off) % dnu, off + np.floor((f - off) / dnu) * dnu + 0.5 * dnu)
    pr = r["pred"]
    for l, c in ((0, "#4C72B0"), (2, "#55A868")):
        ax.scatter(*ech(pr.loc[pr["l"] == l, "nu"].to_numpy()), s=34, facecolors="none", edgecolors=c, lw=1.3,
                   label=f"$l={l}$ (smooth ridge)")
    ax.scatter(*ech(r["pi"]), s=30, marker="x", color="0.35", lw=1, label="uncoupled p modes")
    pr = pr[pr["l"] == 1]
    ax.scatter(*ech(pr["nu"].to_numpy()), s=10 + 70 * (1 - pr["zeta"].to_numpy()), color="#C44E52", alpha=0.85,
               label=r"$l=1$ of the model (size $\propto 1-\zeta$)")
    for i, f in enumerate(r["nu_g_arr"]):
        ax.axhline(off + np.floor((f - off) / dnu) * dnu + ((f - off) % dnu), color="#DD8452", lw=0.8, ls="--",
                   label="g modes" if i == 0 else None)
        ax.plot([(f - off) % dnu], [off + np.floor((f - off) / dnu) * dnu + 0.5 * dnu], marker="*", color="#DD8452",
                ms=11, mec="k", mew=0.5, ls="none")
    ax.set_xlim(0, dnu)
    ax.set_ylim(S.lo - 0.5 * dnu, S.hi + 0.5 * dnu)
    ax.set_xlabel(rf"($\nu$ $-$ {off:.1f}) mod {dnu:.2f} ($\mu$Hz)")
    ax.set_ylabel(r"$\nu$ ($\mu$Hz)")
    ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_title(f"{r['star']}   {r['regime']}   $n_g$ = {r['n_g']}   ({r['density']:.2f} per order)\n{r['flag']}",
                 fontsize=9)
    for i, (fg, prof) in enumerate(r["scans"]):
        ax2.plot(prof, fg, lw=0.9, label=f"search {i + 1}")
    ax2.axvline(DLNL_G, color="k", lw=0.6, ls=":")
    for f in r["nu_g_arr"]:
        ax2.axhline(f, color="#DD8452", lw=0.8, ls="--")
    ax2.set_ylim(ax.get_ylim())
    ax2.set_xlabel(r"gain in $\ln L$ of one more g mode at $\nu_\gamma$ (scan)")
    ax2.set_ylabel(r"$\nu_\gamma$ ($\mu$Hz)")
    ax2.legend(fontsize=7)
    short = lambda v: ", ".join(f"{float(x):.1f}" for x in v.split(";")) if v else "-"
    ax2.set_title(rf"$\nu_\gamma$ = {short(r['nu_g'])}" + "\n" + rf"$\delta$ = {short(r['coup'])} $\mu$Hz", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def _one(job):
    import matplotlib
    matplotlib.use("Agg")
    from .spikes import clean_spikes
    star = job["star"]
    try:
        d = pd.read_parquet(job["path"])
        nu = d["freq_uHz"].to_numpy()
        snr, _ = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu"])
        r = find_crossings(nu, snr, job["numax"], job["dnu"], job["eps"], job["d02"], job["d01"], star=star, dlnl_g=job["dlnl_g"],
                           teff=job.get("teff"), dnu_min=job.get("dnu_min"))
        modes = Path(job["out"]) / "modes"
        modes.mkdir(parents=True, exist_ok=True)
        if r["pred"] is None:                                  # weak: no list (an older one would mislead the next step)
            (modes / f"{star}_modes.csv").unlink(missing_ok=True)
            return {c: r[c] for c in COLS}, f"{star}  weak: no regular l=0 / l=2 pattern (score {r['ridge_score']:.1f})  [{r['time']:.1f} s]"
        r["pred"].to_csv(modes / f"{star}_modes.csv", index=False, float_format="%.6g")
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                plot_fit(r, job["plot_path"])
        return {c: r[c] for c in COLS}, (f"{star}  {r['regime']}  n_g={r['n_g']}  ν_γ={r['nu_g']}  dlnL={r['dlnL']:.1f}  "
                                         f"{r['flag']}  [{r['time']:.1f} s]")
    except Exception as e:
        return None, f"{star} FAILED: {e!r}"


def main():
    from . import batch
    from .seedfit import DWARF_DNU
    batch.single_thread_env()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true", help="every star of the pmodes table")
    p.add_argument("--bg-dir", required=True)
    p.add_argument("--bg-fits", default=None, help="background table (default <bg-dir>/background_fits.csv)")
    p.add_argument("--pmodes-csv", required=True)
    p.add_argument("--out", required=True, help="folder for crossings_fits.csv and modes/")
    p.add_argument("--plot-dir", default=None)
    p.add_argument("--dlnl-g", type=float, default=DLNL_G, help="gain in ln L a g mode needs (default %(default)s)")
    p.add_argument("--teff-csv", default=None, help="effective temperatures (columns star or KIC, teff) for the ε prior of the ridge")
    p.add_argument("--dnu-min", type=float, default=DWARF_DNU, help="smallest Δν [μHz] (default %(default)s)")
    p.add_argument("-j", "--jobs", type=int, default=1)
    args = p.parse_args()
    bg_dir, out = Path(args.bg_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    pm = pd.read_csv(args.pmodes_csv).set_index("star")
    stars = list(pm.index) if args.all else [batch.star_name(s) for s in args.stars]
    teff = {}
    if args.teff_csv:
        tt = pd.read_csv(args.teff_csv)
        teff = dict(zip(tt["star" if "star" in tt.columns else "KIC"].map(batch.star_name), tt["teff"].astype(float)))
    jobs = []
    for s in stars:
        f = bg_dir / f"{s}.bg.parquet"
        if s not in pm.index or s not in bg.index or not f.exists():
            print(f"{s}: skipped (no S/B spectrum, background fit or p-mode fit)")
            continue
        q = pm.loc[s]
        if not np.all(np.isfinite([q["dnu"], q["eps"], q["d02"], q["d01"]])):
            print(f"{s}: skipped (p-mode fit incomplete)")
            continue
        if not q["dnu"] > args.dnu_min:
            continue
        jobs.append(dict(star=s, path=str(f), numax=float(bg.loc[s, "numax"]), dnu=float(q["dnu"]), eps=float(q["eps"]),
                         d02=float(q["d02"]), d01=float(q["d01"]), out=str(out), dlnl_g=args.dlnl_g,
                         teff=teff.get(s), dnu_min=args.dnu_min,
                         plot_path=str(Path(args.plot_dir) / f"{s}.png") if args.plot_dir else None))
    print(f"{len(jobs)} stars with Δν > {DWARF_DNU:g} μHz", flush=True)
    csv = out / "crossings_fits.csv"
    rows, failed, dt = batch.run(_one, jobs, args.jobs, save=lambda rows: batch.merge_csv(csv, rows, COLS, sort="numax"))
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv)


if __name__ == "__main__":
    main()
