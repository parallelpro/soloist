"""Fit the asymptotic l=1 mixed-mode parameters (ΔΠ1, ε_g, q, d01, δν_rot) by
maximising the power along the lines the asymptotic relation predicts in the
stretched period echelle.

Project mode (a folder with overview.txt; see soloist.project):

    python -m soloist.gmodes KIC7948268              # print + show figure
    python -m soloist.gmodes KIC7948268 -o fig.png   # save figure
    python -m soloist.gmodes KIC7948268 --update     # write into mixed_asymp/
    python -m soloist.gmodes --all --batch 2         # -> mixed_asymp/
    python -m soloist.gmodes --all --numax-min 45 -j 8

Folder mode (see soloist.batch):

    python -m soloist.gmodes --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --out gmodes \
        --plot-dir gmodes_plot --all --dnu-min 3 --skip-flags dnu_edge -j 8 [--skip-done]

reads bg/<star>.bg.parquet (S/B, harmonic combs removed), νmax from bg/background_fits.csv
and Δν, ε_p, δν02 from the pmodes table (--all: every star in it); writes
gmodes/gmodes_fits.csv (the columns below), gmodes/modes/<star>_modes.csv and
gmodes_plot/<star>.png. The l=0 frequencies are read off the spectrum (no peakbagging).

Inputs in project mode (per star): the background-normalised S/B spectrum
psd_bg/<star>_snr.parquet (soloist.background, harmonic combs removed), Δν / ε_p /
δν02 from p_asymp/p_asymp_fits.csv (soloist.pmodes) and, if the project has one, a
table of fitted l=0 frequencies, peakbag_freqs/<star>/modes_freqs.csv (otherwise the
l=0 peaks are read off the spectrum). fit_mixed() takes plain arrays, so any other
S/B spectrum can be fitted too (soloist.validate does that for the Li et al. 2024
sample).

Model (conventions of stretching.py)
------------------------------------
Dipole mixed modes satisfy tan Θ_p tan Θ_g = q, i.e. they lie on a vertical ridge
of the stretched period

    τ(ν) = 1/ν + ΔΠ1/π arctan( q / tan Θ_p ),   Θ_p = π ( n*(ν) - 1/2 - d01 )
    τ mod ΔΠ1 = ε_g ΔΠ1                         (pure g modes: P = ΔΠ1 (n_g + ε_g))

n*(ν) is the continuous radial order, n*(ν_{n,0}) = n: a smooth pattern
ν_{n,0} = Δν (n + ε_p + α/2 (n - n_max)^2) fitted to the l=0 modes plus their
residuals interpolated between orders. d01 is therefore the offset of the l=1 p
modes from the midpoint between radial modes, in units of Δν, and ε_g is the
Mosser et al. ε_g + 1/2. Rotation splits a mode by m ζ δν_rot, which in τ is a
shift that does not depend on ζ:

    τ_m mod ΔΠ1 = ε_g ΔΠ1 - m δν_rot / ν^2      (m = -1, 0, +1)

so δν_rot is the splitting of the pure g modes (= Ω_core / 4π).

The l=0 / l=2 / l=3 regions are masked with n*(ν); the fit uses numax ± 4 Δν.
The masks scale with Δν but the linewidths do not, so at low Δν the wings of
the l=0 and l=2 modes reach into the l=1 region. A Lorentzian is therefore
fitted to each l=0 and l=2 mode (fit_l02) and the spectrum is divided by their
sum, which is exact for the χ² likelihood when the l=1 amplitudes are divided
too; the fitted l=0 centres also refine n*(ν). Without it the coupling q of
clump stars came out ~0.1 too high and ΔΠ1 one g mode per Δν too low.

Stage 1 -- grid scan of the peak list
    Local maxima of the lightly smoothed S/B above a threshold form a peak list
    (weights ~ sqrt S/B). For every (ΔΠ1, q, d01, δν_rot) on a grid, the weight
    the peaks put on the predicted ridges is computed through a few Fourier
    harmonics of their τ phases -- a matrix product per δν_rot -- for a singlet,
    a doublet and a triplet pattern, maximised over ε_g and normalised by its
    scatter for randomly placed peaks (see coarse_search).

Stage 1b -- polish on the peak list
    The N_SEED best distinct grid points are optimised together (batched adam,
    jax) on a mixture likelihood of the peak list: a peak is either on one of the
    three ridges (von Mises in phase, broader for p-dominated peaks) or unrelated.
    This is cheap and removes the dependence on the grid spacing.
    The candidates for stage 2 are then chosen by alternating between this
    peak-list ranking and a ranking by the (broadened) spectrum likelihood, in
    which the best unpolished grid seeds compete too: with blurred ridges
    (clump stars) the peak-list ranking alone lost the right ΔΠ1 too often.

Stage 2 -- likelihood of the spectrum
    The χ² (2 dof) likelihood of the masked S/B spectrum for

        m(ν) = 1 + H(ν) Σ_m V_m(i) L( τ_m(ν) - ε_g ΔΠ1 ;  Γ(ν) / ζ ν^2 )

    with L a ΔΠ1-periodic Lorentzian, Γ = Γ0 (1 - ζ) + resolution + jitter the
    mixed-mode linewidth, H = H0 env(ν) Γ0 (1 - ζ) / Γ, V_0 = cos²i,
    V_±1 = sin²i / 2 and ζ from the same asymptotic expression. Free: ΔΠ1, ε_g,
    q, d01, δν_rot, H0, Γ0, cos²i, jitter. The best polished candidates are
    optimised with L-BFGS-B (jax gradients), first with broadened ridges, then
    sharp. From the best solution the other rotation readings of the same ridges
    are tried explicitly (the "m=0" ridge may be an m=±1 line; δν_rot off by a
    factor 2), as are the ΔΠ1 aliases with one mixed mode more or less per radial
    order, and a fit without rotation. The highest likelihood wins, except that
    a splitting must beat the non-rotating fit by DLNL_ROT.
    1σ errors are from the Hessian at the optimum: formal errors that do not
    include the alias ambiguity, which the margins and flags below describe.

RGB or clump
    For Δν < DNU_CLUMP the RGB (55-110 s) and the clump (150-400 s) ΔΠ1 ranges are
    fitted separately and the more likely solution is kept; dlnL_range (clump
    minus RGB) is their margin. On Vrard et al. (2016) stars this assigns the
    right range to ~95% of both classes (secondary-clump stars reach Δν ~ 8.8 μHz,
    hence DNU_CLUMP = 9). Clump solutions have δν_rot <= ROT_MAX_CLUMP.
    Clump stars are harder than RGB stars: see the validation numbers below.

--wide (WIDE; the command-line default; --no-wide gives the fit_mixed defaults described above,
which soloist.catalog, soloist.validate and the tests use)
    ΔΠ1 searched over 55-400 s for every star, with no gap and whatever Δν, as two
    overlapping sub-ranges (55-160, 140-400) fitted one after the other (one search
    would let the denser low-ΔΠ1 grid crowd out the high-ΔΠ1 candidates); q in
    0.03-1.0 (coarse grid to 0.75); δν_rot up to 2 μHz with no clump cap.
    80 Kepler red giants (Δν, ε from soloist.pmodes):
        Li+24 RGB (40): ΔΠ1 within 1% for 100% both ways, δν_rot within 20% 100%.
        Mosser+24 clump (40): ΔΠ1 within 1% 60% default -> 48% --wide; with the
        clump cap kept (--wide --rot-max-clump 0.1) 62%. Without the cap, clump
        fits move to δν_rot ~ 0.3-1 μHz (median 11x Mosser's) with a shifted ΔΠ1:
        a splitting comparable to the mixed-mode spacing ΔΠ1 ν² (~0.27 μHz at
        νmax 30) mimics another (ΔΠ1, ε_g). The gap and the q range cost nothing.
        Speed: 1.66 s per star vs 1.23 (same stars, -j 10).

Subgiants and main-sequence stars (regime(), --preset)
    The limits of the fit are red-giant values in μHz (Γ0 <= 0.35, jitter <= 0.03, l=0,2 profiles <= 0.6 / 1.0).
    Above Δν = DWARF_DNU (25 μHz) they scale with Δν instead (Γ0 <= 0.12 Δν, jitter <= 0.004 Δν, l=0 / l=2 <=
    0.12 / 0.15 Δν), the peak list is taken from the spectrum smoothed over 0.004 Δν, and the red-giant flags
    eps_g_odd and rot_fast_clump are not set. The model is the same: the asymptotic relation also describes the
    few avoided crossings of a subgiant (less than one g mode per radial order), where ΔΠ1 and ε_g are not
    separately measured -- any pair that puts the g modes where they are fits -- but the predicted l=1 frequencies
    are what the peakbagging needs (KIC 8524425: 7 of the 9 l=1 modes of Li et al. 2020 inside the window
    within 0.5 μHz, rms 0.13 μHz).
    Is there a mixed-mode pattern at all? dlnL_mixed = the gain of the fitted coupling over the same fit with q at
    its lower bound, where the g modes are (almost) invisible and the l=1 modes are the p modes of the pattern.
    Below max(DLNL_MIXED, MIXED_FRAC dlnL) = max(20, a quarter of the total gain) the star is flagged p_like:
    a main-sequence star, or a subgiant without an avoided crossing in the window. Kepler short cadence (64 LEGACY
    stars, 34 subgiants): dlnL_mixed / dlnL has a median of 0.07 for the LEGACY stars and 0.53 for the subgiants;
    with the stars flagged no_comb, low_snr or few_peaks left out, none of the LEGACY stars and 29 of the
    subgiants count as mixed.
    In the pipeline soloist.modeid decides which stars come here: above Δν = 25 μHz soloist.crossings runs first,
    and this fit is tried from one g mode per radial order and adopted from 1.5 (docstring there). With fewer g
    modes the relation of this module is the wrong tool: the 36 subgiants of Li et al. (2020) have 0.07-0.6 per
    order, and the lists predicted here matched 55% of their l=1 modes within 0.5 μHz.

Likelihood margins (columns of the output; larger = safer)
    dlnL            over a flat spectrum
    dlnL_comb       over the same l=1 power without ridges (smeared in phase)
    dlnL_rot        over the best fit without rotation
    dlnL_alias      over the best refined solution with another ΔΠ1 (dpi_alias)
    dlnL_rot_alias  over the best refined solution with the same ΔΠ1, other δν_rot
    dlnL_range      clump-range minus RGB-range solution (only when both are fitted)
    dlnL_mixed      (Δν > 25 μHz only) over the same fit with q at its lower bound: see Subgiants

Flags
    low_snr      dlnL < DLNL_MIN
    no_comb      dlnL_comb < DLNL_COMB: no resolved mixed-mode pattern (p-like l=1,
                 or modes too dense); ΔΠ1 is not meaningful
    broad        Γ0 at its upper bound: ridges wider than a normal linewidth,
                 treat ΔΠ1 with caution
    eps_g_odd    ε_g more than EPS_G_ODD from its usual value at this Δν
                 (eps_g_trend; 0.75 above Δν ~ 11 μHz, i.e. 0.25 in the Mosser
                 convention): several times more likely to be an alias. RGB only.
    alias        dlnL_alias < DLNL_ALIAS
    rot_alias    dlnL_rot_alias < DLNL_ALIAS
    no_rot       splitting not measured (dlnL_rot < DLNL_ROT, pole-on, or δν_rot
                 within 2σ of zero); δν_rot is then 0 and the inclination nan
    few_peaks    fewer than MIN_PEAKS peaks survived the masks
    p_like       (Δν > 25 μHz only) dlnL_mixed < DLNL_MIXED: no mixed-mode pattern, l=1 are p modes
    dpi_edge / q_bound / d01_bound / rot_bound   optimum on a search bound
    rot_fast_clump  clump-range ΔΠ1 (> 140 s) with δν_rot > 0.15 μHz (ROT_FAST_CLUMP; fast_clump()).
                 Without the clump δν_rot cap (--wide) such solutions are mostly aliases: a splitting
                 comparable to the mixed-mode spacing mimics another (ΔΠ1, ε_g). Against Mosser et al. (2024),
                 1,432 clump stars: ΔΠ1 within 1% for 77-80% of fits with δν_rot < 0.1 μHz
                 or no rotation, 64% at 0.10-0.15, 8-39% above 0.15, where δν_rot is 6-38x Mosser's
                 (whose 99th percentile is 0.14 μHz). A quality flag (ΔΠ1 affected too), not a rotation-only
                 one; gmodes_glitch still refits these stars (a glitch is often read as a fast rotation).

Outputs in project mode (--all, or named stars with --update), in mixed_asymp/ (folder mode: gmodes_fits.csv
with the same columns, modes/ and <plot-dir>/<star>.png):
    mixed_asymp_fits.csv        one row per star
    <rank>_<star>.png           frequency echelle with the predicted mixed modes,
                                stretched period echelle with the m ridges, the
                                ΔΠ1 scan, spectrum + model, collapsed profile
    modes/<star>_modes.csv      predicted l=1 frequencies (m, n_p, n_g, nu, zeta)

Validation (soloist.validate, results in mixed_asymp_validation/)
    RGB, Li, Deheuvels & Ballot (2024), all 2485 stars with spectra:
        ΔΠ1 within 1% of the catalogue for 99.0% (99.5% of the 2258 stars without
        a quality flag; scatter 0.04 s), q to 0.004, ε_g to 0.04, δν_rot to
        0.005 μHz; δν_rot agrees (10% or 0.03 μHz) for 97.3%. The same with Δν, ε
        from soloist.pmodes instead of the catalogue (300 stars): 99.0% and 96.6%.
        The remaining δν_rot disagreements are mostly a factor 2 (doublet read
        as two components of a triplet, or the reverse).
    Vrard et al. (2016), all stars with spectra and Alias = 0 (Δν, ε from soloist.pmodes):
        RGB (1730): ΔΠ1 within 1% for 77%, within 3% for 90%. For the 1209 stars
        also in Li et al. the figure is 86%, the same as Li against Vrard (86%),
        while this work and Li agree for 99%: there the catalogue is the limit.
        For the 521 stars not in Li: 56% (1%), 73% (3%). Agreement drops with
        Δν: 87-90% above 10 μHz, 78% at 8-10, 67% at 7-8, 57% at 6-7, 52% at
        5-6, 14% below 5 μHz, where nearly every star is flagged no_comb.
        Primary clump (3486): 56% (1%), 64% (3%); 89% of the 904 stars without
        a quality flag. The typical miss is the alias ΔΠ1 N/(N+1).
        Secondary clump (562): 71% for Δν < 6 μHz and 80% for Δν >= 6 μHz;
        96% of the stars without a quality flag.
        The clump numbers above predate the l=0,2 profile fit and the wider
        candidate search (RERANK, N_KEEP_CLUMP). With both, on 800 clump
        stars: 58% -> 65% within 1% (72% within 3%), median q 0.40 -> 0.30
        (catalogue 0.28), no_comb 57% -> 38%, unflagged stars 202 (92% right)
        -> 328 (87% right). The RGB numbers are unchanged (600 Li stars: 99.3%;
        all Vrard RGB stars: 77.3%).
        What limits the clump: where Mosser et al. (2024) re-measured a star it
        confirms Vrard's ΔΠ1 in only 59% of the disagreements; simulated clump
        spectra that follow the asymptotic pattern are recovered for 99%, but
        with step-like buoyancy glitches (Cunha et al. 2024, Vrard et al. 2022)
        displacing the periods by ~0.13 ΔΠ1 only for 76%, like the real stars.
    Clump, Mosser et al. (2024), 300 stars: 51% (1%), 60% (3%), 88% without a
        flag; Vrard and Mosser agree with each other within 1% for 78%.
        δν_rot is not reliable for clump stars.
    Speed (--wide: both ΔΠ1 ranges for every star): 2.8 s per star per worker once compiled. A worker compiles
    about 15 spectrum and 8 peak-list size classes, a few seconds each, once: 200 stars on 6 workers took 4.1 s
    per star per worker including them. What keeps it fast, with the model and the search as described:
      - the likelihood arrays are padded to PAD_BUCKETS and the peak list to PEAK_PAD (padded bins have weight 0
        but cost the same; the median star has 2,565 kept bins and 41 peaks);
      - _model computes sin, cos of Θ_p by angle addition from _trig(n*), stored once per star, and sinh, cosh
        from one exp: 6 transcendental functions per bin;
      - coarse_search evaluates the ridge phases by one matrix product.
    The fit is chaotic in the last digits (multi-start L-BFGS-B on a multimodal likelihood): of 188 stars fitted
    twice, the second time with S/B scaled by 1 + 1e-9, ΔΠ1 moved by > 0.1% for 21 and a flag changed for 18
    (none of the first and 2 of the second among the 56 without a quality flag; measured with a slower version
    of the same model and search).
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.optimize import minimize

from .project import ROOT, load_overview
from .spikes import clean_spikes

OUT_DIR = ROOT / "mixed_asymp"
SNR_DIR = ROOT / "psd_bg"
ASYMP_FITS = ROOT / "p_asymp" / "p_asymp_fits.csv"
BG_FITS = SNR_DIR / "background_fits.csv"
FREQS_DIR = ROOT / "peakbag_freqs"
L1_TYPE_CSV = ROOT / "l1_type.csv"

# --- masks (in units of Δν, measured from the l=0 mode) and window
N_DNU = 4.0            # fit window: numax ± N_DNU Δν
MASK_L0 = 0.05         # mask up to this far above l=0
MASK_L2 = 0.07         # mask from this far below l=2
MASK_L3 = (0.19, 0.25) # mask around l=3 (δν03 ~ 0.28 Δν -> x ~ 0.22); None to keep
MODEL_L02 = True       # fit Lorentzians to l=0, l=2 and divide their wings out of the spectrum
L02_WIN = 0.10         # ... fitted from this far below l=2 to this far above l=0 (units of Δν)
L02_MIN_H = 2.0        # ... kept when the fitted height exceeds this (S/B)

# --- stage 1
PEAK_THR = 4.0         # threshold on the 3-bin mean S/B for the peak list
PEAK_SCALES = (3,)     # smoothing widths (bins) of the peak search
PEAK_MAX = 400         # keep at most this many peaks (strongest)
PEAK_PAD = (16, 32, 48, 64, 96, 128, 200, PEAK_MAX)   # the peak list is padded to one of these lengths (polish_candidates)
MIN_PEAKS = 12
N_HARM = 4             # Fourier harmonics of the ridge kernel (width ~ 1/(2 N_HARM + 1) cycle)
N_EPS = 16             # ε_g grid of the scan
CI_DOUBLET, CI_TRIPLET = 0.08, 0.40   # cos²i of the two rotating patterns scanned
DPI_RGB, DPI_CLUMP = (55.0, 110.0), (150.0, 400.0)      # ΔΠ1 search ranges [s]
DNU_CLUMP = 9.0        # below this Δν the clump range is fitted as well (dpi_range=None)
Q_GRID = (0.08, 0.10, 0.12, 0.14, 0.17, 0.20, 0.25, 0.32, 0.40)
D01_GRID = (-0.05, -0.0375, -0.025, -0.0125, 0.0, 0.0125, 0.025, 0.0375, 0.05, 0.0625, 0.075)
ROT_MAX = 1.0          # μHz
ROT_MAX_CLUMP = 0.1    # μHz, for solutions in the clump ΔΠ1 range (their cores rotate slowly)
ROT_FAST_CLUMP = (140.0, 0.15)   # (ΔΠ1 [s], δν_rot [μHz]): flag rot_fast_clump above both (see Flags)
DPI_PHASE_STEP = 0.10  # ΔΠ1 grid step: phase slip across the window, in cycles
ROT_PHASE_STEP = 0.10  # δν_rot grid step: largest ridge displacement, in cycles
DPI_GRID_MAX, ROT_GRID_MAX = 1500, 60   # caps on the grid size
PRED_GRID_MAX = 2_000_000  # cap on the frequency grid of predict_modes (memory: numax ≲ 2 μHz)
PRED_FMIN_FRAC = 0.05      # ... whose lowest frequency is then at least this fraction of the highest
N_SEED = 96            # grid seeds (distinct ΔΠ1 / δν_rot / pattern) polished on the peak list
N_SEED2 = 32           # seeds kept after the first polishing phase
PK_SIGMA = (0.06, 0.035, 0.02)     # ridge width (cycles) per polishing phase
PK_STEPS = 80          # adam steps per phase
PK_GAMMA0 = 0.15       # μHz, radial linewidth assumed when weighting the peaks by ζ
N_KEEP = 6             # polished candidates given a broadened pass on the spectrum
N_KEEP_CLUMP, N_SHARP_CLUMP = 10, 4     # the same two numbers in the clump ΔΠ1 range (blurred ridges, more aliases)
RERANK = True          # choose them by the spectrum likelihood as well as by the peak-list one
RERANK_BROAD = 0.05    # ... evaluated with this extra ridge width (cycles), at the polished parameters
RERANK_SEEDS = 64      # ... and for this many unpolished grid seeds too (the polish can drift off a good one)
N_SHARP = 3            # ... of which the best get the sharp pass
N_ALIAS = 4            # rotation-alias starts tried from the best solution (broadened pass)
N_ALIAS_SHARP = 2      # ... of which the best get the sharp pass

# --- stage 2
BROAD = 0.02           # extra ridge width (cycles) of the first, broadened L-BFGS-B pass
ITER_BROAD, ITER_SHARP = 40, 100   # L-BFGS-B iterations per pass
Q_BOUNDS = (0.03, 0.60)
# --wide: no gap in ΔΠ1, the full range for every Δν, q up to 1, δν_rot up to 2 μHz for every
# solution. The two overlapping sub-ranges are searched separately (one search would let the
# denser low-ΔΠ1 grid crowd out the high-ΔΠ1 candidates) and the more likely fit is kept.
WIDE = dict(dpi_split=((55.0, 160.0), (140.0, 400.0)), q_bounds=(0.03, 1.0),
            q_grid=(0.08, 0.10, 0.12, 0.14, 0.17, 0.20, 0.25, 0.32, 0.40, 0.55, 0.75),
            rot_max=2.0, rot_max_clump=None)
D01_BOUNDS = (-0.10, 0.12)
G0_BOUNDS = (0.03, 0.35)           # μHz, radial-mode linewidth Γ0
JIT_BOUNDS = (0.0, 0.03)           # μHz, extra width: misfit of the asymptotic frequencies
DLNL_MIN = 30.0
DLNL_COMB = 30.0       # the ridges must beat a structureless l=1 power excess by this much
DLNL_ALIAS = 10.0
DLNL_ROT = 25.0        # a splitting must beat the best non-rotating fit by this much
EPS_G_ODD = 0.2        # flag solutions whose ε_g is further than this from eps_g_trend(Δν)

PARAMS = ["dpi", "eps_g", "q", "d01", "rot", "lnH", "lnG0", "ci", "jit"]

# --- subgiants ("Subgiants" in the module docstring). The limits above are red-giant values in μHz;
# above DWARF_DNU they scale with Δν instead. regime() switches them for one fit.
DWARF_DNU = 25.0
DLNL_MIXED = 20.0      # flag p_like below this gain of the fitted coupling over q at its lower bound (dwarfs only)
MIXED_FRAC = 0.25      # ... or below this fraction of dlnL: a main-sequence star gains too (median 72), because a free
                       # coupling also mends the fixed offset d01 of its l=1 p modes, but only 0.07 of dlnL in the
                       # median (90th percentile 0.40 with, 0 of 64 above 0.25 without the stars flagged no_comb);
                       # subgiants gain 0.53 (10th percentile 0.36)
DWARF = dict(g0=(0.05, 0.12), jit=0.004, l02=(0.12, 0.15), l02_start=0.015, peak=0.004)   # g0 lower bound in μHz,
                                                                                         # the rest in units of Δν
_dwarf = False


class regime:
    """Context: the linewidth and jitter limits of a subgiant / main-sequence star (Δν above DWARF_DNU, or
    preset="dwarf") for the fits made inside it; preset="giant" (or a smaller Δν) leaves everything as it is."""

    def __init__(self, dnu, preset="auto"):
        self.on = preset == "dwarf" or (preset == "auto" and dnu > DWARF_DNU)
        self.dnu = float(dnu)

    def __enter__(self):
        global G0_BOUNDS, JIT_BOUNDS, _dwarf
        self.old = (G0_BOUNDS, JIT_BOUNDS, _dwarf)
        if self.on:
            G0_BOUNDS = (DWARF["g0"][0], DWARF["g0"][1] * self.dnu)
            JIT_BOUNDS = (0.0, DWARF["jit"] * self.dnu)
            _dwarf = True
        return self.on

    def __exit__(self, *exc):
        global G0_BOUNDS, JIT_BOUNDS, _dwarf
        G0_BOUNDS, JIT_BOUNDS, _dwarf = self.old
        return False


def fast_clump(dpi, rot):
    """True for clump-range solutions with an implausibly fast core (flag rot_fast_clump)."""
    return (np.asarray(dpi) > ROT_FAST_CLUMP[0]) & (np.asarray(rot) > ROT_FAST_CLUMP[1])


def eps_g_trend(dnu):
    """Typical ε_g (this module's convention) as a function of Δν: the running
    median of the unflagged fits to the Li et al. (2024) RGB sample -- 0.75 above
    Δν ~ 11 μHz, falling to ~0.57 at 6.5 μHz (held constant outside 6.5-18)."""
    return np.interp(dnu, [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 13.0, 15.0, 18.0],
                     [0.565, 0.656, 0.698, 0.720, 0.740, 0.750, 0.754, 0.760, 0.764])


# ----------------------------------------------------------------- p-mode pattern

def alpha_mosser(dnu):
    return 0.015 * dnu ** -0.32


def _smooth_order(nu, rad):
    y = nu / rad["dnu"] - rad["eps"] - rad["nmax"]
    root = np.sqrt(np.clip(1.0 + 2.0 * rad["alpha"] * y, 0.05, None))
    return rad["nmax"] + 2.0 * y / (1.0 + root), 1.0 / (rad["dnu"] * root)


def radial_order(nu, rad):
    """Continuous radial order n*(ν) and dn*/dν; rad = dict(dnu, eps, alpha, nmax
    [, f0, r0]). The smooth pattern ν_{n,0} = Δν (n + ε + α/2 (n - n_max)^2) is
    corrected by the residuals r0 of the measured l=0 modes f0, interpolated
    linearly between them and held constant outside, so n*(f0) is an integer."""
    n, dn = _smooth_order(nu, rad)
    if rad.get("f0") is not None and len(rad["f0"]):
        n = n - np.interp(nu, rad["f0"], rad["r0"]) * dn
    return n, dn


def radial_freq(n, rad):
    """Smooth-pattern l=0 frequency of (possibly fractional) order n."""
    return rad["dnu"] * (n + rad["eps"] + 0.5 * rad["alpha"] * (n - rad["nmax"]) ** 2)


def locate_radial(nu, snr, rad, numax, n_dnu=N_DNU, search=0.045, min_height=3.0):
    """l=0 frequencies read off the spectrum: per order, the maximum of the S/B
    smoothed over 0.012 Δν within ±search Δν of the predicted position."""
    dnu = rad["dnu"]
    res = np.median(np.diff(nu))
    k = max(int(round(0.012 * dnu / res)) | 1, 3)
    sm = np.convolve(snr, np.ones(k) / k, mode="same")
    n_lo = int(np.ceil((numax - (n_dnu + 0.5) * dnu) / dnu - rad["eps"]))
    n_hi = int(np.floor((numax + (n_dnu + 0.5) * dnu) / dnu - rad["eps"]))
    out = []
    for n in range(n_lo, n_hi + 1):
        f0 = radial_freq(n, rad)
        i0, i1 = np.searchsorted(nu, [f0 - search * dnu, f0 + search * dnu])
        if i1 - i0 < 3:
            continue
        j = i0 + int(np.argmax(sm[i0:i1]))
        if sm[j] > min_height and i0 < j < i1 - 1:      # an interior maximum
            out.append(nu[j])
    return np.array(out)


def fit_radial(f0, rad, numax):
    """Refit the smooth l=0 pattern and store the residuals for radial_order().

    >= 6 modes over >= 5 orders: (Δν, ε, α); >= 3 modes: (Δν, ε) with α kept;
    2 modes: ε only. n_max stays the reference order of the input pattern."""
    base = {k: rad[k] for k in ("dnu", "eps", "alpha", "nmax")}
    f0 = np.sort(np.asarray(f0, float))
    n = np.round(_smooth_order(f0, base)[0])
    ok = np.abs(f0 - radial_freq(n, base)) < 0.08 * base["dnu"]
    f0, n = f0[ok], n[ok]
    out = dict(base)
    if len(f0) >= 3 and np.ptp(n) >= 2:
        u = n - base["nmax"]
        w = np.exp(-0.5 * ((f0 - numax) / (3.0 * base["dnu"])) ** 2) + 0.2
        if len(f0) >= 6 and np.ptp(n) >= 5:
            c2, c1, c0 = np.polyfit(u, f0, 2, w=w)
            alpha = float(np.clip(2.0 * c2 / c1, -0.005, 0.03))
        else:
            alpha = base["alpha"]
        c1, c0 = np.polyfit(u + 0.5 * alpha * u * u, f0, 1, w=w)
        if abs(c1 / base["dnu"] - 1.0) < 0.05:
            out.update(dnu=float(c1), eps=float(c0 / c1 - base["nmax"]), alpha=alpha)
    elif len(f0) >= 2:
        out["eps"] = base["eps"] + float(np.median(f0 - radial_freq(n, base))) / base["dnu"]
    r0 = f0 - radial_freq(n, out)
    ok = np.abs(r0) < 0.03 * out["dnu"]                  # a misidentified peak, not a glitch
    return dict(out, f0=f0[ok], r0=r0[ok], n_l0=int(ok.sum()))


def fit_l02(nu, snr, ns, rad, d02, numax, n_dnu=N_DNU):
    """Limit spectrum of the l=0 and l=2 modes. Per radial order one Lorentzian
    each (frequency, height, width) is fitted with the χ² 2-dof likelihood to the
    stretch from L02_WIN Δν below l=2 to L02_WIN Δν above l=0. The masks scale
    with Δν but the linewidths do not, so at low Δν the wings of these modes
    reach into the l=1 region with heights comparable to the mixed modes.

    Returns b(ν) = 1 + Σ Lorentzians, the fitted l=0 frequencies and the median
    fitted δν02 (nan when fewer than three orders have both modes)."""
    dnu = rad["dnu"]
    res = float(np.median(np.diff(nu)))
    b = np.ones_like(nu)
    f0s, d02s = [], []
    n_lo = int(np.ceil(np.interp(numax - (n_dnu + 0.5) * dnu, nu, ns)))
    n_hi = int(np.floor(np.interp(numax + (n_dnu + 0.5) * dnu, nu, ns)))
    k = max(int(round(0.012 * dnu / res)) | 1, 3)
    sm = np.convolve(snr, np.ones(k) / k, mode="same")
    g0_hi, g2_hi = min(0.6, 0.12 * dnu), min(1.0, 0.20 * dnu)
    w0_start, w2_start = min(0.15, 0.7 * g0_hi), min(0.25, 0.7 * g2_hi)
    if _dwarf:                                              # linewidths of several μHz (regime)
        g0_hi, g2_hi = DWARF["l02"][0] * dnu, DWARF["l02"][1] * dnu
        w0_start = w2_start = DWARF["l02_start"] * dnu
    for n in range(n_lo, n_hi + 1):
        c0 = float(np.interp(n, ns, nu))
        c2 = c0 - d02
        i0, i1 = np.searchsorted(nu, [c2 - L02_WIN * dnu, c0 + L02_WIN * dnu])
        if i1 - i0 < 20:
            continue
        x, y = nu[i0:i1], snr[i0:i1]

        def nll(p):
            m = (1.0 + np.exp(p[1]) / (1.0 + ((x - p[0]) / (0.5 * np.exp(p[2]))) ** 2)
                 + np.exp(p[4]) / (1.0 + ((x - p[3]) / (0.5 * np.exp(p[5]))) ** 2))
            return float(np.sum(np.log(m) + y / m))

        h = [max(float(sm[i0:i1][np.abs(x - c) < 0.03 * dnu].max()) - 1.0, 0.5) for c in (c0, c2)]
        p0 = [c0, np.log(h[0]), np.log(w0_start), c2, np.log(h[1]), np.log(w2_start)]
        bounds = [(c0 - 0.04 * dnu, c0 + 0.04 * dnu), (np.log(0.05), np.log(1e4)), (np.log(0.05), np.log(g0_hi)),
                  (c2 - 0.05 * dnu, c2 + 0.05 * dnu), (np.log(0.05), np.log(1e4)), (np.log(0.08), np.log(g2_hi))]
        p = minimize(nll, p0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=60)).x
        H0, H2 = np.exp(p[1]), np.exp(p[4])
        if H0 > L02_MIN_H:
            b += H0 / (1.0 + ((nu - p[0]) / (0.5 * np.exp(p[2]))) ** 2)
            f0s.append(p[0])
        if H2 > L02_MIN_H:
            b += H2 / (1.0 + ((nu - p[3]) / (0.5 * np.exp(p[5]))) ** 2)
            if H0 > L02_MIN_H:
                d02s.append(p[0] - p[3])
    return b, np.array(f0s), float(np.median(d02s)) if len(d02s) >= 3 else np.nan


# ------------------------------------------------------------------------ stage 1

def find_peaks(nu, snr, keep, thr=PEAK_THR, n_max=PEAK_MAX, scales=PEAK_SCALES):
    """Peak list: local maxima of the S/B smoothed over n bins, for every n in
    scales, above the threshold of equal significance (thr applies to n = 3).
    Peaks found at several scales, or closer than half the smoothing width, are
    merged, keeping the most significant. Returns indices and equivalent 3-bin
    heights 1 + z / sqrt(3), with z = (mean - 1) sqrt(n)."""
    idx, z, half = [], [], []
    for n in scales:
        sm = np.convolve(snr, np.ones(n) / n, mode="same")
        i = np.arange(1, len(sm) - 1)
        zn = (sm - 1.0) * np.sqrt(n)
        pk = i[(sm[i] > sm[i - 1]) & (sm[i] >= sm[i + 1]) & (zn[i] > (thr - 1.0) * np.sqrt(3.0)) & keep[i]]
        idx.append(pk); z.append(zn[pk]); half.append(np.full(len(pk), n // 2 + 1))
    idx, z, half = np.concatenate(idx), np.concatenate(z), np.concatenate(half)
    if len(scales) > 1:
        taken = np.zeros(len(snr), bool)
        sel = []
        for j in np.argsort(z)[::-1]:
            if not taken[idx[j]]:
                sel.append(j)
                taken[max(idx[j] - half[j], 0):idx[j] + half[j] + 1] = True
        sel = np.array(sel, int)
        idx, z = idx[sel], z[sel]
    if len(idx) > n_max:
        top = np.argsort(z)[-n_max:]
        idx, z = idx[top], z[top]
    order = np.argsort(idx)
    return idx[order], 1.0 + z[order] / np.sqrt(3.0)


def _g(ns, q, d01):
    """arctan(q / tan Θ_p) / π up to an integer (branch-safe)."""
    th = np.pi * (ns - 0.5 - d01)
    return np.arctan2(q * np.cos(th), np.sin(th)) / np.pi


def make_grids(nu_lo, nu_hi, dpi_ranges, rot_max):
    """ΔΠ1 grid (one stretch per range; the step keeps the phase slip across the
    window at DPI_PHASE_STEP) and δν_rot grid."""
    P_lo, P_hi = 1e6 / nu_hi, 1e6 / nu_lo
    # grid size at the nominal step; coarsen if it exceeds DPI_GRID_MAX (low numax:
    # the polish stage makes up for it, and such combs are rarely resolved anyway)
    n = sum((P_hi - P_lo) * (1.0 / lo - 1.0 / hi) / DPI_PHASE_STEP for lo, hi in dpi_ranges)
    phase_step = DPI_PHASE_STEP * max(1.0, n / DPI_GRID_MAX)
    dpi = []
    for lo, hi in dpi_ranges:
        x = lo
        while x <= hi:
            dpi.append(x)
            x += phase_step * x * x / (P_hi - P_lo)
    dpi = np.array(dpi)
    step = ROT_PHASE_STEP * dpi.min() / (P_hi ** 2 * 1e-6)
    n_rot = int(np.clip(np.ceil(rot_max / step), 10, ROT_GRID_MAX))
    return dpi, np.linspace(0.0, rot_max, n_rot + 1)


def coarse_search(nu_pk, w_pk, ns_pk, dpi_grid, rot_grid, q_grid=Q_GRID, d01_grid=D01_GRID,
                  n_harm=N_HARM, n_eps=N_EPS):
    """Power of the peak list along the predicted ridges, on the whole grid.

    With φ_i = τ_i / ΔΠ1 the phase of peak i, the weight collected by a ridge at
    phase ε, seen through a kernel of n_harm Fourier harmonics, is

        T(ε) = Σ_k Re[ S_k e^{-2πikε} ],
        S_k  = Σ_i w_i e^{2πikφ_i} ( c + (1 - c) cos(2πk δν_rot / ν_i² ΔΠ1) )

    where c = cos²i mixes the m=0 line and the m=±1 pair. S_k is linear in the
    peak weights, so every (ΔΠ1, δν_rot) x (q, d01) combination is one matrix
    product; ε is maximised on n_eps points with an inverse FFT. T is divided by
    its standard deviation for randomly placed peaks, which makes the patterns
    (0: singlet, 1: doublet c = CI_DOUBLET, 2: triplet c = CI_TRIPLET) comparable.

    Returns Z [3, n_rot, D] (maximised over q, d01, ε; the singlet only at
    rot index 0), the index of the best (q, d01) pair, the best ε, and the pairs.
    """
    D, R = len(dpi_grid), len(rot_grid)
    P = 1e6 / nu_pk
    inv = (1.0 / dpi_grid)[:, None]
    ph = (P[None, :] * inv) % 1.0                           # [D, N] cycles
    shc = 2.0 * np.pi * (P * P * 1e-6)[None, :] * inv       # rad per μHz of δν_rot
    qd = [(q, d) for q in q_grid for d in d01_grid]
    G = np.array([_g(ns_pk, q, d) for q, d in qd])          # [QD, N]
    ks = np.arange(1, n_harm + 1)
    E = [np.exp(2j * np.pi * k * ph).astype(np.complex64) for k in ks]
    A = [np.ascontiguousarray((w_pk[None, :] * np.exp(2j * np.pi * k * G)).T.astype(np.complex64))
         for k in ks]                                       # [N, QD]
    w2 = (w_pk * w_pk).astype(np.float32)
    W2 = float(w2.sum())
    rows = np.arange(D)
    # T(ε) on the n_eps phases as one real matrix product, T = (2/n_eps) Σ_k [Re S_k cos 2πkε + Im S_k sin 2πkε]:
    # the inverse FFT of the harmonics (same values to float32 rounding) at 0.4 of the cost,
    # and linear in S, so the doublet / triplet mixtures are formed from T directly.
    ang = 2.0 * np.pi * np.outer(ks, np.arange(n_eps) / n_eps)
    M = (np.concatenate([np.cos(ang), np.sin(ang)]) * (2.0 / n_eps)).astype(np.float32)   # [2 n_harm, n_eps]
    X = np.empty((D * len(qd), 2 * n_harm), np.float32)

    def synth(S):
        for i, Sk in enumerate(S):
            X[:, i], X[:, n_harm + i] = Sk.real.ravel(), Sk.imag.ravel()
        return (X @ M).reshape(D, -1)

    def best(T, var):
        j = T.argmax(axis=1)
        return T[rows, j] * (0.5 * n_eps) / np.sqrt(var), j // n_eps, (j % n_eps) / n_eps

    Z = np.full((3, R, D), -np.inf, np.float32)
    IQ = np.zeros((3, R, D), np.int32)
    EP = np.zeros((3, R, D), np.float32)
    S0 = [E[i] @ A[i] for i in range(n_harm)]               # [D, QD]
    T0 = synth(S0)
    Z[0, 0], IQ[0, 0], EP[0, 0] = best(T0, np.full(D, 0.5 * n_harm * W2))
    T = np.empty_like(T0)
    for ir in range(1, R):
        c1 = np.cos(rot_grid[ir] * shc).astype(np.float32)
        c_prev, c_k = np.ones_like(c1), c1
        S1, V1, V2 = [], [], []
        for i in range(n_harm):
            S1.append((c_k * E[i]) @ A[i])
            V1.append(c_k @ w2)
            V2.append((c_k * c_k) @ w2)
            c_prev, c_k = c_k, 2.0 * c1 * c_k - c_prev      # cos((k+1) x)
        T1 = synth(S1)
        for ip, c in ((1, CI_DOUBLET), (2, CI_TRIPLET)):
            np.multiply(T1, np.float32(1.0 - c), out=T)     # T of c S0 + (1 - c) S1
            T += np.float32(c) * T0
            var = 0.5 * sum(c * c * W2 + 2.0 * c * (1.0 - c) * V1[i] + (1.0 - c) ** 2 * V2[i]
                            for i in range(n_harm))
            Z[ip, ir], IQ[ip, ir], EP[ip, ir] = best(T, var)
    return Z, IQ, EP, qd


def pick_candidates(Z, IQ, EP, qd, dpi_grid, rot_grid, n_cand=N_SEED):
    """Greedy top-z grid points; a pick blocks its neighbours (one grid step in
    ΔΠ1 and δν_rot) of the same pattern."""
    free = np.isfinite(Z)
    cands = []
    for o in np.argsort(Z, axis=None)[::-1]:
        ih, ir, idp = np.unravel_index(o, Z.shape)
        if not free[ih, ir, idp]:
            continue
        free[ih, max(ir - 1, 0):ir + 2, max(idp - 1, 0):idp + 2] = False
        q, d01 = qd[IQ[ih, ir, idp]]
        cands.append(dict(idp=int(idp), ir=int(ir), hyp=int(ih), z=float(Z[ih, ir, idp]),
                          dpi=float(dpi_grid[idp]), rot=float(rot_grid[ir]), q=float(q),
                          d01=float(d01), eps_g=float(EP[ih, ir, idp])))
        if len(cands) >= n_cand:
            break
    return cands


# ----------------------------------------------------- stage 1b: peak-list polish

def _pk_nll(theta, P, ns, dns, w, sig0):
    """Minus the log-likelihood of the peak list as a mixture of ridge peaks
    (von Mises around the three m lines, weights from the inclination; wider for
    p-dominated peaks, whose ζ makes them broad in τ) and unrelated peaks
    (uniform in phase)."""
    dpi, eps_g, q, d01, rot, ci, f = theta
    th = jnp.pi * (ns - 0.5 - d01)
    sn, cs = jnp.sin(th), jnp.cos(th)
    inv_zeta = 1.0 + dpi * 1e6 / (P * P) * dns * q / (sn * sn + q * q * cs * cs)
    fw = PK_GAMMA0 * (1.0 - 1.0 / inv_zeta) * P * P * 1e-6 * inv_zeta / dpi
    kap = 1.0 / ((2.0 * jnp.pi) ** 2 * (sig0 ** 2 + (fw / 2.355) ** 2))
    phi0 = P / dpi + jnp.arctan2(q * cs, sn) / jnp.pi - eps_g
    sh = rot * P * P * 1e-6 / dpi
    norm = jax.scipy.special.i0e(kap)

    def K(phi):
        return jnp.exp(kap * (jnp.cos(2.0 * jnp.pi * phi) - 1.0)) / norm

    dens = (1.0 - f) + f * (ci * K(phi0) + 0.5 * (1.0 - ci) * (K(phi0 + sh) + K(phi0 - sh)))
    return -jnp.sum(w * jnp.log(dens))


@jax.jit
def _pk_polish(theta0, scale, lo, hi, P, ns, dns, w, sig0, lr):  # scale, hi: one row per start
    """PK_STEPS of adam on every row of theta0 at once (rows are independent
    starts); returns the best point visited per row and its value."""
    def value(u, t0, sc, hi_row):
        return _pk_nll(jnp.clip(t0 + u * sc, lo, hi_row), P, ns, dns, w, sig0)

    vg = jax.vmap(jax.value_and_grad(value))
    b1, b2 = 0.9, 0.999

    def body(carry, k):
        u, m, v, bu, bv = carry
        val, g = vg(u, theta0, scale, hi)
        better = val < bv
        bu = jnp.where(better[:, None], u, bu)
        bv = jnp.where(better, val, bv)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = u - lr * (m / (1 - b1 ** (k + 1))) / (jnp.sqrt(v / (1 - b2 ** (k + 1))) + 1e-8)
        return (u, m, v, bu, bv), None

    z = jnp.zeros_like(theta0)
    (u, _, _, bu, bv), _ = jax.lax.scan(body, (z, z, z, z, jnp.full(theta0.shape[0], jnp.inf)),
                                        jnp.arange(PK_STEPS))
    return jnp.clip(theta0 + bu * scale, lo, hi), bv


def polish_candidates(cands, nu_pk, ns_pk, dns_pk, w_pk, scale, dpi_step, lo, hi, rot_step,
                      n_seed=N_SEED, rot_cap=None):
    """Optimise (ΔΠ1, ε_g, q, d01, δν_rot, cos²i, f) of every seed on the peak
    list, narrowing the ridge phase by phase. Returns [n, 7] and the final NLL,
    best first. Arrays are padded to fixed shapes so this compiles once."""
    th = np.zeros((n_seed, 7))
    for i in range(n_seed):
        c = cands[min(i, len(cands) - 1)]
        ci0, rot0 = {0: (0.85, 0.5 * rot_step), 1: (CI_DOUBLET, c["rot"]),
                     2: (CI_TRIPLET, c["rot"])}[c["hyp"]]
        th[i] = [c["dpi"], c["eps_g"], c["q"], c["d01"], rot0, ci0, 0.5]
    n = len(nu_pk)
    npad = next(b for b in PEAK_PAD if b >= n)              # a few shapes (the median star has ~40 peaks)
    pad = lambda a, fill: jnp.asarray(np.r_[a, np.full(npad - n, fill)])
    args = (pad(1e6 / nu_pk, 1e6 / nu_pk[-1]), pad(ns_pk, ns_pk[-1]), pad(dns_pk, dns_pk[-1]), pad(w_pk, 0.0))
    cands = [cands[min(i, len(cands) - 1)] for i in range(n_seed)]
    sc = np.tile(scale, (n_seed, 1))
    sc[:, 0] = dpi_step(th[:, 0])                           # the ΔΠ1 step grows as ΔΠ1²
    hi = np.tile(hi, (n_seed, 1))
    if rot_cap is not None:                                 # δν_rot bound of each seed (its ΔΠ1)
        hi[:, 4] = np.minimum(hi[:, 4], rot_cap(th[:, 0]))
    sc, lo, hi = jnp.asarray(sc), jnp.asarray(lo), jnp.asarray(hi)
    th, val = _pk_polish(jnp.asarray(th), sc, lo, hi, *args, PK_SIGMA[0], 0.15)
    keep = np.argsort(np.asarray(val))[:N_SEED2]            # the rest never catch up
    th, sc, hi, cands = th[keep], sc[keep], hi[keep], [cands[i] for i in keep]
    for sig0, lr in zip(PK_SIGMA[1:], (0.08, 0.04)):
        th, val = _pk_polish(th, sc, lo, hi, *args, sig0, lr)
    th, val = np.asarray(th), np.asarray(val)
    order = np.argsort(val)
    return th[order], val[order], [cands[i] for i in order]


# ------------------------------------------------------------------------ stage 2

def _trig(ns):
    """sin, cos of π (n* - 1/2): the parameter-free part of Θ_p, computed once per star (_model's trig)."""
    return jnp.sin(jnp.pi * (ns - 0.5)), jnp.cos(jnp.pi * (ns - 0.5))


def _model(theta, nu, ns, dns, env, broad, res, shift0=0.0, shift1=0.0, trig=None):
    """Model S/B, ζ and the three ridge phases (cycles) at every frequency bin.

    shift0, shift1: extra phase offsets (cycles, scalars or per-bin arrays) of the m=0 and the
    m=±1 ridges -- a shift δ of the pure g-mode frequency moves its ridge by δ P² 1e-6 / ΔΠ1
    (soloist.gmodes_mag: magnetic shifts). Zero here.
    trig = _trig(ns), if already computed (the likelihood passes it: with the angle-addition formulae and
    sinh, cosh from one exp, a bin costs 6 transcendental functions instead of 9; the values are the same
    to rounding)."""
    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit = theta
    P = 1e6 / nu
    sA, cA = _trig(ns) if trig is None else trig
    sB, cB = jnp.sin(jnp.pi * d01), jnp.cos(jnp.pi * d01)
    sn, cs = sA * cB - cA * sB, cA * cB + sA * sB           # sin, cos of Θ_p = π (n* - 1/2 - d01)
    inv_zeta = 1.0 + dpi * nu * nu * 1e-6 * dns * q / (sn * sn + q * q * cs * cs)
    zeta = 1.0 / inv_zeta
    G0 = jnp.exp(lnG0)
    gam = G0 * (1.0 - zeta) + res + jit
    wphi = jnp.clip(gam * P * P * 1e-6 * inv_zeta / dpi + broad, 1e-4, 3.0)
    amp = jnp.exp(lnH) * env * G0 * (1.0 - zeta) / gam
    phi0 = P / dpi + jnp.arctan2(q * cs, sn) / jnp.pi - eps_g
    sh = rot * P * P * 1e-6 / dpi
    a = 0.5 * jnp.pi * wphi
    e = jnp.exp(a)
    sha, cha = 0.5 * (e - 1.0 / e), 0.5 * (e + 1.0 / e)
    pref = a * sha * cha                                    # = a sinh(2a) / 2: wrapped Lorentzian, FWHM wphi
    sa2 = sha * sha

    def L(phi):
        return pref / (sa2 + jnp.sin(jnp.pi * phi) ** 2)

    m = 1.0 + amp * (ci * L(phi0 + shift0) + 0.5 * (1.0 - ci) * (L(phi0 + sh + shift1) + L(phi0 - sh + shift1)))
    return m, zeta, phi0, sh


def _nll(theta, nu, s, ns, dns, env, wt, sA, cA, broad, res):
    """Minus the χ² (2 dof) log-likelihood of the spectrum; the arguments after theta are the `data` list of
    prepare_spectrum (sA, cA = _trig(ns))."""
    m = _model(theta, nu, ns, dns, env, broad, res, trig=(sA, cA))[0]
    return jnp.sum(wt * (jnp.log(m) + s / m))


_nll_vg = jax.jit(jax.value_and_grad(_nll))
_nll_hess = jax.jit(jax.hessian(_nll))
_nll_batch = jax.jit(jax.vmap(_nll, in_axes=(0,) + (None,) * 10))

PAD_BUCKETS = (512, 4096, 1024)    # likelihood arrays are padded to a multiple of 512 bins up to 4096, of 1024 above:
                                   # jit compiles once per size class (~15 classes; one bucket of 4096 would pad
                                   # the median star's 2,565 kept bins to 4,096: 62% extra work)


def _pad(arrs, fill):
    """Pad to the next size class (PAD_BUCKETS) so jit compiles once per class."""
    n = len(arrs[0])
    small, limit, large = PAD_BUCKETS
    step = small if n <= limit else large
    npad = step * int(np.ceil(n / step))
    return [jnp.asarray(np.r_[a, np.full(npad - n, f)]) for a, f in zip(arrs, fill)]


NFEV = [0]              # likelihood evaluations so far (for profiling)


def refine(cand, data, bounds, scale, res, stages=(BROAD, 0.0), maxiter=ITER_SHARP):
    """L-BFGS-B from one start, one pass per entry of stages (extra ridge width)."""
    lo, hi = bounds
    x = np.clip(np.array(cand, float), lo + 1e-9, hi - 1e-9)
    val = np.inf
    for broad in stages:
        x0 = x.copy()

        def f(u):
            v, g = _nll_vg(jnp.asarray(x0 + u * scale), *data, broad, res)
            return float(v), np.asarray(g) * scale

        out = minimize(f, np.zeros(len(x)), jac=True, method="L-BFGS-B",
                       bounds=list(zip((lo - x0) / scale, (hi - x0) / scale)),
                       options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter), ftol=1e-8))
        x = np.clip(x0 + out.x * scale, lo, hi)
        val = out.fun
        NFEV[0] += out.nfev
    return x, float(val)


def shift_centre(theta, rho, numax):
    """theta with the m=0 ridge moved onto the line shifted by rho/ν² (rho in
    μHz, signed): the shift is linearised in the period around numax and absorbed
    into ΔΠ1 and ε_g."""
    t = np.array(theta, float)
    P_c, k = 1e6 / numax, rho * 1e-6 / theta[0]
    t[0] = 1.0 / (1.0 / theta[0] + 2.0 * k * P_c)
    t[1] = theta[1] + k * P_c ** 2
    return t


def rotation_aliases(theta, data, res, numax, rot_grid, rot_max, n_out=N_ALIAS, broad=BROAD):
    """Starts in the other rotation basins of a solution.

    The ridge found as m=0 may really be the m=±1 line of a wider multiplet, or
    two ridges read as a doublet may be m=0 and m=±1 of a triplet (δν_rot off by
    a factor 2). With the other parameters fixed, scan δν_rot, the inclination
    and a shift s of the multiplet centre by s·δν_rot (s = 0, ±1/2, ±1; the shift
    δν_rot/ν² is linearised in the period around numax and absorbed into ΔΠ1 and
    ε_g) and return the best n_out distinct (δν_rot, s) points.
    """
    rot0 = theta[4]
    step = 0.5 * (rot_grid[1] - rot_grid[0])
    rots = np.arange(step, rot_max + step / 2, step)
    if len(rots) == 0:
        return []
    rows, meta = [], []
    for r in rots:
        for sft in (0.0, 0.5, -0.5, 1.0, -1.0):
            for ci in (0.1, 0.45, 0.85):
                t = shift_centre(theta, sft * r, numax)
                t[4], t[7] = r, ci
                rows.append(t); meta.append((r, sft))
    rows = np.array(rows)
    vals = _batch_nll(rows, data, broad, res)
    out = []
    for i in np.argsort(vals):
        r, sft = meta[i]
        if sft == 0 and abs(r - rot0) < 3 * step:          # the solution itself
            continue
        if any(abs(r - a) < 3 * step and sft == b for a, b, _ in out):
            continue
        out.append((r, sft, rows[i]))
        if len(out) >= n_out:
            break
    return [t for _, _, t in out]


def _batch_nll(rows, data, broad, res):
    """NLL of many parameter vectors at once (fixed chunk shape: one jit)."""
    rows = np.asarray(rows, float)
    vals = []
    for i in range(0, len(rows), 256):
        chunk = rows[i:i + 256]
        pad = np.concatenate([chunk, np.repeat(chunk[-1:], 256 - len(chunk), axis=0)])
        vals.append(np.asarray(_nll_batch(jnp.asarray(pad), *data, broad, res))[:len(chunk)])
    return np.concatenate(vals)


def order_aliases(theta, data, res, numax, dnu, lo, hi, broad=BROAD):
    """Starts at the ΔΠ1 aliases with one mixed mode more or less per radial
    order, ΔΠ1 N / (N ± 1) with N = Δν / (ΔΠ1 νmax²). They mimic the pattern
    around the p-dominated modes with a different q and d01 (the usual trap for
    clump stars), so ε_g is rescanned for the fitted and for typical (q, d01)."""
    out = []
    for sgn in (1.0, -1.0):
        dpi = 1.0 / (1.0 / theta[0] + sgn * numax ** 2 * 1e-6 / dnu)
        if not lo[0] < dpi < hi[0]:
            continue
        q_typ = 0.15 if dpi < DPI_CLUMP[0] else 0.30
        rows = []
        for q in (theta[2], q_typ):
            for d01 in (theta[3], 0.03):
                for e in np.arange(N_EPS) / N_EPS:
                    t = np.array(theta, float)
                    t[0], t[1], t[2], t[3] = dpi, e, q, d01
                    rows.append(t)
        out.append(rows[int(np.argmin(_batch_nll(rows, data, broad, res)))])
    return out


# ------------------------------------------------------------------------- driver

def prepare_spectrum(nu, snr, numax, dnu, eps, d02, alpha=None, l0=None, refine_l0=True,
                     n_dnu=N_DNU, mask_l3=MASK_L3, star="star", _prep=None):
    """The part of fit_mixed before the search: radial pattern n*(ν), l=0,2 profiles, masks and
    the padded arrays of the spectrum likelihood. Returns a dict (res, rad, ns, dns, bg, d02,
    prep, snr_obs, snr = S/B relative to the l=0,2 profiles, keep, env_sig, data); data = [ν, S/B, n*, dn*/dν,
    envelope, weights, sin π(n* - 1/2), cos π(n* - 1/2)] of the kept bins, padded (weight 0): the arguments of
    _nll after theta."""
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)
    res = float(np.median(np.diff(nu)))
    if _prep is not None:                                # pattern and l=0,2 profiles of an earlier call
        rad, ns, dns, bg, d02 = _prep
    else:
        rad = dict(dnu=float(dnu), eps=float(eps), nmax=float(numax / dnu - eps),
                   alpha=float(alpha_mosser(dnu) if alpha is None else alpha))
        if l0 is not None:
            rad = fit_radial(l0, rad, numax)
        elif refine_l0:
            for _ in range(2):                           # second pass from the refitted pattern
                rad = fit_radial(locate_radial(nu, snr, rad, numax, n_dnu), rad, numax)
        else:
            rad = dict(rad, f0=None, r0=None, n_l0=0)
        ns, dns = radial_order(nu, rad)
        bg = np.ones_like(nu)
        if MODEL_L02:
            # the l=0, l=2 profiles; their fitted centres also pin the pattern down better
            bg, f0_fit, d02_fit = fit_l02(nu, snr, ns, rad, d02, numax, n_dnu)
            if l0 is None and refine_l0 and len(f0_fit) >= 2:
                rad = fit_radial(f0_fit, rad, numax)
                ns, dns = radial_order(nu, rad)
            if abs(d02_fit - d02) < 0.03 * rad["dnu"]:
                d02 = d02_fit
    prep = (rad, ns, dns, bg, d02)
    snr_obs, snr = snr, snr / bg                         # from here on: relative to the l=0,2 profile

    # window and masks from the continuous radial order
    x = ns - np.floor(ns)
    keep = (x > MASK_L0) & (x < 1.0 - d02 / rad["dnu"] - MASK_L2)
    if mask_l3 is not None:
        keep &= ~((x > mask_l3[0]) & (x < mask_l3[1]))
    keep &= (nu > numax - n_dnu * dnu) & (nu < numax + n_dnu * dnu)
    if keep.sum() < 200:
        raise ValueError(f"{star}: too few points in the window ({keep.sum()})")

    env_sig = 0.66 * numax ** 0.88 / 2.355
    env = np.exp(-0.5 * ((nu[keep] - numax) / env_sig) ** 2) / bg[keep]
    data = _pad([nu[keep], snr[keep], ns[keep], dns[keep], env, np.ones(keep.sum())],
                [nu[keep][-1], 1.0, ns[keep][-1], dns[keep][-1], 0.0, 0.0])
    data += list(_trig(data[2]))
    return dict(res=res, rad=rad, ns=ns, dns=dns, bg=bg, d02=d02, prep=prep, snr_obs=snr_obs, snr=snr,
                keep=keep, env_sig=env_sig, data=data)


def fit_mixed(nu, snr, numax, dnu, eps, d02, alpha=None, l0=None, star="star",
              n_dnu=N_DNU, dpi_range=None, rot_max=ROT_MAX, q_grid=Q_GRID,
              d01_grid=D01_GRID, mask_l3=MASK_L3, refine_l0=True,
              gamma0=None, eps_g_sigma=None, verbose=False, _prep=None,
              q_bounds=Q_BOUNDS, rot_max_clump=ROT_MAX_CLUMP, rot_max_shift=None, dpi_split=None,
              _dpi_edges=None):
    """Fit ΔΠ1, ε_g, q, d01, δν_rot to an S/B spectrum. Returns a dict.

    nu, snr     background-normalised spectrum (mean 1 away from the modes)
    numax, dnu, eps, d02   p-mode asymptotic values (d02 in μHz)
    alpha       curvature (default: Mosser et al. 2013 scaling)
    l0          fitted l=0 frequencies, if any; otherwise they are read off the
                spectrum (refine_l0) to pin down n*(ν)
    dpi_range   (lo, hi) in s, or a list of such ranges. Default: the RGB range,
                plus the clump range when Δν < DNU_CLUMP.
    eps_g_sigma σ of an optional Gaussian prior on ε_g around eps_g_trend(Δν). It
                only enters the choice between the refined solutions; each
                solution itself stays the pure likelihood optimum. Off by
                default: on the Li et al. sample σ = 0.08 changed no result.
    q_bounds    (lo, hi) of the coupling factor q
    rot_max_clump  δν_rot cap of solutions in the clump ΔΠ1 range (None: rot_max for all)
    rot_max_shift  δν_rot cap relative to the period spacing: the m = ±1 modes may move by at
                most this fraction of ΔΠ1 at νmax, δν_rot <= s ΔΠ1 νmax² 1e-6 μHz (None: off).
                Splittings of a period spacing or more make the m = ±1 combs stand in for
                another (ΔΠ1, ε_g) or for a bent ridge (clump stars).
    dpi_split   overlapping ΔΠ1 ranges fitted one by one for every star, whatever Δν
                (overrides dpi_range and the Δν < DNU_CLUMP rule); the more likely fit
                is kept and dlnL_range is the last range's dlnL minus the first's.
                WIDE has the settings of --wide.
    """
    if dpi_split is not None:
        kw = dict(alpha=alpha, l0=l0, star=star, n_dnu=n_dnu, rot_max=rot_max, q_grid=q_grid,
                  d01_grid=d01_grid, mask_l3=mask_l3, refine_l0=refine_l0, gamma0=gamma0,
                  eps_g_sigma=eps_g_sigma, verbose=verbose, q_bounds=q_bounds,
                  rot_max_clump=rot_max_clump, rot_max_shift=rot_max_shift,
                  _dpi_edges=(min(r[0] for r in dpi_split), max(r[1] for r in dpi_split)))
        fits, prep = [], _prep
        for r in dpi_split:
            fits.append(fit_mixed(nu, snr, numax, dnu, eps, d02, dpi_range=r, _prep=prep, **kw))
            prep = fits[-1]["prep"]
        best = max(fits, key=lambda f: f["dlnL"])
        best["dlnL_range"] = fits[-1]["dlnL"] - fits[0]["dlnL"]
        return best
    if dpi_range is None and dnu < DNU_CLUMP:
        # RGB or clump? Fit each range on its own (in one search the dense RGB grid
        # crowds out the clump candidates) and keep the more likely solution.
        kw = dict(alpha=alpha, l0=l0, star=star, n_dnu=n_dnu, rot_max=rot_max, q_grid=q_grid,
                  d01_grid=d01_grid, mask_l3=mask_l3, refine_l0=refine_l0, gamma0=gamma0,
                  eps_g_sigma=eps_g_sigma, verbose=verbose, rot_max_shift=rot_max_shift)
        both = [fit_mixed(nu, snr, numax, dnu, eps, d02, dpi_range=DPI_CLUMP, **kw)]
        both.append(fit_mixed(nu, snr, numax, dnu, eps, d02, dpi_range=DPI_RGB, _prep=both[0]["prep"], **kw))
        best = max(both, key=lambda r: r["dlnL"])
        best["dlnL_range"] = both[0]["dlnL"] - both[1]["dlnL"]     # clump minus RGB
        return best
    if dpi_range is None:
        dpi_range = [DPI_RGB]
    dpi_ranges = [tuple(dpi_range)] if np.ndim(dpi_range) == 1 else [tuple(r) for r in dpi_range]
    dpi_lo, dpi_hi = min(r[0] for r in dpi_ranges), max(r[1] for r in dpi_ranges)
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)

    def rot_cap(dpi):
        """Upper bound of δν_rot for a solution with this ΔΠ1: rot_max (+20%), the clump cap and
        the period-spacing cap, whichever are set (vectorised over dpi)."""
        dpi = np.asarray(dpi, float)
        cap = np.full(dpi.shape, rot_max * 1.2)
        if rot_max_clump is not None:
            cap = np.where(dpi >= DPI_CLUMP[0], np.minimum(cap, rot_max_clump), cap)
        if rot_max_shift is not None:
            cap = np.minimum(cap, rot_max_shift * dpi * numax ** 2 * 1e-6)
        return cap if cap.ndim else float(cap)
    sp = prepare_spectrum(nu, snr, numax, dnu, eps, d02, alpha=alpha, l0=l0, refine_l0=refine_l0,
                          n_dnu=n_dnu, mask_l3=mask_l3, star=star, _prep=_prep)
    res, rad, ns, dns, bg, d02, prep = (sp[k] for k in ("res", "rad", "ns", "dns", "bg", "d02", "prep"))
    snr_obs, snr, keep, env_sig, data = (sp[k] for k in ("snr_obs", "snr", "keep", "env_sig", "data"))

    # ---- stage 1
    if _dwarf:                                              # peaks of broad modes: smooth over a fraction of Δν
        pk, h_pk = find_peaks(nu, snr, keep, scales=(max(int(round(DWARF["peak"] * dnu / res)) | 1, 3),))
    else:
        pk, h_pk = find_peaks(nu, snr, keep)
    if len(pk) < 5:
        raise ValueError(f"{star}: only {len(pk)} peaks above S/B {PEAK_THR}")
    w_pk = np.sqrt(np.minimum(h_pk, 100.0))
    dpi_grid, rot_grid = make_grids(nu[keep][0], nu[keep][-1], dpi_ranges, rot_max)
    Z, IQ, EP, qd = coarse_search(nu[pk], w_pk, ns[pk], dpi_grid, rot_grid, q_grid, d01_grid)
    Z[1:3, rot_grid[:, None] > rot_cap(dpi_grid)[None, :]] = -np.inf   # rotating hypotheses beyond the cap
    cands = pick_candidates(Z, IQ, EP, qd, dpi_grid, rot_grid)
    if verbose:
        print(f"  {len(pk)} peaks, grid {len(dpi_grid)} ΔΠ1 x {len(rot_grid)} δν_rot x "
              f"{len(q_grid) * len(d01_grid)} (q, d01)")
        for c in cands[:8]:
            print(f"   seed z={c['z']:.1f} ΔΠ1={c['dpi']:.2f} rot={c['rot']:.3f} "
                  f"{('singlet', 'doublet', 'triplet')[c['hyp']]} q={c['q']} d01={c['d01']}")

    # ---- stage 1b: polish the seeds on the peak list, keep the best distinct ones
    span = 1e6 / nu[keep][0] - 1e6 / nu[keep][-1]

    def dpi_step(dpi):
        return DPI_PHASE_STEP * dpi * dpi / span

    rot_step = rot_grid[1] - rot_grid[0]
    G0 = float(np.clip(0.12 if gamma0 is None else gamma0, 0.05, 0.3))
    H0 = float(np.clip(np.percentile(h_pk, 80), 3.0, 300.0))
    lo = np.array([dpi_lo, -np.inf, q_bounds[0], D01_BOUNDS[0], 0.0,
                   np.log(0.05), np.log(G0_BOUNDS[0]), 0.0, JIT_BOUNDS[0]])
    hi = np.array([dpi_hi, np.inf, q_bounds[1], D01_BOUNDS[1], rot_max * 1.2,
                   np.log(1e4), np.log(G0_BOUNDS[1]), 1.0, JIT_BOUNDS[1]])
    scale = np.array([np.nan, 0.02, 0.01, 0.005, 0.5 * rot_step, 0.3, 0.3, 0.1, 0.01])

    def same(a, b):
        """Same solution: ΔΠ1, δν_rot and ridge position agree."""
        return (abs(a[0] - b[0]) < dpi_step(a[0]) and abs(a[4] - b[4]) < scale[4]
                and abs((a[1] - b[1] + 0.5) % 1.0 - 0.5) < 0.05)

    sel = [0, 1, 2, 3, 4, 7]                                # dpi, eps_g, q, d01, rot, ci
    lo7, hi7 = np.r_[lo[sel], 0.02], np.r_[hi[sel], 0.98]
    lo7[1], hi7[1] = -1e9, 1e9
    pth, pval, pc = polish_candidates(cands, nu[pk], ns[pk], dns[pk], w_pk, np.r_[scale[sel], 0.1],
                                      dpi_step, lo7, hi7, rot_grid[1], rot_cap=rot_cap)
    clump = dpi_lo > DPI_RGB[1]                             # a clump-only search range
    n_keep, n_sharp = (N_KEEP_CLUMP, N_SHARP_CLUMP) if clump else (N_KEEP, N_SHARP)
    pool = [(np.array([t[0], t[1], t[2], t[3], t[4], np.log(H0), np.log(G0), t[5], 0.01]), float(v), c)
            for t, v, c in zip(pth, pval, pc)]
    order = list(range(len(pool)))
    if RERANK:
        # The peak-list ranking is unreliable when the ridges are blurred (clump stars):
        # also rank the candidates by the broadened spectrum likelihood and alternate
        # between the two rankings. The polished ones are each tried with a small shift
        # of ε_g and without rotation; the best unpolished grid seeds join as they are.
        rows, owner = [], []
        for i, (th0, _, _) in enumerate(pool):
            for de in (-0.06, 0.0, 0.06):
                for rot, ci in ((th0[4], th0[7]), (0.0, 1.0)):
                    u = th0.copy(); u[1] += de; u[4], u[7] = rot, ci
                    rows.append(u); owner.append(i)
        n_pol = len(pool)
        for c in cands[:RERANK_SEEDS]:
            rot, ci = {0: (0.0, 1.0), 1: (c["rot"], CI_DOUBLET), 2: (c["rot"], CI_TRIPLET)}[c["hyp"]]
            rot = min(rot, rot_cap(c["dpi"]))
            u = np.array([c["dpi"], c["eps_g"], c["q"], c["d01"], rot, np.log(H0), np.log(G0), ci, 0.01])
            pool.append((u, np.inf, c)); rows.append(u); owner.append(len(pool) - 1)
        sv = _batch_nll(rows, data, RERANK_BROAD, res)
        owner = np.array(owner)
        best = {i: int(np.flatnonzero(owner == i)[np.argmin(sv[owner == i])]) for i in range(len(pool))}
        pool = [(np.array(rows[best[i]], float), v, c) for i, (_, v, c) in enumerate(pool)]
        by_spec = sorted(range(len(pool)), key=lambda i: sv[best[i]])
        order = list(dict.fromkeys(i for pair in zip(by_spec, list(range(n_pol)) + by_spec[n_pol:]) for i in pair))
    starts = []
    for i in order:
        th0, v, c = pool[i]
        if any(same(th0, u) for u, _ in starts):
            continue
        # the last slot is kept for another ΔΠ1, so that the alias margin is known
        if (len(starts) == n_keep - 1
                and all(abs(u[0] / starts[0][0][0] - 1.0) <= 0.005 for u, _ in starts + [(th0, c)])):
            continue
        starts.append((th0, dict(c, pk_nll=float(v), src=f"pk{len(starts)}")))
        if len(starts) >= n_keep:
            break
    if verbose:
        for t, c in starts:
            print(f"   polished pk-nll={c['pk_nll']:.1f} ΔΠ1={t[0]:.3f} q={t[2]:.3f} d01={t[3]:+.4f} "
                  f"rot={t[4]:.3f} ci={t[7]:.2f}  (seed z={c['z']:.1f} ΔΠ1={c['dpi']:.2f} rot={c['rot']:.3f})")

    # ---- stage 2: the spectrum likelihood

    def run(th, broad, bounds=(lo, hi), maxiter=None):
        sc = scale.copy()
        sc[0] = dpi_step(th[0])
        up = bounds[1].copy()                                   # clump / period-spacing caps
        up[4] = min(up[4], rot_cap(th[0]))
        bounds = (bounds[0], up)
        th, val = refine(th, data, bounds, sc, res, stages=(broad,),
                         maxiter=maxiter or (ITER_BROAD if broad else ITER_SHARP))
        return val, th

    def two_pass(starts, n_sharp):
        """Broadened pass for every start, sharp pass for the best n_sharp; the
        last sharp slot goes to the best start with another ΔΠ1, if there is one,
        so that the alias margin below is known."""
        first = sorted(((*run(th, BROAD), c) for th, c in starts), key=lambda t: t[0])
        pick = first[:n_sharp]
        other = [f for f in first[n_sharp:] if abs(f[1][0] / first[0][1][0] - 1.0) > 0.005]
        if other and all(abs(f[1][0] / first[0][1][0] - 1.0) <= 0.005 for f in pick):
            pick[-1] = other[0]
        return [(*run(th, 0.0), c) for _, th, c in pick]

    fits = sorted(two_pass(starts, n_sharp), key=lambda t: t[0])
    # the rotation aliases of the best one, tried explicitly ...
    al = rotation_aliases(fits[0][1], data, res, numax, rot_grid,
                          min(rot_max, rot_cap(fits[0][1][0])))
    fits += two_pass([(th, dict(fits[0][2], hyp=3, src=f"alias{j}")) for j, th in enumerate(al)],
                     N_ALIAS_SHARP)
    fits.sort(key=lambda t: t[0])
    # ... the aliases with one mixed mode more or less per radial order ...
    al = order_aliases(fits[0][1], data, res, numax, rad["dnu"], lo, hi)
    fits += two_pass([(th, dict(fits[0][2], hyp=5, src=f"order{j}")) for j, th in enumerate(al)], len(al))
    fits.sort(key=lambda t: t[0])
    # ... the best fit without rotation (m=0 only), started from the best ridge(s) ...
    lo0, hi0 = lo.copy(), hi.copy()
    lo0[4] = hi0[4] = 0.0
    lo0[7] = hi0[7] = 1.0
    best = fits[0][1]
    for rho in ([0.0] if best[7] > 0.25 else [0.0, best[4], -best[4]]):
        th0 = shift_centre(best, rho, numax)
        th0[4], th0[7] = 0.0, 1.0
        fits.append((*run(th0, 0.0, (lo0, hi0)), dict(fits[0][2], hyp=4, src="norot")))
    fits.sort(key=lambda t: t[0])
    # ... and a model without ridges: the same l=1 power, smeared over all phases
    nll_hump = run(best, 3.0, maxiter=ITER_BROAD)[0]

    # merge duplicates
    uniq = []
    for val, th, c in fits:
        dup = [u for u in uniq if same(th, u[1])]
        if dup:
            dup[0][2]["src"] += "+" + c["src"]               # every start that led here
        else:
            uniq.append((val, th, dict(c, nll=val)))
    fits = uniq
    # rank by the likelihood times the ε_g prior (c["nll"] keeps the likelihood)
    if eps_g_sigma:
        mu, sig = eps_g_trend(rad["dnu"]), eps_g_sigma
        fits = sorted(((v + 0.5 * (((t[1] - mu + 0.5) % 1.0 - 0.5) / sig) ** 2, t, c) for v, t, c in fits),
                      key=lambda f: f[0])

    def is_norot(th):
        return th[4] < 2 * res or th[7] > 0.97

    def in_family(th, ref):
        """Same ΔΠ1 (the rotation aliases of one ridge system count as one family)."""
        return abs(th[0] - ref[0]) <= max(3 * dpi_step(ref[0]), 0.003 * ref[0])

    # what the splitting buys: compare with the non-rotating fit of the same ΔΠ1
    # (it can be missing when it merged with a slow rotator)
    i0 = next((i for i, f in enumerate(fits) if is_norot(f[1]) and in_family(f[1], fits[0][1])), None)
    dlnL_rot = fits[i0][0] - fits[0][0] if i0 is not None else np.nan
    if 0 < dlnL_rot < DLNL_ROT:                             # not enough: keep it simple
        fits.insert(0, fits.pop(i0))
    nll, theta, cand = fits[0]
    dlnL = float(np.sum(snr[keep])) - cand["nll"]           # over a flat spectrum
    dlnL_comb = nll_hump - cand["nll"]                      # over structureless l=1 power
    # subgiant or main-sequence star? What the coupling buys: the same fit with q at its lower bound, where the
    # g modes are (almost) invisible and the l=1 modes are the p modes of the pattern
    dlnL_mixed = np.nan
    if _dwarf:
        lo_p, hi_p, sc_p = lo.copy(), hi.copy(), scale.copy()
        lo_p[2] = hi_p[2] = q_bounds[0]
        lo_p[0] = hi_p[0] = theta[0]
        sc_p[0] = dpi_step(theta[0])
        best_p = np.inf
        for d01_0 in (theta[3], 0.0, 0.03, -0.03):
            t0 = np.array(theta, float)
            t0[2], t0[3], t0[4] = q_bounds[0], d01_0, 0.0
            best_p = min(best_p, refine(t0, data, (lo_p, hi_p), sc_p, res, stages=(BROAD, 0.0))[1])
        dlnL_mixed = float(best_p - cand["nll"])

    # margins over the competing solutions that were refined
    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit = theta
    family = [f for f in fits if in_family(f[1], theta)]
    others = [f for f in fits if not in_family(f[1], theta)]
    nll_family = min(f[0] for f in family)
    dlnL_alias = others[0][0] - nll_family if others else np.nan
    dpi_alias = others[0][1][0] if others else np.nan
    rivals = [f for f in family if not is_norot(f[1]) and abs(f[1][4] - rot) > 2 * rot_step]
    dlnL_rot_alias = rivals[0][0] - nll if rivals and not is_norot(theta) else np.nan

    # ---- errors from the Hessian (parameters on a bound get nan)
    err = np.full(len(PARAMS), np.nan)
    try:
        H = np.asarray(_nll_hess(jnp.asarray(theta), *data, 0.0, res))
        tol = 1e-6 * np.maximum(1.0, np.abs(theta))
        free = [i for i in range(len(theta))
                if not np.isfinite(lo[i]) or lo[i] + tol[i] < theta[i] < hi[i] - tol[i]]
        cov = np.linalg.inv(H[np.ix_(free, free)])
        d = np.diag(cov)
        err[free] = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        pass

    eps_g = eps_g % 1.0
    incl = float(np.degrees(np.arccos(np.sqrt(np.clip(ci, 0.0, 1.0)))))
    flags = []
    if dlnL < DLNL_MIN:
        flags.append("low_snr")
    if dlnL_comb < DLNL_COMB:
        flags.append("no_comb")
    if len(pk) < MIN_PEAKS:
        flags.append("few_peaks")
    if np.exp(lnG0) > 0.97 * G0_BOUNDS[1]:
        flags.append("broad")
    if not _dwarf and dpi < DPI_RGB[1] and abs((eps_g - eps_g_trend(rad["dnu"]) + 0.5) % 1.0 - 0.5) > EPS_G_ODD:
        flags.append("eps_g_odd")
    if dlnL_alias < DLNL_ALIAS:
        flags.append("alias")
    if dlnL_rot_alias < DLNL_ALIAS:
        flags.append("rot_alias")
    e_lo, e_hi = _dpi_edges or (dpi_lo, dpi_hi)             # --wide: only the outer edges count
    if min(dpi - e_lo, e_hi - dpi) < dpi_step(dpi):
        flags.append("dpi_edge")
    if min(q - q_bounds[0], q_bounds[1] - q) < 1e-3:
        flags.append("q_bound")
    if min(d01 - D01_BOUNDS[0], D01_BOUNDS[1] - d01) < 1e-3:
        flags.append("d01_bound")
    if rot > rot_cap(dpi) - 1e-3:
        flags.append("rot_bound")
    if fast_clump(dpi, rot) and not _dwarf:
        flags.append("rot_fast_clump")
    if _dwarf and dlnL_mixed < max(DLNL_MIXED, MIXED_FRAC * dlnL):
        flags.append("p_like")
    # splitting unmeasured: pole-on, or smaller than its error / the resolution
    if is_norot(theta) or (np.isfinite(err[4]) and rot < 2 * err[4]):
        flags.append("no_rot")
        if is_norot(theta):
            rot, err[4], incl = 0.0, np.nan, np.nan

    m, zeta, _, _ = _model(jnp.asarray(theta), jnp.asarray(nu), jnp.asarray(ns), jnp.asarray(dns),
                           jnp.asarray(np.exp(-0.5 * ((nu - numax) / env_sig) ** 2) / bg), 0.0, res)
    modes = predict_modes(theta, rad, nu[keep][0] - 0.5 * dnu, nu[keep][-1] + 0.5 * dnu)
    return dict(
        star=star, numax=numax, dnu=rad["dnu"], eps_p=rad["eps"], alpha=rad["alpha"],
        n_l0=rad["n_l0"], n_peaks=len(pk),
        dpi=dpi, e_dpi=err[0], eps_g=eps_g, e_eps_g=err[1], q=q, e_q=err[2],
        d01=d01, e_d01=err[3], rot=rot, e_rot=err[4], incl=incl,
        H0=float(np.exp(lnH)), gamma0=float(np.exp(lnG0)), jit=float(jit),
        dlnL=dlnL, dlnL_comb=float(dlnL_comb), dlnL_rot=float(dlnL_rot), dlnL_mixed=dlnL_mixed,
        dlnL_alias=float(dlnL_alias), dpi_alias=float(dpi_alias),
        dlnL_rot_alias=float(dlnL_rot_alias), dlnL_range=np.nan, z=cand["z"], src=cand["src"],
        flag=";".join(flags),
        # everything below is for plotting / inspection
        theta=np.array(theta), rad=rad, d02=d02, n_dnu=n_dnu, res=res, modes=modes,
        nu=nu, snr=snr_obs, keep=keep, ns=ns, model=np.asarray(m) * bg, zeta=np.asarray(zeta), bg02=bg, prep=prep,
        pk=pk, w_pk=w_pk, dpi_grid=dpi_grid, rot_grid=rot_grid,
        z_dpi=Z.max(axis=(0, 1)), cands=cands,
        fits=[(float(v), np.array(t), c) for v, t, c in fits],
    )


def tau_phase(nu, ns, theta):
    """Stretched-period phase τ / ΔΠ1 - ε_g (cycles; integer on the m=0 ridge)."""
    dpi, eps_g, q, d01 = theta[:4]
    return 1e6 / nu / dpi + _g(ns, q, d01) - eps_g


def predict_modes(theta, rad, fmin, fmax, oversample=40, shift=None):
    """Asymptotic l=1 frequencies for m = -1, 0, +1 between fmin and fmax.

    shift(m, nu): optional extra shift (μHz) of the pure g-mode frequencies of component m
    (soloist.gmodes_mag: magnetic shifts), entering like the rotational term."""
    dpi, eps_g, q, d01, rot = theta[:5]
    step = min(dpi * fmin ** 2 * 1e-6 / oversample,        # << mixed-mode spacing
               0.002 * rad["dnu"])
    if fmin > 0 and (fmax - fmin) / step <= PRED_GRID_MAX:
        nu = np.arange(fmin, fmax, step)
    else:
        # the window reaches (almost) 0 μHz (numax ≲ 2 μHz): a uniform grid at the spacing of
        # the lowest frequency would need ~1e9-1e11 points (tens of GB). Use a grid uniform in
        # period (step ΔΠ1/oversample, coarsened to PRED_GRID_MAX points) plus 0.002 Δν steps.
        fmin = max(fmin, PRED_FMIN_FRAC * fmax)
        p_step = max(dpi / oversample, 1e6 * (1.0 / fmin - 1.0 / fmax) / PRED_GRID_MAX)
        nu = np.unique(np.r_[1e6 / np.arange(1e6 / fmax, 1e6 / fmin, p_step)[::-1],
                             np.arange(fmin, fmax, 0.002 * rad["dnu"])])
    ns, dns = radial_order(nu, rad)
    th = np.pi * (ns - 0.5 - d01)
    zeta = 1.0 / (1.0 + dpi * nu ** 2 * 1e-6 * dns * q / (np.sin(th) ** 2 + q ** 2 * np.cos(th) ** 2))
    base = tau_phase(nu, ns, theta)
    rows = []
    for m in (-1, 0, 1):
        phi = base + m * rot * 1e6 / nu ** 2 / dpi            # decreasing, +1 jumps at p modes
        if shift is not None:
            phi = phi + shift(m, nu) * 1e6 / nu ** 2 / dpi
        k = np.floor(phi)
        i = np.flatnonzero((k[1:] < k[:-1]) & (phi[1:] < phi[:-1]))
        f = nu[i] + (nu[i + 1] - nu[i]) * (phi[i] - k[i]) / (phi[i] - phi[i + 1])
        n_g = np.round(1e6 / f / dpi - eps_g).astype(int)   # nearest pure g mode
        n_p = np.round(np.interp(f, nu, ns) - 0.5 - d01).astype(int)
        for fi, ng, npp, z in zip(f, n_g, n_p, np.interp(f, nu, zeta)):
            rows.append(dict(l=1, m=m, n_p=int(npp), n_g=-int(ng), nu=float(fi), zeta=float(z)))
    return pd.DataFrame(rows).sort_values("nu").reset_index(drop=True)


# ----------------------------------------------------------------- project loader

def load_inputs(star, overview=None, asymp=None):
    """(nu, snr, numax, kwargs for fit_mixed) of a star in project mode: its S/B spectrum, p-mode fit and, if
    there is one, table of fitted l=0 frequencies."""
    ov = (load_overview() if overview is None else overview).set_index("star")
    asymp = pd.read_csv(ASYMP_FITS) if asymp is None else asymp
    asymp = asymp.set_index("star") if "star" in asymp.columns else asymp
    if star not in asymp.index:
        raise ValueError(f"{star}: no asymptotic fit in {ASYMP_FITS}")
    f = SNR_DIR / f"{star}_snr.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found -- run soloist.background first")
    t = pd.read_parquet(f)
    numax = float(ov.loc[star, "numax"])
    if BG_FITS.exists():
        bg = pd.read_csv(BG_FITS).set_index("star")
        if star in bg.index and np.isfinite(bg.loc[star, "numax"]):
            numax = float(bg.loc[star, "numax"])
    nu = t["freq_uHz"].to_numpy()
    snr, _ = clean_spikes(nu, t["snr"].to_numpy(), numax, float(ov.loc[star, "dnu"]))
    pa = asymp.loc[star]
    kw = dict(dnu=float(pa["dnu"]), eps=float(pa["eps"]), d02=float(pa["d02"]), star=star)
    mf = FREQS_DIR / star / "modes_freqs.csv"
    if mf.exists():
        m = pd.read_csv(mf)
        good = m[(m["l"] == 0) & m["detected"] & ~m["at_bound"]]
        if len(good) >= 4:
            kw["l0"] = good["fc"].to_numpy()
            kw["gamma0"] = float(good["gamma"].median())
    return nu, snr, numax, kw


def fit_star(star, overview=None, asymp=None, **kwargs):
    nu, snr, numax, kw = load_inputs(star, overview, asymp)
    kw.update(kwargs)
    return fit_mixed(nu, snr, numax, **kw)


# --------------------------------------------------------------------------- plot

M_STYLE = {-1: ("C0", "<"), 0: ("C3", "o"), 1: ("C2", ">")}


def plot_fit(r, fig=None, truth=None):
    """truth: optional dict(dpi=, q=, eps_g=, rot=, d01=) shown in the title / scan."""
    import matplotlib.pyplot as plt

    nu, snr, keep, ns = r["nu"], r["snr"], r["keep"], r["ns"]
    dnu, numax, dpi, rot = r["dnu"], r["numax"], r["dpi"], r["rot"]
    theta = r["theta"]
    win = (nu > numax - r["n_dnu"] * dnu) & (nu < numax + r["n_dnu"] * dnu)
    sm = np.convolve(snr, np.ones(3) / 3, mode="same")
    modes = r["modes"]
    strong = modes[modes["zeta"] < 0.97] if len(modes) else modes

    if fig is None:
        fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 1.1], hspace=0.22, wspace=0.2)
    ax_f, ax_t, ax_z = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_s, ax_c, ax_p = (fig.add_subplot(gs[1, i]) for i in range(3))

    def dots(ax, x, y, period, mask, color="k", dy=0.0):
        """Echelle as dots (size ~ S/B), replicated over two periods; the copy on
        the right is drawn dy lower so that a row reads continuously."""
        i = np.flatnonzero(mask & (sm > 2.5))
        size = np.clip(sm[i], 0, 60) * 0.6
        for k in (0, 1):
            ax.scatter(x[i] + k * period, y[i] - k * dy, s=size, c=color, lw=0, alpha=0.45,
                       rasterized=True)

    # (a) frequency echelle: one row per radial order, x = (n* mod 1) Δν (curvature removed)
    def row_y(n_star):
        return radial_freq(np.floor(n_star) + 0.5, r["rad"])

    xf = (ns - np.floor(ns)) * dnu
    dots(ax_f, xf, row_y(ns), dnu, win & ~keep, "0.6", dy=dnu)
    dots(ax_f, xf, row_y(ns), dnu, win & keep, dy=dnu)
    if len(strong):
        nsm = radial_order(strong["nu"].to_numpy(), r["rad"])[0]
        for m, (c, mk) in M_STYLE.items():
            if (m != 0 and "no_rot" in r["flag"]) or (m == 0 and r["incl"] > 80):
                continue
            j = (strong["m"] == m).to_numpy()
            for k in (0, 1):
                ax_f.plot((nsm[j] % 1) * dnu + k * dnu, row_y(nsm[j]) - k * dnu + 0.22 * m * dnu, mk,
                          color=c, ms=4, mfc="none", mew=0.8, label=f"m={m:+d}" if k == 0 else None)
    ax_f.set_xlim(0, 2 * dnu); ax_f.set_ylim(nu[win][0] - dnu, nu[win][-1] + 0.5 * dnu)
    ax_f.set_xlabel(r"($n^*$ mod 1) $\Delta\nu$ [$\mu$Hz]"); ax_f.set_ylabel(r"$\nu$ [$\mu$Hz]")
    ax_f.legend(fontsize=8, loc="upper right")
    ax_f.set_title("frequency echelle (grey: masked; markers offset by m)", fontsize=10)

    # (b) stretched period echelle with the m ridges
    xt = (tau_phase(nu, ns, theta) + 0.5) % 1.0 * dpi       # m=0 ridge at ΔΠ1/2
    dots(ax_t, xt, nu, dpi, keep)
    yy = np.linspace(nu[win][0], nu[win][-1], 400)
    for m, (c, _) in M_STYLE.items():
        if (m != 0 and "no_rot" in r["flag"]) or (m == 0 and r["incl"] > 80):
            continue
        xr = (0.5 - m * rot * 1e6 / yy ** 2 / dpi) % 1.0 * dpi
        for k in (0, 1):
            brk = np.flatnonzero(np.abs(np.diff(xr)) > 0.5 * dpi) + 1
            for seg_x, seg_y in zip(np.split(xr + k * dpi, brk), np.split(yy, brk)):
                ax_t.plot(seg_x, seg_y, color=c, lw=1.0, alpha=0.8)
    ax_t.set_xlim(0, 2 * dpi); ax_t.set_ylim(nu[win][0], nu[win][-1])
    ax_t.set_xlabel(r"$\tau$ mod $\Delta\Pi_1$ [s]  (m=0 at $\Delta\Pi_1$/2)")
    ax_t.set_title("stretched period echelle", fontsize=10)

    # (c) stage-1 ΔΠ1 scan
    ax_z.plot(r["z_dpi"], r["dpi_grid"], color="k", lw=0.8)
    for v, th, c in r["fits"]:
        ax_z.axhline(th[0], color="C0", lw=0.6, alpha=0.5)
    ax_z.axhline(dpi, color="C3", lw=1.2, label="best")
    if truth is not None and np.isfinite(truth.get("dpi", np.nan)):
        ax_z.axhline(truth["dpi"], color="C2", lw=1.2, ls="--", label="reference")
    ax_z.set_ylabel(r"trial $\Delta\Pi_1$ [s]"); ax_z.set_xlabel("stage-1 z-score (max over q, d01, rot)")
    ax_z.legend(fontsize=8); ax_z.set_title("ΔΠ1 scan (blue: refined candidates)", fontsize=10)

    # (d) spectrum + model
    ax_s.plot(nu[win], sm[win], color="0.6", lw=0.5)
    ax_s.plot(nu[keep], np.where(np.diff(nu[keep], prepend=0) > 2 * r["res"], np.nan, r["model"][keep]),
              color="C3", lw=0.8)
    ax_s.set_xlim(numax - 1.5 * dnu, numax + 1.5 * dnu)
    ax_s.set_ylim(0, np.percentile(sm[win], 99.9))
    ax_s.set_xlabel(r"$\nu$ [$\mu$Hz]"); ax_s.set_ylabel("S/B (3-bin mean)")

    # (e) collapsed stretched profile (m=0 phase)
    ph = (tau_phase(nu[keep], ns[keep], theta) + 0.5) % 1.0
    nb = 60
    ib = np.clip((ph * nb).astype(int), 0, nb - 1)
    prof = np.bincount(ib, weights=snr[keep], minlength=nb) / np.maximum(np.bincount(ib, minlength=nb), 1)
    xc = (np.arange(nb) + 0.5) / nb * dpi
    ax_c.plot(np.r_[xc, xc + dpi], np.r_[prof, prof], color="k", lw=1, drawstyle="steps-mid")
    ax_c.set_xlim(0, 2 * dpi); ax_c.set_xlabel(r"$\tau$ mod $\Delta\Pi_1$ [s]"); ax_c.set_ylabel("mean S/B")

    # (f) candidate table
    ax_p.axis("off")
    lines = ["  ΔlnL    ΔΠ1     q     d01    δν_rot  cos²i   reached from"]
    for v, th, c in r["fits"]:
        lines.append(f"{r['fits'][0][0] - v:7.1f} {th[0]:7.3f} {th[2]:.3f} {th[3]:+.3f}  {th[4]:.3f}   {th[7]:.2f}"
                     f"    {c['src'][:28]}")
    ax_p.text(0, 1, "\n".join(lines), family="monospace", fontsize=8, va="top", transform=ax_p.transAxes)

    title = (f"{r['star']}:  ΔΠ1 = {dpi:.3f} ± {r['e_dpi']:.3f} s,  q = {r['q']:.3f} ± {r['e_q']:.3f},  "
             f"ε_g = {r['eps_g']:.3f} ± {r['e_eps_g']:.3f},  d01 = {r['d01']:.4f},  "
             f"δν_rot = {rot:.3f} ± {r['e_rot']:.3f} μHz,  i = {r['incl']:.0f}°"
             f"\nΔν = {dnu:.4f}, ε_p = {r['eps_p']:.3f}, α = {r['alpha']:.4f} ({r['n_l0']} l=0);  "
             f"{r['n_peaks']} peaks,  H0 = {r['H0']:.1f},  Γ0 = {r['gamma0']:.3f},  jitter = {r['jit']:.3f} μHz,  "
             f"ΔlnL: flat {r['dlnL']:.0f}, no ridges {r['dlnL_comb']:.0f}, no rotation {r['dlnL_rot']:.0f}, "
             f"other ΔΠ1 {r['dlnL_alias']:.0f}".replace("nan", "none refined")
             + (f"   flags: {r['flag']}" if r["flag"] else ""))
    if truth is not None:
        title += "\nreference: " + ",  ".join(f"{k} = {v:.3f}" for k, v in truth.items() if np.isfinite(v))
    fig.suptitle(title, fontsize=10, y=0.98)
    return fig


# ---------------------------------------------------------------------------- cli

RESULT_COLS = ["star", "numax", "dnu", "eps_p", "alpha", "n_l0", "n_peaks",
               "dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "d01", "e_d01",
               "rot", "e_rot", "incl", "H0", "gamma0", "jit", "dlnL", "dlnL_comb", "dlnL_rot", "dlnL_alias", "dpi_alias", "dlnL_rot_alias", "dlnL_range",
               "dlnL_mixed", "flag"]


def summary_row(r):
    return {k: r[k] for k in RESULT_COLS}


def print_summary(r):
    print(f"{r['star']}  numax={r['numax']:.2f}  Δν={r['dnu']:.4f}  ε_p={r['eps_p']:.3f}  "
          f"({r['n_l0']} l=0 modes, {r['n_peaks']} peaks)")
    print(f"  ΔΠ1    = {r['dpi']:.3f} ± {r['e_dpi']:.3f} s")
    print(f"  ε_g    = {r['eps_g']:.3f} ± {r['e_eps_g']:.3f}")
    print(f"  q      = {r['q']:.3f} ± {r['e_q']:.3f}")
    print(f"  d01    = {r['d01']:.4f} ± {r['e_d01']:.4f} Δν")
    print(f"  δν_rot = {r['rot']:.4f} ± {r['e_rot']:.4f} μHz   (i = {r['incl']:.0f}°)")
    print(f"  ΔlnL over: flat {r['dlnL']:.0f}, no ridges {r['dlnL_comb']:.0f}, no rotation "
          f"{r['dlnL_rot']:.0f}, best other ΔΠ1 ({r['dpi_alias']:.2f} s) {r['dlnL_alias']:.0f}"
          + (f"   flags: {r['flag']}" if r["flag"] else ""))


def _rank():
    index_csv = ROOT / "PDS_plots" / "index.csv"
    if index_csv.exists():
        return pd.read_csv(index_csv, dtype={"rank": str}).set_index("star")["rank"]
    return pd.Series(dtype=str)


def save_star_files(r, fig=None, rank=None):
    """Write the star's mode list and figure into mixed_asymp/; returns the figure path."""
    (OUT_DIR / "modes").mkdir(parents=True, exist_ok=True)
    r["modes"].assign(star=r["star"]).to_csv(OUT_DIR / "modes" / f"{r['star']}_modes.csv",
                                             index=False, float_format="%.5f")
    if fig is None:
        return None
    rank = _rank() if rank is None else rank
    name = f"{rank[r['star']]}_{r['star']}.png" if r["star"] in rank.index else f"{r['star']}.png"
    fig.savefig(OUT_DIR / name, dpi=110, bbox_inches="tight")
    return OUT_DIR / name


def save_rows(rows):
    """Insert / replace rows of mixed_asymp_fits.csv (sorted by Δν)."""
    OUT_DIR.mkdir(exist_ok=True)
    csv_path = OUT_DIR / "mixed_asymp_fits.csv"
    new = pd.DataFrame(rows, columns=RESULT_COLS)
    if csv_path.exists():
        old = pd.read_csv(csv_path).reindex(columns=RESULT_COLS)
        new = pd.concat([old[~old["star"].isin(new["star"])], new], ignore_index=True)
    new.sort_values("dnu").to_csv(csv_path, index=False, float_format="%.6g")
    return csv_path


def _batch_one(job):
    """Worker for --all: fit one star, write its files, return (row, message)."""
    star, kw = job
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fit_star(star, **kw)
        fig = plot_fit(r)
        save_star_files(r, fig)
        plt.close(fig)
        return summary_row(r), (f"{star}  ΔΠ1={r['dpi']:.3f}  q={r['q']:.3f}  ε_g={r['eps_g']:.3f}  "
                                f"d01={r['d01']:+.3f}  δν_rot={r['rot']:.3f}  ΔlnL={r['dlnL']:.0f}  {r['flag']}")
    except Exception as e:                                   # keep the batch going
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"



# ---------------------------------------------------------------------------- folder mode

def _fit_folder_one(job):
    """Worker for --bg-dir: fit one star, write its mode list and figure. Returns (row, msg)."""
    import time
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    star = job["star"]
    t0 = time.time()
    try:
        d = pd.read_parquet(job["path"])
        nu = d["freq_uHz"].to_numpy()
        snr, _ = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with regime(job["dnu"], job.get("preset", "auto")):
                r = fit_mixed(nu, snr, job["numax"], job["dnu"], job["eps"], job["d02"], star=star, **job["kw"])
        modes_dir = Path(job["out"]) / "modes"
        modes_dir.mkdir(parents=True, exist_ok=True)
        r["modes"].assign(star=star).to_csv(modes_dir / f"{star}_modes.csv", index=False, float_format="%.5f")
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig = plot_fit(r)
                fig.savefig(job["plot_path"], dpi=110, bbox_inches="tight")
            plt.close(fig)
        return summary_row(r), (f"{star}  ΔΠ1={r['dpi']:.3f}  q={r['q']:.3f}  ε_g={r['eps_g']:.3f}  "
                                f"d01={r['d01']:+.3f}  δν_rot={r['rot']:.3f}  ΔlnL={r['dlnL']:.0f}  {r['flag']}  "
                                f"[{time.time() - t0:.1f} s]")
    except Exception as e:
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"


def run_folder(args, kw):
    """--bg-dir mode: S/B spectra and νmax from the background folder, Δν / ε / δν02 from the
    pmodes folder; writes <out>/gmodes_fits.csv, <out>/modes/ and <plot-dir>/<star>.png."""
    from . import batch
    bg_dir, out = Path(args.bg_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    pm = pd.read_csv(args.pmodes_csv).set_index("star")
    stars = list(pm.index) if args.all else [batch.star_name(s) for s in args.stars]
    csv_path = out / "gmodes_fits.csv"
    skip_flags = set(args.skip_flags.split(",")) - {""} if args.skip_flags else set()
    done = set(pd.read_csv(csv_path)["star"]) if args.skip_done and csv_path.exists() else set()
    jobs, skipped = [], []
    for star in stars:
        if star in done:
            continue
        f = bg_dir / f"{star}.bg.parquet"
        if not f.exists() or star not in bg.index or star not in pm.index:
            skipped.append((star, "no S/B spectrum" if not f.exists() else
                            "no background fit" if star not in bg.index else "no p-mode fit"))
            continue
        p = pm.loc[star]
        if not np.all(np.isfinite([p["dnu"], p["eps"], p["d02"]])):
            skipped.append((star, "p-mode fit incomplete"))
            continue
        if args.numax_min is not None and bg.loc[star, "numax"] < args.numax_min:
            continue
        if args.dnu_min is not None and p["dnu"] < args.dnu_min:
            continue
        if skip_flags & set(str(p.get("flag", "") if pd.notna(p.get("flag")) else "").split(";")):
            continue
        jobs.append(dict(star=star, path=str(f), numax=float(bg.loc[star, "numax"]), dnu=float(p["dnu"]),
                         eps=float(p["eps"]), d02=float(p["d02"]), kw=kw, out=str(out),
                         preset=getattr(args, "preset", "auto"), plot_path=str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir else None))
    for star, why in skipped:
        print(f"{star}: skipped ({why})")
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(_fit_folder_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, RESULT_COLS, sort="dnu"),
                                 every=20)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*", help="star names, e.g. KIC7948268")
    p.add_argument("--all", action="store_true", help="every star with an asymptotic fit")
    p.add_argument("--batch", type=int, nargs="+", default=None, help="--all: only these batches")
    p.add_argument("--l1-type", choices=["mixed", "p"], default=None,
                   help="--all: only stars with this l1_type in l1_type.csv")
    p.add_argument("--numax-min", type=float, default=None, help="--all: only stars above this numax")
    p.add_argument("--dnu-min", type=float, default=None,
                   help="--all: only stars with Δν above this (μHz); below ~3 μHz the g-mode period "
                        "spacing is rarely resolved")
    p.add_argument("--skip-flags", default=None,
                   help="folder mode: skip stars whose pmodes fit has any of these flags (comma "
                        "list, e.g. dnu_edge: Δν at the end of the scan, possibly wrong)")
    p.add_argument("-j", "--jobs", type=int, default=1, help="--all / folder mode: worker processes (default 1)")
    p.add_argument("-o", "--output", default=None, help="single star: save the figure here")
    p.add_argument("--update", action="store_true", help="named stars: also write into mixed_asymp/")
    p.add_argument("--force", action="store_true", help="--all: redo stars already in the CSV")
    p.add_argument("--dpi-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help=f"ΔΠ1 search range in s (default: {DPI_RGB}, and also {DPI_CLUMP} "
                        f"when Δν < {DNU_CLUMP} μHz; with --wide it replaces the --wide sub-ranges)")
    p.add_argument("--rot-max", type=float, default=None, help=f"largest δν_rot searched [μHz] (--no-wide: {ROT_MAX}; --wide, the default: {WIDE['rot_max']})")
    p.add_argument("--rot-max-clump", type=float, default=None,
                   help=f"δν_rot cap of solutions in the clump ΔΠ1 range [μHz] (--no-wide: {ROT_MAX_CLUMP}; --wide, the default: none)")
    p.add_argument("--rot-max-shift", type=float, default=None,
                   help="cap δν_rot so that m=±1 move by at most this fraction of ΔΠ1 at νmax (e.g. 0.5)")
    p.add_argument("--wide", action=argparse.BooleanOptionalAction, default=True,
                   help=f"(default; --no-wide for the fit_mixed defaults) ΔΠ1 over {WIDE['dpi_split'][0][0]:g}-"
                        f"{WIDE['dpi_split'][-1][1]:g} s for every star with no gap "
                        f"(sub-ranges {WIDE['dpi_split']} fitted separately), q in {WIDE['q_bounds']}, "
                        f"δν_rot up to {WIDE['rot_max']} μHz with no clump cap")
    p.add_argument("--eps-g-sigma", type=float, default=None,
                   help="rank the solutions with a Gaussian ε_g prior of this σ around the usual "
                        "ε_g(Δν) (default: no prior)")
    p.add_argument("-n", "--n-dnu", type=float, default=N_DNU, help="half-window in units of Δν")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--bg-dir", default=None,
                   help="folder mode: S/B spectra <bg-dir>/KIC<id>.bg.parquet and <bg-dir>/background_fits.csv (νmax)")
    p.add_argument("--bg-fits", default=None, help="folder mode: background fits CSV (default <bg-dir>/background_fits.csv)")
    p.add_argument("--pmodes-csv", default=None, help="folder mode: Δν, ε, δν02 from soloist.pmodes (pmodes_fits.csv)")
    p.add_argument("--out", default=None, help="folder mode: write gmodes_fits.csv and modes/ here")
    p.add_argument("--plot-dir", default=None, help="folder mode: write <star>.png here")
    p.add_argument("--skip-done", action="store_true", help="folder mode: skip stars already in gmodes_fits.csv")
    p.add_argument("--preset", choices=("auto", "giant", "dwarf"), default="auto",
                   help=f"folder mode: dwarf = linewidth and jitter limits that scale with Δν (subgiants; regime()); "
                        f"auto (default) = dwarf where Δν is above {DWARF_DNU:g} μHz")
    args = p.parse_args()
    if not args.stars and not args.all:
        p.error("give star names or --all")
    kw = dict(dpi_range=args.dpi_range, rot_max=ROT_MAX, n_dnu=args.n_dnu, verbose=args.verbose,
              eps_g_sigma=args.eps_g_sigma)
    if args.wide:
        kw.update(WIDE)
        if args.dpi_range is not None:          # an explicit range replaces the --wide sub-ranges
            kw["dpi_split"] = (tuple(args.dpi_range),)
    if args.rot_max is not None:
        kw["rot_max"] = args.rot_max
    if args.rot_max_clump is not None:
        kw["rot_max_clump"] = args.rot_max_clump
    if args.rot_max_shift is not None:
        kw["rot_max_shift"] = args.rot_max_shift
    if args.bg_dir:
        if not (args.pmodes_csv and args.out):
            p.error("--bg-dir needs --pmodes-csv and --out")
        run_folder(args, kw)
        return

    if not args.all:
        import matplotlib
        if args.output or args.update:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for star in args.stars:
            star = star if star.upper().startswith("KIC") else f"KIC{star}"
            r = fit_star(star, **kw)
            print_summary(r)
            fig = plot_fit(r)
            if args.update:
                save_rows([summary_row(r)])
                print(f"  -> {save_star_files(r, fig)}")
            if args.output:
                fig.savefig(args.output, dpi=130, bbox_inches="tight"); print(f"  saved {args.output}")
            elif not args.update:
                plt.show()
            plt.close(fig)
        return

    overview = load_overview().sort_values("dnu").reset_index(drop=True)
    sel = overview[overview["star"].isin(set(pd.read_csv(ASYMP_FITS)["star"]))]
    if args.batch is not None:
        sel = sel[sel["batch"].isin(args.batch)]
    if args.numax_min is not None:
        sel = sel[sel["numax"] >= args.numax_min]
    if args.dnu_min is not None:
        sel = sel[sel["dnu"] >= args.dnu_min]
    if args.l1_type is not None:
        t = pd.read_csv(L1_TYPE_CSV)
        sel = sel[sel["star"].isin(set(t.loc[t["l1_type"] == args.l1_type, "star"]))]
    csv_path = OUT_DIR / "mixed_asymp_fits.csv"
    done = set(pd.read_csv(csv_path)["star"]) if csv_path.exists() and not args.force else set()
    jobs = [(star, kw) for star in sel["star"] if star not in done]
    print(f"{len(jobs)} stars to fit ({len(sel) - len(jobs)} already in {csv_path.name})", flush=True)

    rows, failed = [], []

    def collect(results):
        for k, (row, msg) in enumerate(results):
            print(f"[{k + 1}/{len(jobs)}] {msg}", flush=True)
            if row is None:
                failed.append(msg)
            else:
                rows.append(row)
            if rows and (len(rows) % 20 == 0 or k + 1 == len(jobs)):
                save_rows(rows)

    if args.jobs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        import os
        # one thread per worker: jax's own threads only oversubscribe the cores when
        # several processes run (same wall time, far less load on the machine)
        for k, v in (("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"),
                     ("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("VECLIB_MAXIMUM_THREADS", "1")):
            os.environ.setdefault(k, v)
        with mp.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
            collect(pool.imap_unordered(_batch_one, jobs))
    else:
        collect(map(_batch_one, jobs))
    print(f"\nwrote {csv_path}")
    for msg in failed:
        print(f"  {msg}")


if __name__ == "__main__":
    main()
