"""Core magnetic fields from asymmetric rotational splittings of the dipole mixed modes: δν_mag, a and
δν_rot, fitted on top of a soloist.gmodes solution (Li et al. 2022, Nature 610, 43; Li et al. 2023,
A&A 680, A26; Hatt et al. 2024, MNRAS 534, 1060).

Folder mode (the same inputs as soloist.gmodes plus its fits):

    python -m soloist.gmodes_mag --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv \\
        --gmodes-csv gmodes/gmodes_fits.csv --out gmodes_mag --plot-dir gmodes_mag_plot --all -j 8
    python -m soloist.gmodes_mag --bg-dir bg ... KIC8684542 -o fig.png       # one star, save figure

--all takes the RGB stars of the gmodes table whose fit has no flag except eps_g_odd (so ΔΠ1 and a
rotational splitting were measured: δν_rot > 0) and ΔΠ1 <= DPI_MAX (RGB range); named stars are fitted
whatever their flags.

Model
-----
Rotation and a core field shift the pure dipole g modes (first order; field axisymmetric about the
rotation axis, which needs |δν_mag| < δν_rot):

    ν_g,m = ν_g + m δν_rot + δν_mag,m
    δν_mag,0  = (1 - a)   δν_mag (νmax/ν)^3
    δν_mag,±1 = (1 + a/2) δν_mag (νmax/ν)^3

δν_rot = Ω_core/4π (the splitting of pure g modes, as in soloist.gmodes); δν_mag >= 0 is the mean
shift of the triplet at νmax; a in [-1/2, 1] describes the field geometry (a = 1: field concentrated at
the poles, -1/2: at the equator, 2/5: a dipole aligned with the rotation axis, 0: no asymmetry). For
pure g modes the triplet asymmetry is ν_+1 + ν_-1 - 2 ν_0 = 3 a δν_mag (νmax/ν)^3 (column asym, at νmax).
As in Li et al. (2023, eq. 15-17) and Hatt et al. (2024, eq. 3-7) the perturbed pure g modes are then
coupled to the p modes, for each m separately (tan θ_p tan θ_g = q). In the stretched period of
soloist.gmodes a shift δ of the pure g modes moves the ridge of that component by δ / ν² (the
rotational term is exactly this), so the mixed modes get the ζ-weighted shifts by construction. The
ν in (νmax/ν)^3 is the mixed-mode frequency; it differs from the pure g-mode one by less than
ΔΠ1 ν² / 2, a <~1% effect. No second-order rotation, no envelope rotation (as in Hatt et al.).

Fit
---
The S/B spectrum, window, masks and l=0,2 profiles are rebuilt exactly as in soloist.gmodes
(gmodes.prepare_spectrum; dlnL_check is the difference from the stored dlnL, ~0 when the inputs are
the same). The spectrum likelihood is the gmodes one (χ², 2 dof; ΔΠ1, ε_g, q, d01, δν_rot, height,
linewidth, inclination, jitter) with the magnetic offsets of the m = 0 and m = ±1 ridges added.

  null      the gmodes solution re-optimised with δν_mag = 0
  magnetic  all 11 parameters free. Starts: a grid in δν_rot (ROT_FAC x the gmodes value) and δν_mag
            around the null solution, each with ΔΠ1 and ε_g moved so that the visibility-weighted
            mean ridge stays in place (linearised at νmax: the field shifts every ridge by ~ν^-5 in
            phase, which ΔΠ1 and ε_g partly absorb), optimised briefly on a slightly broadened
            likelihood; the N_OPT best distinct results are optimised fully (L-BFGS-B, jax
            gradients). ΔΠ1 is kept within DPI_REL of the gmodes value (no aliases).
  symmetric a = 0 fixed, from the magnetic optimum: how much the asymmetry itself is needed.

Errors from the Hessian at the optimum (nan on a bound). Columns besides the parameters:
    dlnL_mag    magnetic minus null log-likelihood (2 extra parameters)
    dlnL_asym   magnetic minus symmetric (a free vs a = 0)
    asym        3 a δν_mag (μHz): triplet asymmetry of pure g modes at νmax
    dpi_0, eps_g_0, rot_0, q_0   the null fit
    detect      δν_mag >= DETECT_SIGMA σ (Hatt et al. 2024 used 2σ) and dlnL_mag >= DLNL_MAG
    detect_asym asym >= 2 σ from 0 and dlnL_asym >= DLNL_ASYM
    (thresholds from null simulations, below)

Flags
    mag_bound   δν_mag at its upper bound MAG_MAX
    a_bound     a at -1/2 or 1 (with a detection)
    mag_gt_rot  δν_mag > δν_rot: outside the validity of the axisymmetric first-order model
    doublet     cos²i < CI_LOW: m = 0 hardly visible, a and δν_mag nearly degenerate
    pole_on     cos²i > CI_HIGH: m = ±1 hardly visible
    dpi_edge    ΔΠ1 at the DPI_REL limit around the gmodes value

Validation (3125 Kepler RGB stars)
    Hatt et al. (2024), all 298 stars: triplet asymmetry 3 a δν_mag median difference -0.0001 μHz
    (MAD 0.003); δν_rot median ratio 1.005, 98.7% within 5%. δν_mag itself agrees only above ~0.05 μHz
    (below, a common shift of the three components is nearly degenerate with ΔΠ1 and ε_g), and a only
    for strong fields (weak-field fits pile up at a = -1/2 and 1). Of Hatt's 24 2σ detections 12 are
    detected here; 17 of their 274 others are.
    Li et al. (2023), the 11 stars in the selection: all detected; asymmetry median difference
    +0.005 μHz; δν_rot within 1-8%. δν_mag and a trade off at fixed asymmetry (KIC5696081: 0.209,
    0.37 here vs 0.104, 0.74), the degeneracy Li et al. report.
    Detections: 347 with the default rule (11%; 408 / 462 / 492 with 4σ / 3σ / 2σ; Hatt: 8%);
    ΔlnL_mag >= 10 / 20 / 50: 236 / 117 / 53.
    The ΔlnL distribution is a broad hump up to ~10 and a tail: a threshold of ΔlnL = 5 is too permissive.
    Null simulations: 200 random stars, S/B simulated from their no-field fit with χ² noise and refitted.
    dlnL_mag 95/99th percentiles 12 / 22 (real stars 12 / 96), and with ΔlnL >= 5 as the threshold the rule
    'detects' 7.5% of the null spectra vs 9.5% of the real ones: δν_mag detections at ΔlnL ~ 5-20
    are mostly noise. dlnL_asym 95/99th percentiles 1.5 / 3.0 (real 8 / 38); detect_asym 0% of the null vs 6% of
    the real stars: the asymmetry is a real signal. Hence DLNL_MAG = 22 and DLNL_ASYM = 5 (1% / < 0.5% false
    alarms per star).
    Detections at δν_rot < 0.15 μHz (31) move the splitting into the field (δν_rot -> 0, δν_mag
    0.1-0.5 μHz, flag mag_gt_rot): most likely a ridge curvature the asymptotic model lacks.
    The Hessian errors are formal and much smaller than the degeneracies above.
    Speed: 2.6 s per star per worker once compiled (12 stars across νmax). The fit is chaotic in the last digits:
    of 60 stars fitted twice, the second time with S/B scaled by 1 + 1e-9, δν_mag moved by > 0.001 μHz for 9, a
    by > 0.02 for 23, ΔlnL_mag by > 0.5 for 5 (up to 7.4) and `detect` changed for 1.

Outputs: <out>/gmodes_mag_fits.csv (one row per star), <out>/modes/<star>_modes.csv (l=1 frequencies
of the magnetic fit, m = -1, 0, +1), <plot-dir>/<star>.png (stretched period echelles of the null and
magnetic fits, and the spectrum with both models).
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from . import gmodes as gm
from .spikes import clean_spikes

# multi-start: a grid in δν_rot and δν_mag (a and the inclination converge from one start), each start
# optimised briefly on a slightly broadened likelihood; the N_OPT best distinct results get the full
# (sharp) optimisation. δν_rot must be part of the grid: with a strong field the gmodes solution (no
# field) reads the asymmetric triplet with a biased splitting and inclination (KIC8684542: 0.229 μHz,
# i = 90°, where the magnetic fit gives 0.333 μHz, i = 46°, as Li et al. 2022). Starts are not ranked
# without optimising: the right basin also needs ΔΠ1 moved by ~0.5%.
ROT_FAC = (0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.45, 1.7)   # δν_rot starts, times the gmodes value
MAG_GRID = (0.03, 0.08, 0.15, 0.25)                # μHz, δν_mag starts
A_GRID = (0.4,)                                    # a starts
CI_GRID = (0.4,)                                   # cos²i starts
START_BROAD, ITER_START = 0.02, 40                 # extra ridge width (cycles), iterations of the starts
N_OPT = 3                                          # starts given the full optimisation
MAG_MAX = 0.5                                      # μHz, upper bound of δν_mag
A_BOUNDS = (-0.5, 1.0)
DPI_REL = 0.03                                     # ΔΠ1 kept within this fraction of the gmodes value
DPI_MAX = 110.0                                    # --all: RGB range of ΔΠ1 (s)
NUMAX_RC_MAX, DPI_RC_CUT = 120.0, 140.0            # clump: νmax < NUMAX_RC_MAX [μHz] and ΔΠ1 > DPI_RC_CUT [s]
# eps_g_odd is kept: a field shifts the m=0 ridge and raises the ε_g of a fit without it (Li et al. 2022);
# 5 of the 13 Li et al. (2023) stars carry the flag in the gmodes table
ALLOWED_FLAGS = {"eps_g_odd"}
DETECT_SIGMA = 5.0                                 # δν_mag >= this many σ for a detection
DLNL_MAG = 22.0                                    # likelihood margin for a δν_mag detection (null sims: 1% above)
DLNL_ASYM = 5.0                                    # likelihood margin for an asymmetry detection (null sims: 0/200)
CI_LOW, CI_HIGH = 0.05, 0.90
ITER = 150                                         # L-BFGS-B iterations per pass

PARAMS = gm.PARAMS + ["mag", "a"]
RESULT_COLS = ["star", "numax", "dnu", "incl", "e_incl",
               "dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "d01", "rot", "e_rot",
               "mag", "e_mag", "a", "e_a", "asym", "e_asym",
               "dlnL_mag", "dlnL_asym", "detect", "detect_asym",
               "dpi_0", "eps_g_0", "q_0", "rot_0", "dlnL_check", "n_start", "flag", "seconds"]


# ------------------------------------------------------------------------------ model

def _shifts(theta, nu, numax):
    """Phase offsets (cycles) of the m=0 and m=±1 ridges from δν_mag and a."""
    dpi, mag, a = theta[0], theta[9], theta[10]
    k = mag * (numax / nu) ** 3 * 1e6 / (nu * nu) / dpi      # δ P² 1e-6 / ΔΠ1 with δ = δν_mag (νmax/ν)^3
    return (1.0 - a) * k, (1.0 + 0.5 * a) * k


def _nll_mag(theta, nu, s, ns, dns, env, wt, sA, cA, broad, res, numax):
    s0, s1 = _shifts(theta, nu, numax)
    m = gm._model(theta[:9], nu, ns, dns, env, broad, res, s0, s1, trig=(sA, cA))[0]
    return jnp.sum(wt * (jnp.log(m) + s / m))


_vg = jax.jit(jax.value_and_grad(_nll_mag))
_hess = jax.jit(jax.hessian(_nll_mag))


def model_spectrum(theta, sp, numax):
    """Model S/B on the full frequency grid (times the l=0,2 profiles, as plotted)."""
    nu = jnp.asarray(sp["nu"])
    env = jnp.asarray(np.exp(-0.5 * ((sp["nu"] - numax) / sp["env_sig"]) ** 2) / sp["bg"])
    s0, s1 = _shifts(jnp.asarray(theta), nu, numax)
    m = gm._model(jnp.asarray(theta[:9]), nu, jnp.asarray(sp["ns"]), jnp.asarray(sp["dns"]), env, 0.0,
                  sp["res"], s0, s1)[0]
    return np.asarray(m) * sp["bg"]


def mag_shift(theta, numax):
    """shift(m, nu) for gmodes.predict_modes: δν_mag,m in μHz."""
    mag, a = theta[9], theta[10]
    return lambda m, nu: (1.0 - a if m == 0 else 1.0 + 0.5 * a) * mag * (numax / nu) ** 3


# -------------------------------------------------------------------------------- fit

def _optimise(theta, lo, hi, scale, data, res, numax, broad=0.0, maxiter=ITER):
    x0 = np.clip(np.asarray(theta, float), lo, hi)

    def f(u):
        v, g = _vg(jnp.asarray(x0 + u * scale), *data, broad, res, numax)
        return float(v), np.asarray(g) * scale

    out = minimize(f, np.zeros(len(x0)), jac=True, method="L-BFGS-B",
                   bounds=list(zip((lo - x0) / scale, (hi - x0) / scale)),
                   options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter), ftol=1e-9))
    return np.clip(x0 + out.x * scale, lo, hi), float(out.fun)


def _move_ridge(theta, numax):
    """ΔΠ1 and ε_g of a start with δν_mag, a set, such that the visibility-weighted mean ridge stays
    where it was without the field (phase shift ~ P^5, linearised at P = 1/νmax)."""
    t = np.array(theta, float)
    dpi, ci, mag, a = t[0], t[7], t[9], t[10]
    cbar = ci * (1.0 - a) + (1.0 - ci) * (1.0 + 0.5 * a)
    P_c = 1e6 / numax
    s_c = cbar * mag * 1e6 / numax ** 2 / dpi               # phase shift at νmax (cycles)
    ds = 5.0 * s_c / P_c                                    # its derivative in P
    t[0] = 1.0 / (1.0 / dpi - ds)
    t[1] = t[1] + s_c - ds * P_c
    return t


def fit_mag(nu, snr, numax, dnu, eps, d02, g, star="star", verbose=False):
    """Fit δν_mag and a (with all gmodes parameters) from the gmodes solution g (a row of
    gmodes_fits.csv: dpi, eps_g, q, d01, rot, H0, gamma0, incl, jit, dlnL). Returns a dict."""
    t0 = time.time()
    sp = gm.prepare_spectrum(nu, snr, numax, dnu, eps, d02, star=star)
    data, res, keep = sp["data"], sp["res"], sp["keep"]
    sp["nu"] = np.asarray(nu, float)
    incl0 = float(g["incl"]) if np.isfinite(g["incl"]) else 90.0
    th_g = np.array([g["dpi"], g["eps_g"], g["q"], g["d01"], g["rot"], np.log(g["H0"]), np.log(g["gamma0"]),
                     np.cos(np.radians(incl0)) ** 2, g["jit"], 0.0, 0.0])
    sum_s = float(np.sum(sp["snr"][keep]))
    nll_g = float(_nll_mag(jnp.asarray(th_g), *data, 0.0, res, numax))
    dlnL_check = (sum_s - nll_g) - float(g["dlnL"])

    span = 1e6 / nu[keep][0] - 1e6 / nu[keep][-1]
    dpi_step = gm.DPI_PHASE_STEP * th_g[0] ** 2 / span
    lo = np.array([th_g[0] * (1 - DPI_REL), -np.inf, gm.WIDE["q_bounds"][0], gm.D01_BOUNDS[0], 0.0,
                   np.log(0.05), np.log(gm.G0_BOUNDS[0]), 0.0, gm.JIT_BOUNDS[0], 0.0, A_BOUNDS[0]])
    hi = np.array([th_g[0] * (1 + DPI_REL), np.inf, gm.WIDE["q_bounds"][1], gm.D01_BOUNDS[1],
                   gm.WIDE["rot_max"] * 1.2, np.log(1e4), np.log(gm.G0_BOUNDS[1]), 1.0, gm.JIT_BOUNDS[1],
                   MAG_MAX, A_BOUNDS[1]])
    scale = np.array([dpi_step, 0.02, 0.01, 0.005, 0.01, 0.3, 0.3, 0.1, 0.01, 0.01, 0.1])

    # null: δν_mag = 0 (a is then irrelevant; fixed at 0)
    lo0, hi0 = lo.copy(), hi.copy()
    lo0[9:] = hi0[9:] = 0.0
    th0, nll0 = _optimise(th_g, lo0, hi0, scale, data, res, numax)

    # magnetic: a grid of (δν_rot, δν_mag) starts around the null solution, each with the mean ridge
    # kept in place, optimised briefly; then the N_OPT best distinct ones fully
    starts = []
    for f in ROT_FAC:
        for mag in MAG_GRID:
            for a in A_GRID:
                for ci in CI_GRID:
                    t = th0.copy()
                    t[4], t[7], t[9], t[10] = min(th0[4] * f, hi[4]), ci, mag, a
                    t = _move_ridge(t, numax)
                    t[0] = np.clip(t[0], lo[0], hi[0])
                    starts.append(t)
    starts = np.array(starts)
    short = sorted((_optimise(t, lo, hi, scale, data, res, numax, broad=START_BROAD, maxiter=ITER_START)[::-1]
                    for t in starts), key=lambda x: x[0])
    picked = []
    for v, t in short:
        if any(abs(t[4] - u[4]) < 0.03 * th0[4] and abs(t[9] - u[9]) < 0.01 for u in picked):
            continue
        picked.append(t)
        if len(picked) >= N_OPT:
            break
    best = (nll0, th0.copy())
    for t in picked:
        th, val = _optimise(t, lo, hi, scale, data, res, numax)
        if val < best[0]:
            best = (val, th)
    nll1, th1 = best
    th1, nll1 = _optimise(th1, lo, hi, scale, data, res, numax)       # polish the winner

    # symmetric: a = 0
    los, his = lo.copy(), hi.copy()
    los[10] = his[10] = 0.0
    th_s = th1.copy(); th_s[10] = 0.0
    nll_s = min(_optimise(th_s, los, his, scale, data, res, numax)[1],
                _optimise(th0 + np.r_[np.zeros(9), 0.02, 0.0], los, his, scale, data, res, numax)[1])

    # errors from the Hessian over the free parameters (not on a bound)
    err = np.full(len(PARAMS), np.nan)
    cov = None
    try:
        H = np.asarray(_hess(jnp.asarray(th1), *data, 0.0, res, numax))
        tol = 1e-6 * np.maximum(1.0, np.abs(th1))
        free = [i for i in range(len(th1)) if not np.isfinite(lo[i]) or lo[i] + tol[i] < th1[i] < hi[i] - tol[i]]
        cov = np.full((len(th1), len(th1)), np.nan)
        cov[np.ix_(free, free)] = np.linalg.inv(H[np.ix_(free, free)])
        d = np.diag(cov)
        err = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        pass

    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit, mag, a = th1
    asym = 3.0 * a * mag
    e_asym = np.nan
    if cov is not None:
        J = np.zeros(len(th1)); J[9], J[10] = 3.0 * a, 3.0 * mag
        if mag > 1e-6 and np.isfinite(cov[9, 9]):                    # a on a bound: its variance is nan
            ii = [9] + ([10] if np.isfinite(cov[10, 10]) else [])
            v = J[ii] @ cov[np.ix_(ii, ii)] @ J[ii]
            e_asym = float(np.sqrt(v)) if v > 0 else np.nan
    incl = float(np.degrees(np.arccos(np.sqrt(np.clip(ci, 0, 1)))))
    e_incl = (float(np.degrees(err[7] / (2 * np.sqrt(max(ci * (1 - ci), 1e-9)))))
              if np.isfinite(err[7]) else np.nan)
    dlnL_mag, dlnL_asym = nll0 - nll1, nll_s - nll1
    detect = bool(mag >= DETECT_SIGMA * err[9] and dlnL_mag >= DLNL_MAG) if np.isfinite(err[9]) else bool(
        dlnL_mag >= DLNL_MAG and mag > 0.5 * MAG_MAX)
    detect_asym = bool(np.isfinite(e_asym) and abs(asym) >= 2 * e_asym and dlnL_asym >= DLNL_ASYM)
    flags = []
    if mag > MAG_MAX - 1e-3:
        flags.append("mag_bound")
    if detect and (a < A_BOUNDS[0] + 1e-3 or a > A_BOUNDS[1] - 1e-3):
        flags.append("a_bound")
    if mag > rot:
        flags.append("mag_gt_rot")
    if ci < CI_LOW:
        flags.append("doublet")
    if ci > CI_HIGH:
        flags.append("pole_on")
    if min(dpi - lo[0], hi[0] - dpi) < 1e-3 * dpi:
        flags.append("dpi_edge")

    modes = gm.predict_modes(th1[:9], sp["rad"], nu[keep][0] - 0.5 * dnu, nu[keep][-1] + 0.5 * dnu,
                             shift=mag_shift(th1, numax))
    if verbose:
        print(f"{star}: null ΔΠ1={th0[0]:.3f} rot={th0[4]:.4f} | mag={mag:.4f}±{err[9]:.4f} a={a:.2f}±{err[10]:.2f} "
              f"rot={rot:.4f} ΔΠ1={dpi:.3f}  dlnL_mag={dlnL_mag:.1f} dlnL_asym={dlnL_asym:.1f}  "
              f"[{time.time() - t0:.1f} s]")
    return dict(
        star=star, numax=numax, dnu=sp["rad"]["dnu"], incl=incl, e_incl=e_incl,
        dpi=dpi, e_dpi=err[0], eps_g=eps_g % 1.0, e_eps_g=err[1], q=q, e_q=err[2], d01=d01,
        rot=rot, e_rot=err[4], mag=mag, e_mag=err[9], a=a, e_a=err[10], asym=asym, e_asym=e_asym,
        dlnL_mag=dlnL_mag, dlnL_asym=dlnL_asym, detect=detect, detect_asym=detect_asym,
        dpi_0=th0[0], eps_g_0=th0[1] % 1.0, q_0=th0[2], rot_0=th0[4], dlnL_check=dlnL_check,
        n_start=len(starts), flag=";".join(flags), seconds=time.time() - t0,
        # for plotting
        theta=th1, theta0=th0, sp=sp, snr=np.asarray(snr, float), modes=modes)


# ------------------------------------------------------------------------------- plot

def plot_mag(r):
    import matplotlib.pyplot as plt
    sp, numax, dnu = r["sp"], r["numax"], r["dnu"]
    nu, keep, ns = sp["nu"], sp["keep"], sp["ns"]
    sm = np.convolve(sp["snr"], np.ones(3) / 3, mode="same")
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2], hspace=0.25, wspace=0.18)
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1], sharey=None)
    axs = fig.add_subplot(gs[1, :])
    cols = {-1: "tab:blue", 0: "tab:red", 1: "tab:green"}
    for ax, th, title in ((ax0, r["theta0"], "null: no field"), (ax1, r["theta"], "magnetic")):
        dpi, rot = th[0], th[4]
        ph = gm.tau_phase(nu, ns, th[:4]) % 1.0
        i = np.flatnonzero(keep & (sm > 2.5))
        for k in (0, 1):
            ax.scatter(ph[i] + k, nu[i], s=np.clip(sm[i], 0, 60) * 0.5, c="k", lw=0, alpha=0.4, rasterized=True)
        f = np.linspace(nu[keep][0], nu[keep][-1], 600)
        sh = mag_shift(th, numax)
        for m in (-1, 0, 1):
            x = -(m * rot + sh(m, f)) * 1e6 / f ** 2 / dpi
            for k in (-1, 0, 1, 2):
                xx = x % 1.0 + k
                brk = np.r_[False, np.abs(np.diff(xx)) > 0.5]
                ax.plot(np.where(brk, np.nan, xx), f, color=cols[m], lw=1.0, alpha=0.8,
                        label=f"m={m:+d}" if k == 0 else None)
        ax.set_xlim(0, 2); ax.set_ylim(nu[keep][0], nu[keep][-1])
        ax.set_xlabel(r"$\tau$ mod $\Delta\Pi_1$  [$\Delta\Pi_1$]")
        ax.set_ylabel(r"$\nu$ [$\mu$Hz]")
        txt = (f"{title}\nΔΠ1={dpi:.2f} s  ε_g={th[1] % 1:.3f}  q={th[2]:.3f}\nδν_rot={rot:.4f} μHz")
        if th[9] > 0:
            txt += f"\nδν_mag={th[9]:.4f} μHz  a={th[10]:.2f}"
        ax.set_title(txt, fontsize=9, loc="left")
    ax0.legend(loc="upper right", fontsize=8)
    c = np.clip(numax, nu[keep][0] + 1.5 * dnu, nu[keep][-1] - 1.5 * dnu)   # νmax can lie above Nyquist
    w = (nu > c - 1.5 * dnu) & (nu < c + 1.5 * dnu)
    axs.plot(nu[w], r["snr"][w], color="0.6", lw=0.5)
    axs.plot(nu[w], model_spectrum(r["theta0"], sp, numax)[w], color="k", lw=0.9, label="null")
    axs.plot(nu[w], model_spectrum(r["theta"], sp, numax)[w], color="tab:orange", lw=0.9, label="magnetic")
    md = r["modes"]
    md = md[(md["nu"] > nu[w][0]) & (md["nu"] < nu[w][-1]) & (md["zeta"] > 0.3)]
    ymax = np.percentile(r["snr"][w], 99.8)
    for m in (-1, 0, 1):
        axs.plot(md.loc[md["m"] == m, "nu"], np.full((md["m"] == m).sum(), 0.95 * ymax), "v", ms=4, color=cols[m])
    axs.set_ylim(0, ymax); axs.set_xlim(nu[w][0], nu[w][-1])
    axs.set_xlabel(r"$\nu$ [$\mu$Hz]"); axs.set_ylabel("S/B"); axs.legend(loc="upper left", fontsize=8)
    det = ("detected" if r["detect"] else "not detected") + (", asymmetric" if r["detect_asym"] else "")
    fig.suptitle(f"{r['star']}  νmax={numax:.1f} μHz  Δν={dnu:.3f} μHz  i={r['incl']:.0f}°   "
                 f"δν_mag = {r['mag']:.4f} ± {r['e_mag']:.4f} μHz, a = {r['a']:.2f} ± {r['e_a']:.2f}, "
                 f"3aδν_mag = {r['asym']:.4f} ± {r['e_asym']:.4f}   ΔlnL mag {r['dlnL_mag']:.1f}, "
                 f"asym {r['dlnL_asym']:.1f}  ({det}) {r['flag']}", fontsize=10)
    return fig


# ------------------------------------------------------------------------- folder mode

def _one(job):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    star = job["star"]
    try:
        d = pd.read_parquet(job["path"])
        nu = d["freq_uHz"].to_numpy()
        snr, _ = clean_spikes(nu, d["snr"].to_numpy(), job["numax"], job["dnu"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = fit_mag(nu, snr, job["numax"], job["dnu"], job["eps"], job["d02"], job["g"], star=star)
        out = Path(job["out"])
        (out / "modes").mkdir(parents=True, exist_ok=True)
        r["modes"].assign(star=star).to_csv(out / "modes" / f"{star}_modes.csv", index=False, float_format="%.5f")
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig = plot_mag(r)
                fig.savefig(job["plot_path"], dpi=100, bbox_inches="tight")
            plt.close(fig)
        row = {k: r[k] for k in RESULT_COLS}
        return row, (f"{star}  δν_mag={r['mag']:.4f}±{r['e_mag']:.4f}  a={r['a']:+.2f}±{r['e_a']:.2f}  "
                     f"δν_rot={r['rot']:.3f}  ΔlnL={r['dlnL_mag']:.1f}/{r['dlnL_asym']:.1f}"
                     f"{'  DETECT' if r['detect'] else ''}  {r['flag']}  check {r['dlnL_check']:+.1f}  "
                     f"[{r['seconds']:.1f} s]")
    except Exception as e:
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"


def select_stars(g):
    """RGB stars with a gmodes fit without flags other than ALLOWED_FLAGS and a measured splitting."""
    flag = g["flag"].fillna("").astype(str).map(lambda f: set(f.split(";")) - ALLOWED_FLAGS - {""})
    rgb = ~((g["dpi"] > DPI_RC_CUT) & (g["numax"] < NUMAX_RC_MAX))
    return g[rgb & (flag.map(len) == 0) & (g["rot"] > 0) & (g["dpi"] <= DPI_MAX)]


def main():
    from . import batch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true", help="every selected RGB star (see select_stars)")
    p.add_argument("--bg-dir", required=True)
    p.add_argument("--bg-fits", default=None)
    p.add_argument("--pmodes-csv", required=True)
    p.add_argument("--gmodes-csv", required=True)
    p.add_argument("--out", default="gmodes_mag")
    p.add_argument("--plot-dir", default=None)
    p.add_argument("-o", "--output", default=None, help="figure file (single star)")
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only the first N selected stars (testing)")
    args = p.parse_args()
    bg_dir, out = Path(args.bg_dir), Path(args.out)
    bg = pd.read_csv(args.bg_fits or bg_dir / "background_fits.csv").set_index("star")
    pm = pd.read_csv(args.pmodes_csv).set_index("star")
    g = pd.read_csv(args.gmodes_csv)
    sel = select_stars(g) if args.all else g[g["star"].isin([batch.star_name(s) for s in args.stars])]
    if args.limit:
        sel = sel.iloc[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    csv_path = out / "gmodes_mag_fits.csv"
    done = set(pd.read_csv(csv_path)["star"]) if args.skip_done and csv_path.exists() else set()
    jobs = []
    for _, row in sel.iterrows():
        star = row["star"]
        if star in done:
            continue
        pr = pm.loc[star]
        jobs.append(dict(star=star, path=str(bg_dir / f"{star}.bg.parquet"), numax=float(bg.loc[star, "numax"]),
                         dnu=float(pr["dnu"]), eps=float(pr["eps"]), d02=float(pr["d02"]), g=row.to_dict(),
                         out=str(out), plot_path=(str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir
                                                  else (args.output if len(sel) == 1 else None))))
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, RESULT_COLS, sort="numax"),
                                 every=20)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)


if __name__ == "__main__":
    main()
