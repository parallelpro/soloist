"""Buoyancy glitches in the cores of clump stars: a step-like glitch in the Brunt-Väisälä frequency,
fitted with the dipole mixed modes (Cunha et al. 2019, MNRAS 490, 909; Vrard et al. 2022, Nat. Comm.
13, 7553; Cunha et al. 2024, A&A 687, A100), on top of a soloist.gmodes solution.

Folder mode (the same inputs as soloist.gmodes plus its fits):

    python -m soloist.gmodes_glitch --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv \\
        --gmodes-csv gmodes/gmodes_fits.csv --out gmodes_glitch --plot-dir gmodes_glitch_plot --all -j 10
    python -m soloist.gmodes_glitch --bg-dir bg ... KIC3544063 -o fig.png      # one star, save figure
    python -m soloist.gmodes_glitch ... --stars-file list.txt                # stars named in a file

--all takes the stars whose gmodes ΔΠ1 is in the clump range (numax < NUMAX_RC_MAX, ΔΠ1 > DPI_RC_CUT)
and whose fit has no flag that marks a weak or missing g-mode pattern (BAD_FLAGS); named stars are
fitted whatever their flags.

Model
-----
The glitch phase Φ enters the g-mode phase of the mixed-mode condition (Vrard et al. 2022, eq. 3):

    ν = ν_p + Δν/π arctan{ q tan[ π (1/(ν ΔΠ1) - ε_g) + Φ ] }

so in the stretched period of soloist.gmodes every ridge is moved by Φ/π cycles (all m alike):
τ/ΔΠ1 - ε_g = k - Φ/π. For a step in N at relative buoyancy radius x* (Cunha et al. 2019, 2024 eq. 16;
Vrard et al. 2022 eq. 4, the same expression),

    Φ = arccot[ -2 / (A sin 2β) - cot β ]  =  -arg(1 + R e^{2iβ})
    β = π x* P / ΔΠ1 + π/4 + δ  [+ φ]          R = A / (2 + A)

with P the mode period, A = N_in/N_out - 1 the step, R the reflection coefficient of the step and δ a
phase (Vrard's ε). Vrard et al. add the coupling phase φ = arctan(q / tan θ_p) to β (--phase vrard);
Cunha et al. (2024) add it only for glitches in the outer half of the cavity (--phase cunha, the
default: no φ; x* < 1/2 is the inner half). With φ in β the glitch phase runs through a full cycle
at every p mode, which acts like a change of the coupling; on the Vrard et al. stars that form fits far
worse (see validation). The sign of A is a shift of δ by π/2, so R >= 0 and δ is quoted modulo π.
Small glitch: δτ = (ΔΠ1/2π) A sin 2β; the ridge oscillates in P with the period τ_sig = ΔΠ1 / x* and a
peak displacement arcsin(R)/π ΔΠ1 (column amp_sig, in units of ΔΠ1).

Curvature. A glitch whose period is longer than the observed range only bends the ridge, and so does
anything else that makes the period spacing drift (higher-order asymptotic terms, a frequency-dependent
q). The fits therefore also have a smooth term, ΔΠ1 changing linearly with the period,
ΔΠ(P) = ΔΠ1 [1 + κ (P - P_max)/P_max] with P_max = 1/νmax, i.e. a ridge offset
-κ (P - P_max)² / (2 ΔΠ1 P_max) cycles. Four models are fitted:

    M0  no glitch, κ = 0             (null)
    M1  no glitch, κ free            (curved ridge)
    M2  glitch, κ = 0                (columns *_nc: Vrard et al. also fitted without curvature)
    M3  glitch, κ free               (the glitch solution: columns dpi ... kappa, xs, A, delta)

    dlnL_curv = lnL(M1) - lnL(M0)    the ridge is bent
    dlnL_nc   = lnL(M2) - lnL(M0)    a glitch without a curvature term (3 parameters)
    dlnL_osc  = lnL(M3) - lnL(M1)    a glitch beyond the curvature: the detection statistic
    dlnL_gm   = lnL(M3) - lnL(stored gmodes solution evaluated here)

Fit
---
The S/B spectrum, window, masks and l=0,2 profiles are rebuilt as in soloist.gmodes
(gmodes.prepare_spectrum). The gmodes solution of a clump star with a glitch is often wrong (the
glitch is read as a fast rotation, or as a compromise ΔΠ1 a few % off), so the fit searches again:

  scan      the peak list (gmodes.find_peaks) scored with the Fourier ridge kernel of
            gmodes.coarse_search on a grid of ΔΠ1 (gmodes value ± DPI_SCAN, phase-slip step
            DPI_PHASE_STEP), δν_rot (ROT_SCAN and the gmodes value), x* (XS_RANGE, step: XS_PHASE_STEP rad of glitch
            phase across the peaks), δ (N_DELTA) and R (R_SCAN, plus R = 0: no glitch), ε_g
            maximised by FFT; q and d01 at the gmodes values, κ = 0.
  M0        the best N_NULL distinct no-glitch seeds and the gmodes solution itself, briefly on a broadened likelihood, the N_NULL_OPT best fully (L-BFGS-B, jax
            gradients); once more from the glitch optimum with the glitch removed (same ΔΠ1 basin).
  M2        the best N_SEED distinct glitch seeds briefly, the N_OPT best fully.
  M1, M3    from the M0 / M2 optima (and from each other with the glitch removed / added) with κ
            starting at 0 and ±KAPPA_START.

Bounds as in gmodes --wide (q 0.03-1, δν_rot up to 2.4 μHz, no clump cap; d01, Γ0, jitter as gmodes); ΔΠ1
within DPI_SCAN of the gmodes value. A fast splitting and a glitch can stand in for each other in clump stars
(the gmodes --wide fits of the Vrard+22 glitch stars have δν_rot up to 1.4 μHz); the likelihood decides.
(The validation numbers below were measured with tighter bounds, q <= 0.6 and δν_rot <= 0.15 μHz.) Errors from
the Hessian of M3 (nan on a bound); they are formal.

Flags
    xs_edge     x* at a bound of XS_RANGE
    r_bound     R at R_MAX
    rot_bound   δν_rot at ROT_MAX (M3)
    kappa_bound κ at ±KAPPA_MAX (M3)
    lt1cycle    τ_sig longer than the period range of the peaks: less than one glitch cycle seen, x*
                poorly constrained (a strong step is still detectable from a single jump of the ridge)
    dpi_shift   M3 ΔΠ1 more than 1% from the gmodes value
    dpi_jump    M3 ΔΠ1 more than 1% from the M1 value: the glitch comes with another ΔΠ1. 89% of the false
                alarms in the no-glitch simulations carry it, but so do 12 of the 23 Vrard+22 stars (their
                M3 ΔΠ1 is the closer to Vrard's), so it is a warning, not a veto
    dpi_edge    ΔΠ1 at the edge of the scanned range

Detection: dlnL_osc >= DLNL_OSC. See the validation section for the calibration.

Validation
    Vrard et al. (2022) sample, reconstructed (Vrard+16 clump stars, M < 1.9 Msun, by KIC number; 367 fitted,
    6 whose gmodes ΔΠ1 is not in the clump range stop with an error):
    - their 23 glitch stars: dlnL_osc 30-163, all detected (18 above 50); the other 344 stars: 119 (35%)
      above 30, 65 above 50. Without the curvature term (dlnL_nc) the numbers are larger: a strong step bends
      the ridge as well, but a curvature alone explains little of it (dlnL_curv >= 20 for 13% of the sample).
    - ΔΠ1 of the 23 stars within 1% of Vrard's: 78% (gmodes: 48%; the glitch was read as a fast rotation or
      a ΔΠ1 a few % off). For the other stars the glitch fit does not change the agreement with Vrard+16 (47%).
    - x*: ours is 0.66x theirs (median; 39% within 30%), A 1.5x. The profile likelihood in x* is flat
      below ~0.02 for their stars (about one glitch cycle seen, often a single jump of the ridge), and
      their x* is a lower local optimum here. The injections below recover x* without bias, so the
      difference is in the data treatment (their fit used stretched periods of identified modes).
    - phase convention: the cunha form fits better for 23/23 (median dlnL 101 vs 13, no curvature term).
    Simulations from the M1 fit of 200 sample stars (χ² noise, same masks):
    - no glitch: dlnL_osc >= 20 / 30 / 50 in 4.6 / 2.0 / 0.5% (89% of those with ΔΠ1 > 1% off the truth).
    - Vrard-like glitches (x*, A drawn from their Table 1, δ uniform): 40% reach dlnL_osc >= 30; x* median
      ratio 1.06 (53% within 30%), A 0.95.
    These simulations only contain noise: real spectra have other departures from the asymptotic pattern,
    so the false-alarm rate on real stars is a lower limit.
    Speed: 2.8 s per star per worker once compiled (12 stars across νmax). The fit is chaotic in the last digits:
    of 60 stars fitted twice, the second time with S/B scaled by 1 + 1e-9, ΔΠ1 moved by > 0.1% for 9, ΔlnL_osc by
    > 1 for 16 (up to 12), x* by > 5% for 10, a flag changed for 10, `detect` for none.

Outputs: <out>/gmodes_glitch_fits.csv (one row per star), <out>/modes/<star>_modes.csv (l=1
frequencies of M3), <plot-dir>/<star>.png (stretched period echelles of the peak list with M1 and M3,
and the spectrum with both models).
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

DPI_SCAN = 0.10                  # ΔΠ1 scanned within this fraction of the gmodes value
DPI_LIMITS = (140.0, 450.0)      # ... and within these limits (s)
ROT_SCAN = (0.0, 0.03, 0.06, 0.10)   # μHz, δν_rot of the scan (0: singlet)
ROT_MAX = 1.2 * gm.WIDE["rot_max"]  # μHz, upper bound of δν_rot: as gmodes --wide (2.4 μHz, no clump cap)
Q_BOUNDS = gm.WIDE["q_bounds"]     # q: as gmodes --wide (0.03-1)
XS_RANGE = (0.008, 0.20)         # relative buoyancy radius x* of the step
XS_PHASE_STEP = 1.0              # x* grid step: change of the glitch phase 2β across the peaks (rad)
N_DELTA = 8                      # δ grid over [0, π)
R_SCAN = (0.3, 0.55, 0.75)       # reflection coefficients of the scan (A = 0.86, 2.4, 6)
R_MAX = 0.92                     # bound of R (A = 23)
KAPPA_MAX, KAPPA_START = 0.5, 0.1    # bound and starts of the curvature κ = dlnΔΠ / dlnP
N_SEED, N_NULL = 16, 5           # distinct glitch / no-glitch seeds taken from the scan
N_NULL_OPT = 3                   # no-glitch starts given the full optimisation
START_BROAD, ITER_START = 0.02, 40
N_OPT = 4                        # glitch seeds given the full optimisation
ITER = 150
DLNL_OSC = 30.0                  # detection threshold: 2% false alarms on no-glitch simulations
NUMAX_RC_MAX, DPI_RC_CUT = 120.0, 140.0     # clump: νmax < NUMAX_RC_MAX [μHz] and ΔΠ1 > DPI_RC_CUT [s]
BAD_FLAGS = {"no_comb", "few_peaks", "low_snr", "broad"}

PARAMS = gm.PARAMS + ["xs", "delta", "R", "kappa"]
RESULT_COLS = ["star", "numax", "dnu", "phase", "incl",
               "dpi", "e_dpi", "eps_g", "e_eps_g", "q", "e_q", "d01", "rot", "e_rot", "kappa", "e_kappa",
               "xs", "e_xs", "A", "e_A", "R", "e_R", "delta", "e_delta", "tau_sig", "amp_sig", "n_cycles",
               "dlnL_curv", "dlnL_osc", "dlnL_nc", "dlnL_gm", "detect",
               "dpi_nc", "xs_nc", "A_nc", "delta_nc",
               "dpi_0", "eps_g_0", "q_0", "d01_0", "rot_0", "dpi_1", "kappa_1", "dpi_gm", "rot_gm",
               "n_peaks", "flag", "seconds"]


# ------------------------------------------------------------------------------ model

def glitch_phase(P, phic, dpi, xs, delta, R, coupled=False, xp=jnp):
    """Φ (rad) of a step-like glitch at the periods P (s); phic = arctan(q / tan θ_p) (rad)."""
    u = 2.0 * (np.pi * xs * P / dpi + 0.25 * np.pi + delta + (phic if coupled else 0.0))
    return -xp.arctan2(R * xp.sin(u), 1.0 + R * xp.cos(u))


def _phic(ns, q, d01, xp=jnp):
    th = np.pi * (ns - 0.5 - d01)
    return xp.arctan2(q * xp.cos(th), xp.sin(th))


def ridge_shift(theta, nu, ns, pm, coupled=False, xp=jnp):
    """Ridge offset (cycles) at the frequencies nu: Φ/π plus the curvature term."""
    dpi, q, d01, xs, delta, R, kappa = (theta[i] for i in (0, 2, 3, 9, 10, 11, 12))
    P = 1e6 / nu
    return (glitch_phase(P, _phic(ns, q, d01, xp), dpi, xs, delta, R, coupled, xp) / np.pi
            - kappa * (P - pm) ** 2 / (2.0 * dpi * pm))


def _nll_gl(theta, nu, s, ns, dns, env, wt, sA, cA, broad, res, pm, coupled):
    sh = ridge_shift(theta, nu, ns, pm, coupled)
    m = gm._model(theta[:9], nu, ns, dns, env, broad, res, sh, sh, trig=(sA, cA))[0]
    return jnp.sum(wt * (jnp.log(m) + s / m))


_VG = {c: jax.jit(jax.value_and_grad(lambda t, *a, c=c: _nll_gl(t, *a, c))) for c in (True, False)}
_HESS = {c: jax.jit(jax.hessian(lambda t, *a, c=c: _nll_gl(t, *a, c))) for c in (True, False)}


def model_spectrum(theta, sp, coupled=False):
    """Model S/B on the full frequency grid (times the l=0,2 profiles, as plotted)."""
    nu = jnp.asarray(sp["nu"])
    env = jnp.asarray(np.exp(-0.5 * ((sp["nu"] - sp["numax"]) / sp["env_sig"]) ** 2) / sp["bg"])
    th = jnp.asarray(theta)
    sh = ridge_shift(th, nu, jnp.asarray(sp["ns"]), 1e6 / sp["numax"], coupled)
    m = gm._model(th[:9], nu, jnp.asarray(sp["ns"]), jnp.asarray(sp["dns"]), env, 0.0, sp["res"], sh, sh)[0]
    return np.asarray(m) * sp["bg"]


def shift_uhz(theta, rad, numax, coupled=False):
    """shift(m, nu) for gmodes.predict_modes: glitch and curvature as a shift (μHz) of the pure g modes."""
    def f(m, nu):
        ns, _ = gm.radial_order(nu, rad)
        return ridge_shift(theta, nu, ns, 1e6 / numax, coupled, np) * theta[0] * nu ** 2 * 1e-6
    return f


# ------------------------------------------------------------------------------- scan

def scan(nu_pk, w_pk, ns_pk, dpi_grid, q, d01, xs_grid, coupled=False, rot_scan=ROT_SCAN,
         r_scan=R_SCAN, n_delta=N_DELTA, n_harm=gm.N_HARM, n_eps=gm.N_EPS):
    """Ridge score of the peak list (as gmodes.coarse_search) on the grid ΔΠ1 x glitch x δν_rot.

    The glitch axis is (x*, δ, R) for every R in r_scan plus one R = 0 entry (no glitch, last).
    Returns Z [D, G, n_rot] (normalised score, maximised over ε_g), EP (best ε_g), and the glitch
    table [G, 3]."""
    P = 1e6 / nu_pk
    g = gm._g(ns_pk, q, d01)                                 # cycles
    phic = np.pi * g
    dl = np.arange(n_delta) * np.pi / n_delta
    tab = np.array([(x, d, r) for r in r_scan for x in xs_grid for d in dl] + [(xs_grid[0], 0.0, 0.0)])
    xs, de, R = (tab[:, i, None] for i in range(3))
    ks = np.arange(1, n_harm + 1)
    D, G, NR = len(dpi_grid), len(tab), len(rot_scan)
    Z = np.empty((D, G, NR), np.float32)
    EP = np.empty((D, G, NR), np.float32)
    c = np.where(np.asarray(rot_scan)[:, None] > 0, gm.CI_TRIPLET, 1.0)
    for i, dpi in enumerate(dpi_grid):
        u = 2.0 * (np.pi * xs * P[None, :] / dpi + 0.25 * np.pi + de + (phic[None, :] if coupled else 0.0))
        s = -np.arctan2(R * np.sin(u), 1.0 + R * np.cos(u)) / np.pi       # [G, N]
        E1 = np.exp(2j * np.pi * ((P / dpi + g)[None, :] + s)).astype(np.complex64)
        x = 2.0 * np.pi * np.outer(rot_scan, P * P * 1e-6 / dpi)          # [NR, N]
        F = np.zeros((G, NR, n_eps // 2 + 1), np.complex64)
        var = np.zeros(NR)
        Ek = np.ones_like(E1)
        for k in ks:
            Ek = Ek * E1
            a = (w_pk[None, :] * (c + (1.0 - c) * np.cos(k * x))).astype(np.float32)   # [NR, N]
            F[:, :, k] = np.conj(Ek @ a.T)
            var += 0.5 * (a * a).sum(axis=1)
        T = np.fft.irfft(F, n=n_eps, axis=-1)                   # [G, NR, n_eps]
        j = T.argmax(axis=-1)
        Z[i] = np.take_along_axis(T, j[..., None], -1)[..., 0] * (0.5 * n_eps) / np.sqrt(var)[None, :]
        EP[i] = j / n_eps
    return Z, EP, tab


def pick_seeds(Z, EP, tab, dpi_grid, n_gl=N_SEED, n_null=N_NULL, rot_scan=ROT_SCAN):
    """Best distinct glitch seeds (blocking ±1 ΔΠ1 step and ±2 x* steps around each pick) and
    no-glitch seeds (±1 ΔΠ1 step). Returns lists of dicts."""
    xs_u = np.unique(tab[:-1, 0])
    ixs = np.searchsorted(xs_u, tab[:, 0])
    null = tab[:, 2] == 0
    gl, nl = [], []
    for o in np.argsort(Z, axis=None)[::-1]:
        idp, ig, ir = np.unravel_index(o, Z.shape)
        d = dict(idp=int(idp), dpi=float(dpi_grid[idp]), eps_g=float(EP[idp, ig, ir]), rot=float(rot_scan[ir]),
                 xs=float(tab[ig, 0]), delta=float(tab[ig, 1]), R=float(tab[ig, 2]), ixs=int(ixs[ig]),
                 z=float(Z[idp, ig, ir]))
        if null[ig]:
            if len(nl) < n_null and not any(abs(c["idp"] - d["idp"]) <= 1 for c in nl):
                nl.append(d)
        elif len(gl) < n_gl and not any(abs(c["idp"] - d["idp"]) <= 1 and abs(c["ixs"] - d["ixs"]) <= 2
                                        for c in gl):
            gl.append(d)
        if len(gl) >= n_gl and len(nl) >= n_null:
            break
    return gl, nl


# -------------------------------------------------------------------------------- fit

def _optimise(theta, lo, hi, scale, data, res, pm, coupled, broad=0.0, maxiter=ITER):
    x0 = np.clip(np.asarray(theta, float), lo, hi)
    vg = _VG[coupled]

    def f(u):
        v, g = vg(jnp.asarray(x0 + u * scale), *data, broad, res, pm)
        return float(v), np.asarray(g) * scale

    out = minimize(f, np.zeros(len(x0)), jac=True, method="L-BFGS-B",
                   bounds=list(zip((lo - x0) / scale, (hi - x0) / scale)),
                   options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter), ftol=1e-9))
    return np.clip(x0 + out.x * scale, lo, hi), float(out.fun)


def fit_glitch(nu, snr, numax, dnu, eps, d02, g, star="star", coupled=False, sim=None, verbose=False, _sp=None):
    """Fit a step-like buoyancy glitch and a ridge curvature (with all gmodes parameters) starting from
    the gmodes solution g (a row of gmodes_fits.csv: dpi, eps_g, q, d01, rot, H0, gamma0, incl, jit).
    Returns a dict.

    sim: optional dict(theta=13 parameters, seed=int): replace the spectrum in the window by that
    model times χ² (2 dof) noise first (null / injection tests; the same masks and l=0,2 profiles)."""
    t0 = time.time()
    if not (DPI_LIMITS[0] < g["dpi"] * (1 + DPI_SCAN) and g["dpi"] * (1 - DPI_SCAN) < DPI_LIMITS[1]):
        raise ValueError(f"{star}: gmodes ΔΠ1 = {g['dpi']:.1f} s is not in the clump range")
    sp = _sp if _sp is not None else gm.prepare_spectrum(nu, snr, numax, dnu, eps, d02, star=star)
    nu = np.asarray(nu, float)
    sp.update(nu=nu, numax=numax)
    keep, res = sp["keep"], sp["res"]
    pm = 1e6 / numax
    if sim is not None:
        sp = dict(sp)
        m = model_spectrum(sim["theta"], sp, coupled) / sp["bg"]
        rng = np.random.default_rng(sim.get("seed", 0))
        s_new = sp["snr"].copy()
        s_new[keep] = m[keep] * rng.exponential(size=keep.sum())
        sp["snr"] = s_new
        d = list(sp["data"])
        d[1] = gm._pad([s_new[keep]], [1.0])[0]
        sp["data"] = d
    data = sp["data"]
    snr_w = sp["snr"]

    def opt(u, lo_, hi_, broad=0.0, maxiter=ITER):
        return _optimise(u, lo_, hi_, scale, data, res, pm, coupled, broad, maxiter)

    incl0 = float(g["incl"]) if np.isfinite(g["incl"]) else 90.0
    th_g = np.array([g["dpi"], g["eps_g"], g["q"], g["d01"], g["rot"], np.log(g["H0"]), np.log(g["gamma0"]),
                     np.cos(np.radians(incl0)) ** 2, g["jit"], XS_RANGE[0], 0.0, 0.0, 0.0])
    nll_gm = float(_VG[coupled](jnp.asarray(th_g), *data, 0.0, res, pm)[0])

    # ---- scan on the peak list
    pk, h_pk = gm.find_peaks(nu, snr_w, keep)
    if len(pk) < 5:
        raise ValueError(f"{star}: only {len(pk)} peaks above S/B {gm.PEAK_THR}")
    w_pk = np.sqrt(np.minimum(h_pk, 100.0))
    P_pk = 1e6 / nu[pk]
    span_pk = P_pk.max() - P_pk.min()
    span = 1e6 / nu[keep][0] - 1e6 / nu[keep][-1]
    d_lo = max(DPI_LIMITS[0], g["dpi"] * (1 - DPI_SCAN))
    d_hi = min(DPI_LIMITS[1], g["dpi"] * (1 + DPI_SCAN))
    dpi_grid = [d_lo]
    while dpi_grid[-1] < d_hi:
        dpi_grid.append(dpi_grid[-1] + gm.DPI_PHASE_STEP * dpi_grid[-1] ** 2 / span_pk)
    dpi_grid = np.array(dpi_grid)
    xs_step = XS_PHASE_STEP * g["dpi"] / (2 * np.pi * span_pk)
    xs_grid = np.arange(XS_RANGE[0], XS_RANGE[1] + 1e-9, xs_step)
    rot_scan = ROT_SCAN + ((float(g["rot"]),) if g["rot"] > ROT_SCAN[-1] else ())   # + the gmodes splitting
    Z, EP, tab = scan(nu[pk], w_pk, sp["ns"][pk], dpi_grid, float(g["q"]), float(g["d01"]), xs_grid, coupled,
                      rot_scan=rot_scan)
    seeds_gl, seeds_nl = pick_seeds(Z, EP, tab, dpi_grid, rot_scan=rot_scan)
    t_scan = time.time() - t0

    # bounds of M3; the other models fix parts of them
    lo = np.array([d_lo, -np.inf, Q_BOUNDS[0], gm.D01_BOUNDS[0], 0.0, np.log(0.05),
                   np.log(gm.G0_BOUNDS[0]), 0.0, gm.JIT_BOUNDS[0], XS_RANGE[0], -np.inf, 0.0, -KAPPA_MAX])
    hi = np.array([d_hi, np.inf, Q_BOUNDS[1], gm.D01_BOUNDS[1], ROT_MAX, np.log(1e4),
                   np.log(gm.G0_BOUNDS[1]), 1.0, gm.JIT_BOUNDS[1], XS_RANGE[1], np.inf, R_MAX, KAPPA_MAX])
    scale = np.array([gm.DPI_PHASE_STEP * g["dpi"] ** 2 / span, 0.02, 0.01, 0.005, 0.01, 0.3, 0.3, 0.1, 0.01,
                      0.3 * xs_step, 0.1, 0.05, 0.02])

    def bounds(glitch, curv):
        lo_, hi_ = lo.copy(), hi.copy()
        if not glitch:
            lo_[9:12], hi_[9:12] = [XS_RANGE[0], 0.0, 0.0], [XS_RANGE[0], 0.0, 0.0]
        if not curv:
            lo_[12] = hi_[12] = 0.0
        return lo_, hi_

    B0, B1, B2, B3 = bounds(False, False), bounds(False, True), bounds(True, False), bounds(True, True)

    def theta_of(c):
        ci = gm.CI_TRIPLET if c["rot"] > 0 else 1.0
        return np.array([c["dpi"], c["eps_g"], g["q"], g["d01"], c["rot"], th_g[5], th_g[6], ci, th_g[8],
                         c["xs"], c["delta"], c["R"], 0.0])

    def best_of(starts, B, n_full):
        """Brief broadened passes from every start, full optimisation of the n_full best."""
        short = sorted((opt(u, *B, START_BROAD, ITER_START)[::-1] for u in starts), key=lambda x: x[0])
        return min((opt(u, *B)[::-1] for _, u in short[:n_full]), key=lambda x: x[0])

    # ---- M0: gmodes solution and the best no-glitch seeds
    nll0, th0 = best_of([th_g.copy()] + [theta_of(c) for c in seeds_nl], B0, N_NULL_OPT)

    # ---- M2: the glitch seeds, plus the M0 optimum with the best glitch seed near its ΔΠ1
    starts = [theta_of(c) for c in seeds_gl]
    near = [c for c in seeds_gl if abs(c["dpi"] / th0[0] - 1) < 0.01]
    if near:
        u = th0.copy(); u[9:12] = [near[0]["xs"], near[0]["delta"], near[0]["R"]]
        starts.append(u)
    nll2, th2 = best_of(starts, B2, N_OPT)
    if nll2 > nll0:
        nll2, th2 = nll0, th0.copy()

    def strip(u):
        u = u.copy(); u[9:12] = [XS_RANGE[0], 0.0, 0.0]
        return u

    t, v = opt(strip(th2), *B0)                   # M0 once more in the M2 basin
    if v < nll0:
        nll0, th0 = v, t

    # ---- M1 and M3: κ free, from the optima without curvature
    def with_kappa(u, k):
        u = u.copy(); u[12] = k
        return u

    k0 = (0.0, -KAPPA_START, KAPPA_START)
    nll1, th1 = min((opt(with_kappa(u, k), *B1)[::-1] for u in (th0, strip(th2)) for k in k0), key=lambda x: x[0])
    nll3, th3 = min((opt(with_kappa(u, k), *B3)[::-1] for u in (th2,) for k in k0), key=lambda x: x[0])
    # the glitch seeds once more on top of the curved ridge (a long-period glitch may have been
    # standing in for the curvature in M2)
    starts = []
    for c in seeds_gl[:N_OPT]:
        u = th1.copy(); u[9:12] = [c["xs"], c["delta"], c["R"]]
        starts.append(u)
    v, t = best_of(starts, B3, 2)
    if v < nll3:
        nll3, th3 = v, t
    if nll3 > nll1:                               # M3 contains M1
        nll3, th3 = nll1, th1.copy()
    if nll1 > nll0:
        nll1, th1 = nll0, th0.copy()

    # ---- errors of M3 (Hessian over the free parameters, not on a bound)
    err = np.full(len(PARAMS), np.nan)
    try:
        H = np.asarray(_HESS[coupled](jnp.asarray(th3), *data, 0.0, res, pm))
        tol = 1e-6 * np.maximum(1.0, np.abs(th3))
        lo3, hi3 = B3
        free = [i for i in range(len(th3)) if not np.isfinite(lo3[i]) or lo3[i] + tol[i] < th3[i] < hi3[i] - tol[i]]
        if th3[11] <= 0:
            free = [i for i in free if i not in (9, 10, 11)]
        cov = np.linalg.inv(H[np.ix_(free, free)])
        d = np.full(len(th3), np.nan)
        d[free] = np.diag(cov)
        err = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        pass

    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit, xs, delta, R, kappa = th3
    A = 2 * R / (1 - R)
    e_A = 2 * err[11] / (1 - R) ** 2
    n_cycles = span_pk * xs / dpi
    flags = []
    if R > 0 and (xs < XS_RANGE[0] + 1e-4 or xs > XS_RANGE[1] - 1e-4):
        flags.append("xs_edge")
    if R > R_MAX - 1e-3:
        flags.append("r_bound")
    if rot > ROT_MAX - 1e-4:
        flags.append("rot_bound")
    if abs(kappa) > KAPPA_MAX - 1e-3:
        flags.append("kappa_bound")
    if R > 0 and n_cycles < 1:
        flags.append("lt1cycle")
    if abs(dpi / g["dpi"] - 1) > 0.01:
        flags.append("dpi_shift")
    if abs(dpi / th1[0] - 1) > 0.01:
        flags.append("dpi_jump")
    if min(dpi - lo[0], hi[0] - dpi) < 1e-3 * dpi:
        flags.append("dpi_edge")
    dlnL_osc = nll1 - nll3
    modes = gm.predict_modes(th3[:9], sp["rad"], nu[keep][0] - 0.5 * dnu, nu[keep][-1] + 0.5 * dnu,
                             shift=shift_uhz(th3, sp["rad"], numax, coupled))
    if verbose:
        print(f"{star}: scan {len(dpi_grid)} ΔΠ1 x {len(tab)} glitch [{t_scan:.1f} s] | M0 ΔΠ1={th0[0]:.2f} | "
              f"M1 ΔΠ1={th1[0]:.2f} κ={th1[12]:+.3f} | M2 ΔΠ1={th2[0]:.2f} x*={th2[9]:.4f} A={2 * th2[11] / (1 - th2[11]):.2f} | "
              f"M3 ΔΠ1={dpi:.2f} κ={kappa:+.3f} x*={xs:.4f} A={A:.2f} ({n_cycles:.1f} cycles) | "
              f"curv {nll0 - nll1:.1f} nc {nll0 - nll2:.1f} osc {dlnL_osc:.1f}  [{time.time() - t0:.1f} s]")
    return dict(
        star=star, numax=numax, dnu=sp["rad"]["dnu"], phase="vrard" if coupled else "cunha",
        incl=float(np.degrees(np.arccos(np.sqrt(np.clip(ci, 0, 1))))),
        dpi=dpi, e_dpi=err[0], eps_g=eps_g % 1.0, e_eps_g=err[1], q=q, e_q=err[2], d01=d01,
        rot=rot, e_rot=err[4], kappa=kappa, e_kappa=err[12], xs=xs, e_xs=err[9], A=A, e_A=e_A, R=R, e_R=err[11],
        delta=delta % np.pi, e_delta=err[10], tau_sig=dpi / xs, amp_sig=np.arcsin(min(R, 1.0)) / np.pi,
        n_cycles=n_cycles, dlnL_curv=nll0 - nll1, dlnL_osc=dlnL_osc, dlnL_nc=nll0 - nll2, dlnL_gm=nll_gm - nll3,
        detect=bool(dlnL_osc >= DLNL_OSC),
        dpi_nc=th2[0], xs_nc=th2[9], A_nc=2 * th2[11] / (1 - th2[11]), delta_nc=th2[10] % np.pi,
        dpi_0=th0[0], eps_g_0=th0[1] % 1.0, q_0=th0[2], d01_0=th0[3], rot_0=th0[4], dpi_1=th1[0], kappa_1=th1[12],
        dpi_gm=float(g["dpi"]), rot_gm=float(g["rot"]), n_peaks=len(pk),
        flag=";".join(flags), seconds=time.time() - t0,
        # for plotting and tests
        theta=th3, theta1=th1, theta2=th2, theta0=th0, sp=sp, snr=np.asarray(snr, float), modes=modes,
        coupled=coupled, pk=pk, h_pk=h_pk, nll=(nll0, nll1, nll2, nll3))


# ------------------------------------------------------------------------------- plot

def plot_glitch(r):
    import matplotlib.pyplot as plt
    sp, numax, dnu, coupled = r["sp"], r["numax"], r["dnu"], r["coupled"]
    nu, keep, ns = sp["nu"], sp["keep"], sp["ns"]
    pk, h = r["pk"], r["h_pk"]
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.2], hspace=0.25, wspace=0.18)
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axs = fig.add_subplot(gs[1, :])
    cols = {-1: "tab:blue", 0: "tab:red", 1: "tab:green"}
    for ax, th, title in ((ax0, r["theta1"], "M1: curved ridge, no glitch"), (ax1, r["theta"], "M3: glitch + curvature")):
        dpi, rot = th[0], th[4]
        ph = gm.tau_phase(nu[pk], ns[pk], th[:4]) % 1.0
        for k in (0, 1):
            ax.scatter(ph + k, nu[pk], s=np.clip(h, 0, 80) * 0.6, c="k", lw=0, alpha=0.55)
        f = np.linspace(nu[keep][0], nu[keep][-1], 1500)
        nsf, _ = gm.radial_order(f, sp["rad"])
        gsh = ridge_shift(th, f, nsf, 1e6 / numax, coupled, np)
        for m in (-1, 0, 1):
            x = -m * rot * 1e6 / f ** 2 / dpi - gsh
            for k in (-1, 0, 1, 2):
                xx = x % 1.0 + k
                brk = np.r_[False, np.abs(np.diff(xx)) > 0.5]
                ax.plot(np.where(brk, np.nan, xx), f, color=cols[m], lw=1.0, alpha=0.7,
                        label=f"m={m:+d}" if k == 0 else None)
        ax.set_xlim(0, 2); ax.set_ylim(nu[keep][0], nu[keep][-1])
        ax.set_xlabel(r"$\tau$ mod $\Delta\Pi_1$  [$\Delta\Pi_1$]")
        ax.set_ylabel(r"$\nu$ [$\mu$Hz]")
        txt = (f"{title}\nΔΠ1={dpi:.2f} s  ε_g={th[1] % 1:.3f}  q={th[2]:.3f}  δν_rot={rot:.4f} μHz  "
               f"κ={th[12]:+.3f}")
        if th[11] > 0:
            A = 2 * th[11] / (1 - th[11])
            txt += f"\nx*={th[9]:.4f}  A={A:.2f}  δ={th[10] % np.pi:.2f}  τ_sig={dpi / th[9]:.0f} s"
        ax.set_title(txt, fontsize=9, loc="left")
    ax0.legend(loc="upper right", fontsize=8)
    c = np.clip(numax, nu[keep][0] + 1.5 * dnu, nu[keep][-1] - 1.5 * dnu)
    w = (nu > c - 1.5 * dnu) & (nu < c + 1.5 * dnu)
    axs.plot(nu[w], r["snr"][w], color="0.6", lw=0.5)
    axs.plot(nu[w], model_spectrum(r["theta1"], sp, coupled)[w], color="k", lw=0.9, label="M1")
    axs.plot(nu[w], model_spectrum(r["theta"], sp, coupled)[w], color="tab:orange", lw=0.9, label="M3")
    md = r["modes"]
    md = md[(md["nu"] > nu[w][0]) & (md["nu"] < nu[w][-1]) & (md["zeta"] > 0.3)]
    ymax = np.percentile(r["snr"][w], 99.8)
    for m in (-1, 0, 1):
        axs.plot(md.loc[md["m"] == m, "nu"], np.full((md["m"] == m).sum(), 0.95 * ymax), "v", ms=4, color=cols[m])
    axs.set_ylim(0, ymax); axs.set_xlim(nu[w][0], nu[w][-1])
    axs.set_xlabel(r"$\nu$ [$\mu$Hz]"); axs.set_ylabel("S/B"); axs.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{r['star']}  νmax={numax:.1f} μHz  Δν={dnu:.3f} μHz   x* = {r['xs']:.4f} ± {r['e_xs']:.4f}, "
                 f"A = {r['A']:.2f} ± {r['e_A']:.2f} ({r['n_cycles']:.1f} cycles)   ΔlnL: curvature {r['dlnL_curv']:.1f}, "
                 f"glitch beyond it {r['dlnL_osc']:.1f}, glitch alone {r['dlnL_nc']:.1f}  "
                 f"{'DETECTED' if r['detect'] else ''} {r['flag']}", fontsize=10)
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
            r = fit_glitch(nu, snr, job["numax"], job["dnu"], job["eps"], job["d02"], job["g"], star=star,
                           coupled=job["coupled"])
        out = Path(job["out"])
        (out / "modes").mkdir(parents=True, exist_ok=True)
        r["modes"].assign(star=star).to_csv(out / "modes" / f"{star}_modes.csv", index=False, float_format="%.5f")
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig = plot_glitch(r)
                fig.savefig(job["plot_path"], dpi=100, bbox_inches="tight")
            plt.close(fig)
        row = {k: r[k] for k in RESULT_COLS}
        return row, (f"{star}  ΔΠ1={r['dpi']:.2f} (gmodes {r['dpi_gm']:.2f})  κ={r['kappa']:+.3f}  x*={r['xs']:.4f}  "
                     f"A={r['A']:.2f}  ΔlnL curv/osc/nc={r['dlnL_curv']:.1f}/{r['dlnL_osc']:.1f}/{r['dlnL_nc']:.1f}"
                     f"{'  DETECT' if r['detect'] else ''}  {r['flag']}  [{r['seconds']:.1f} s]")
    except Exception as e:
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"


def select_stars(g):
    """Clump stars (gmodes ΔΠ1 rule) whose fit has none of BAD_FLAGS."""
    flag = g["flag"].fillna("").astype(str).map(lambda f: set(f.split(";")) & BAD_FLAGS)
    rc = (g["dpi"] > DPI_RC_CUT) & (g["numax"] < NUMAX_RC_MAX)
    return g[rc & (flag.map(len) == 0)]


def main():
    from . import batch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true", help="every selected clump star (see select_stars)")
    p.add_argument("--stars-file", default=None, help="file with one star per line (KIC numbers or names)")
    p.add_argument("--bg-dir", required=True)
    p.add_argument("--bg-fits", default=None)
    p.add_argument("--pmodes-csv", required=True)
    p.add_argument("--gmodes-csv", required=True)
    p.add_argument("--phase", choices=("cunha", "vrard"), default="cunha",
                   help="cunha: no coupling phase in β (inner-half glitch, Cunha et al. 2024); vrard: with it")
    p.add_argument("--out", default="gmodes_glitch")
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
    names = [batch.star_name(s) for s in args.stars]
    if args.stars_file:
        names += [batch.star_name(s) for s in Path(args.stars_file).read_text().split() if s.strip()]
    sel = select_stars(g) if args.all else g[g["star"].isin(names)]
    if args.limit:
        sel = sel.iloc[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    csv_path = out / "gmodes_glitch_fits.csv"
    done = set(pd.read_csv(csv_path)["star"]) if args.skip_done and csv_path.exists() else set()
    jobs = []
    for _, row in sel.iterrows():
        star = row["star"]
        if star in done or star not in pm.index or star not in bg.index:
            continue
        pr = pm.loc[star]
        jobs.append(dict(star=star, path=str(bg_dir / f"{star}.bg.parquet"), numax=float(bg.loc[star, "numax"]),
                         dnu=float(pr["dnu"]), eps=float(pr["eps"]), d02=float(pr["d02"]), g=row.to_dict(),
                         coupled=args.phase == "vrard", out=str(out),
                         plot_path=(str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir
                                    else (args.output if len(sel) == 1 else None))))
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, RESULT_COLS, sort="numax"),
                                 every=20)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)


if __name__ == "__main__":
    main()
