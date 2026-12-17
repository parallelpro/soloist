"""Core and envelope rotation, aligned or misaligned, from the rotational splittings of the dipole mixed modes:
δν_env, i_env and the obliquity, fitted on top of a soloist.gmodes solution (Ong 2025, "Signatures of
core-envelope rotational misalignment in the mixed-mode asteroseismology of Kepler-56", arXiv:2412.19451;
Goupil et al. 2013 for the aligned two-zone splitting).

Folder mode (the same inputs as soloist.gmodes plus its fits):

    python -m soloist.gmodes_rot --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv \\
        --gmodes-csv gmodes/gmodes_fits.csv --out gmodes_rot --plot-dir gmodes_rot_plot --all -j 8
    python -m soloist.gmodes_rot --bg-dir bg ... KIC8142438 -o fig.png       # one star, save figure
    python -m soloist.gmodes_rot --bg-dir bg ... KIC6448890 --prot 74 --e-prot 3     # surface period known
    python -m soloist.gmodes_rot --bg-dir bg ... --all --env-csv prot.csv    # star (or KIC), prot [d] or env [μHz],
                                                                             # optionally e_prot / e_env

--all takes the stars of the gmodes table whose fit has no flag except eps_g_odd (so ΔΠ1 and a rotational
splitting were measured: δν_rot > 0); named stars are fitted whatever their flags.

Models (nested; each is the soloist.gmodes spectrum model with another splitting law)
-----------------------------------------------------------------------------------
soloist.gmodes splits every dipole mixed mode by m ζ δν_core: only the core rotates (δν_core = Ω_core / 4π,
the splitting of pure g modes; its column `rot`), seen at one inclination. Here the star has two zones, a core
rotating at Ω_core about n_core and an envelope rotating at Ω_env about n_env. For a mode of mixing fraction ζ
(ζ = 1: pure g mode) the rotation it feels is the vector (Ong 2025, eq. 34; dipole modes, Ledoux factors 1/2
for the g part and 1 for the p part)

    δν_eff n_eff = ζ δν_core n_core + (1 - ζ) δν_env n_env,          δν_env = Ω_env / 2π

so each multiplet is still a symmetric triplet, split by m δν_eff and seen at the apparent inclination i_eff
(eq. 36):

    δν_eff²   = (ζ δν_core)² + ((1 - ζ) δν_env)² + 2 ζ (1 - ζ) δν_core δν_env cos β
    cos i_eff = (ζ δν_core cos i_core + (1 - ζ) δν_env cos i_env) / δν_eff
    cos β     = cos i_core cos i_env + sin i_core sin i_env cos λ    (eq. 28)

β is the angle between the two axes (the obliquity), i_core and i_env their inclinations to the line of sight,
λ the angle between their projections on the sky. Heights: cos² i_eff for m = 0, sin² i_eff / 2 for m = ±1.
The frequencies depend on the angles through β only; i_env and λ separately enter through the heights of the
p-dominated modes. The g-dominated modes (ζ -> 1) show δν_core and i_core, the p-dominated ones are pulled
towards δν_env and i_env: the splitting and the height ratio change along each radial order.

    core        δν_env = 0                                (the gmodes model, re-optimised: 9 parameters)
    aligned     δν_env free, same axis (β = 0)            (+1): δν_eff = ζ δν_core + (1 - ζ) δν_env
    misaligned  δν_env, cos i_env, cos λ free             (+3)

In the stretched period of soloist.gmodes the ridge of component m moves by m (δν_eff / ζ) / ν²; for
δν_env = 0 this is the gmodes shift m δν_core / ν². This is the paper's first-order, per-multiplet form: it is
what its eq. 38 (the matrix problem that couples all p and g modes) reduces to when the splitting is small
against the spacing of the mixed modes, so it is not valid for near-degenerate multiplets, where the paper
finds avoided crossings between components of different m. δν_env >= 0: counter-rotation is β > 90°.

Parameters: the 9 of soloist.gmodes (ΔΠ1, ε_g, q, d01, δν_core, height, Γ0, cos² i_core, jitter; i_core in
0-90°) + δν_env (0 to ENV_MAX), cos i_env (-1 to 1: i_env in 0-180°), cos λ (-1 to 1: λ in 0-180°; the sign
of λ is not observable).

Fit
---
The S/B spectrum, window, masks and l=0,2 profiles are rebuilt as in soloist.gmodes (gmodes.prepare_spectrum;
dlnL_check is the difference from the stored dlnL, ~0 when the inputs are the same), and the likelihood is the
gmodes one (χ², 2 dof). ΔΠ1 is kept within DPI_REL of the gmodes value (no aliases).

  core        from the gmodes solution
  aligned     starts: δν_env on ENV_GRID from the core optimum
  misaligned  starts: δν_env on ENV_GRID x cos i_env on CE_GRID x cos λ on CL_GRID, from the core and the
              aligned optimum; each optimised briefly on a slightly broadened likelihood, the N_OPT best
              distinct ones fully (L-BFGS-B, jax gradients)

Errors from the Hessian at the optimum (nan for a parameter on a bound); those of the angles by linear
propagation. Columns besides the parameters (the adopted values are those of the misaligned fit; rot_al,
env_al, incl_al the aligned one; rot_0, incl_0 the core-only one):
    dlnL_al_core   aligned minus core-only log-likelihood (1 extra parameter)
    dlnL_mis_al    misaligned minus aligned (2 extra parameters)
    dlnL_mis_core  misaligned minus core-only (their sum; 3 extra parameters)
    beta        the obliquity (degrees), incl_env, lam
    ratio       Ω_core / Ω_env = 2 δν_core / δν_env
    detect_env  dlnL_al_core >= DLNL_ENV;  detect_mis  dlnL_mis_al >= DLNL_MIS  (thresholds: see Validation)

Envelope rate known from outside (--env-csv, or --prot / --env for one star)
    The modes feel, to first order, only the part of the envelope's rotation along the core's axis: a slow aligned
    envelope and a fast tilted one (δν_env,aligned ~ δν_env cos β) fit the frequencies equally well, and the
    likelihood of the misaligned model is flat in δν_env (Validation, Kepler-56). A surface rotation period P
    from spot modulation gives δν_env = 1 / P (0.1564 μHz for 74 d) independently of the oscillations. With it,
    the aligned and the misaligned model are fitted again with δν_env fixed at that rate, or -- when its error is
    given -- with a Gaussian penalty (δν_env - rate)² / 2σ² added to both:
        env_in, e_env_in   the rate given (μHz)
        dlnL_al_c          aligned at the given rate minus core only (negative: the aligned model cannot have
                           that rate)
        dlnL_mis_c         misaligned minus aligned, both at the given rate: the test of the misalignment
        dlnL_c             misaligned at the given rate minus core only (= dlnL_al_c + dlnL_mis_c). Negative: the
                           oscillations do not show an envelope rotating at that rate in any orientation (flag
                           rate_rejected below -DLNL_MIS) -- the period is then probably not the rotation of the
                           oscillating star's envelope (a companion, a contaminant, a harmonic), since β ~ 100°
                           hides most of an envelope's rotation and still does not rescue the fit
        rot_c, env_c, incl_c, incl_env_c, lam_c, beta_c (+ errors)   the misaligned fit at the given rate
        detect_mis_c       dlnL_mis_c >= DLNL_MIS and dlnL_c >= 0; `model` is then "misaligned"
    The figure and the predicted mode list then show the constrained fits. Without a rate these columns are empty.

Flags
    env_bound   δν_env at ENV_MAX
    env_fast    δν_env > 2 δν_core: the envelope rotating faster than the core
    pole_on     cos² i_core > CI_HIGH: m = ±1 hardly visible in the g-dominated modes
    dpi_edge    ΔΠ1 at the DPI_REL limit around the gmodes value
    rate_rejected  the envelope rate given from outside fits worse than no envelope rotation by more than DLNL_MIS
                   whatever the orientation (dlnL_c < -DLNL_MIS)

    model       "core", "aligned" or "misaligned": the simplest model the two thresholds allow. The columns
                rot, env, incl, incl_env, lam, beta are always those of the misaligned fit: without detect_mis
                the angles of the envelope are not constrained (see Validation) -- use rot_al, env_al then.

Validation (simulations with null_test(), spectra drawn from the model on the window of KIC8142438,
νmax 98 μHz, δν_core 0.379 μHz, i_core 75°; 16-24 spectra per case)
    No envelope rotation: dlnL_al_core <= 1.2 (95%: 0.5), dlnL_mis_al <= 4.2 (95%: 2.7); the misaligned fit then
        returns any δν_env (median 0.07 μHz) with β ~ 95 ± 10°, where an envelope hardly changes the spectrum.
    Aligned, δν_env = 0.08 μHz: dlnL_al_core 51 ± 10, δν_env (aligned fit) 0.081 ± 0.008; dlnL_mis_al <= 3.2.
    Misaligned, δν_env = 0.16, i_env = 104°, λ = 60° (β = 66°): dlnL_al_core 50 ± 10 but dlnL_mis_al only 1.6
        (max 4.3): with both axes near the plane of the sky the aligned model with δν_env ~ δν_env cos β
        (0.079 ± 0.007 fitted) describes the spectrum as well. The frequencies differ from the aligned ones
        only at second order in (1 - ζ) δν_env sin β / (ζ δν_core).
    The same with i_core = 43° (the Kepler-56 geometry of Ong 2025; β = 81°): the heights now change along
        each order; i_env = 103 ± 12°, β = 80 ± 15° recovered, dlnL_mis_al 3.9 (max 7.9), dlnL_al_core 9.5.
    So δν_env of an aligned envelope is measured well; a misalignment is only weakly preferred even when
    its angles are recovered (Ong 2025 finds the same for Kepler-56: > 3σ only with a prior on δν_env).
    600 Kepler red giants (νmax 25-98 μHz, mostly clump; -j 7): 2.8 s per star per worker;
    dlnL_check within 0.014. dlnL_al_core > 10 for 30, dlnL_mis_al > 8 for 25: nearly all of the latter are clump
    stars with δν_core < 0.1 μHz, a much faster envelope (env_fast) and β > 130°, which is more likely the
    extra freedom absorbing what the asymptotic pattern misses (glitches) than counter-rotating envelopes.
    The thresholds DLNL_ENV, DLNL_MIS are therefore provisional and not calibrated on real spectra.
    Kepler-56 (KIC 6448890; Ong 2025, table 2, in brackets):
        aligned     δν_core 0.535 ± 0.002 (0.541 ± 0.004), δν_env 0.030 ± 0.007 (0.021 +0.008 -0.010), i 48° (44.8 ± 1.5)
        misaligned  δν_core 0.539 ± 0.004 (0.544 ± 0.005), δν_env 0.13 ± 0.06 (0.057 +0.107 -0.035; 0.16 in the
                    paper's fast-envelope mode), i_core 45 ± 2° (43 ± 2), i_env 95 ± 9° (101 +8 -36; 104 ± 4),
                    λ 85 ± 22° (60 +30 -46), β 90 ± 12°
        dlnL_al_core 7.5, dlnL_mis_al 3.2 (the paper: likelihood ratio 14.1, i.e. ΔlnL 7.0, with δν_env > 0.1 μHz imposed).
        ΔΠ1 87.13 s against 86.78 (the paper fits a curvature term of the g-mode pattern), q 0.145 (0.139).
        The same solution within the errors, with the same weak preference: below both provisional thresholds.
        Profile in δν_env (fixed; ΔlnL over core-only, aligned / misaligned): 0.03: +7.5 / +8.8; 0.05: +3.9 / +9.8;
        0.10: -29.7 / +10.4; 0.156 (the 74 d surface period of the paper): -74.9 / +10.8 (i_env 93°, β 94°); 0.25:
        -129 / +6.9. The misaligned likelihood is flat over 0.05-0.2 μHz: seismology alone cannot tell a slow aligned
        envelope from a fast tilted one (δν_env,aligned ~ δν_env cos β). With the envelope rate known from the
        surface, the aligned model is rejected by ΔlnL ~ 86.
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

ENV_GRID = (0.01, 0.03, 0.06, 0.12, 0.2)           # μHz, δν_env starts
CE_GRID = (-0.7, 0.0, 0.7)                         # cos i_env starts
CL_GRID = (-0.7, 0.0, 0.7)                         # cos λ starts
START_BROAD, ITER_START = 0.02, 40                 # extra ridge width (cycles), iterations of the starts
N_OPT = 3                                          # starts given the full optimisation
ENV_MAX = 0.5                                      # μHz, upper bound of δν_env
DPI_REL = 0.03                                     # ΔΠ1 kept within this fraction of the gmodes value
ALLOWED_FLAGS = {"eps_g_odd"}
DLNL_ENV = 10.0                                    # provisional: likelihood margin for envelope rotation
DLNL_MIS = 10.0                                    # provisional: ... for a misalignment
CI_HIGH = 0.90
DAY_UHZ = 1e6 / 86400.0                            # δν_env [μHz] = DAY_UHZ / P_rot [d]
CE_GRID_C = (-0.8, -0.4, 0.0, 0.4, 0.8)            # cos i_env, cos λ starts of the fit at a given envelope rate
CL_GRID_C = (-0.8, -0.3, 0.3, 0.8)
ITER = 150                                         # L-BFGS-B iterations per pass

PARAMS = gm.PARAMS + ["env", "ce", "cl"]
RESULT_COLS = ["star", "numax", "dnu", "dpi", "e_dpi", "eps_g", "q", "d01",
               "rot", "e_rot", "env", "e_env", "incl", "e_incl", "incl_env", "e_incl_env", "lam", "e_lam",
               "beta", "e_beta", "ratio", "dlnL_al_core", "dlnL_mis_al", "dlnL_mis_core", "detect_env", "detect_mis", "model",
               "rot_al", "e_rot_al", "env_al", "e_env_al", "incl_al", "rot_0", "incl_0", "dpi_0",
               "env_in", "e_env_in", "dlnL_al_c", "dlnL_mis_c", "dlnL_c", "detect_mis_c", "rot_c", "e_rot_c", "env_c",
               "incl_c", "e_incl_c", "incl_env_c", "e_incl_env_c", "lam_c", "e_lam_c", "beta_c", "e_beta_c",
               "dlnL_check", "n_start", "flag", "seconds"]


# ------------------------------------------------------------------------------ model

def effective(zeta, rot, env, ci, ce, cl, al=0.0):
    """δν_eff (μHz), cos² i_eff and cos β of a mode of mixing fraction ζ (jax; eq. 28 and 36 of Ong 2025).
    ci = cos² i_core, ce = cos i_env, cl = cos λ; al = 1 puts the envelope on the core's axis."""
    cic = jnp.sqrt(jnp.clip(ci, 1e-9, 1.0))
    sic = jnp.sqrt(jnp.clip(1.0 - ci, 1e-9, 1.0))
    ce = al * cic + (1.0 - al) * ce
    cl = al + (1.0 - al) * cl
    cosb = jnp.clip(cic * ce + sic * jnp.sqrt(jnp.clip(1.0 - ce * ce, 1e-9, 1.0)) * cl, -1.0, 1.0)
    a, b = zeta * rot, (1.0 - zeta) * env
    d2 = a * a + b * b + 2.0 * a * b * cosb
    deff = jnp.sqrt(d2 + 1e-14)
    ci_eff = jnp.clip((a * cic + b * ce) ** 2 / (d2 + 1e-14), 0.0, 1.0)
    return deff, ci_eff, cosb


def _model(theta, nu, ns, dns, env, broad, res, al, trig=None):
    """gmodes._model with the splitting δν_eff(ζ) and the height ratio of i_eff(ζ) at every bin."""
    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit, renv, ce, cl = theta
    P = 1e6 / nu
    sA, cA = gm._trig(ns) if trig is None else trig
    sB, cB = jnp.sin(jnp.pi * d01), jnp.cos(jnp.pi * d01)
    sn, cs = sA * cB - cA * sB, cA * cB + sA * sB           # sin, cos of Θ_p = π (n* - 1/2 - d01)
    inv_zeta = 1.0 + dpi * nu * nu * 1e-6 * dns * q / (sn * sn + q * q * cs * cs)
    zeta = 1.0 / inv_zeta
    G0 = jnp.exp(lnG0)
    gam = G0 * (1.0 - zeta) + res + jit
    wphi = jnp.clip(gam * P * P * 1e-6 * inv_zeta / dpi + broad, 1e-4, 3.0)
    amp = jnp.exp(lnH) * env * G0 * (1.0 - zeta) / gam
    phi0 = P / dpi + jnp.arctan2(q * cs, sn) / jnp.pi - eps_g
    deff, ci_eff, _ = effective(zeta, rot, renv, ci, ce, cl, al)
    sh = deff * inv_zeta * P * P * 1e-6 / dpi
    a = 0.5 * jnp.pi * wphi
    e = jnp.exp(a)
    sha, cha = 0.5 * (e - 1.0 / e), 0.5 * (e + 1.0 / e)
    pref = a * sha * cha
    sa2 = sha * sha

    def L(phi):
        return pref / (sa2 + jnp.sin(jnp.pi * phi) ** 2)

    m = 1.0 + amp * (ci_eff * L(phi0) + 0.5 * (1.0 - ci_eff) * (L(phi0 + sh) + L(phi0 - sh)))
    return m, zeta, phi0, sh


def _nll(theta, nu, s, ns, dns, env, wt, sA, cA, broad, res, al):
    m = _model(theta, nu, ns, dns, env, broad, res, al, trig=(sA, cA))[0]
    return jnp.sum(wt * (jnp.log(m) + s / m))


_vg = jax.jit(jax.value_and_grad(_nll))
_hess = jax.jit(jax.hessian(_nll))


def model_spectrum(theta, sp, numax, al=0.0, masked=False):
    """Model S/B on the full frequency grid (times the l=0,2 profiles, as plotted)."""
    nu = jnp.asarray(sp["nu"])
    env = jnp.asarray(np.exp(-0.5 * ((sp["nu"] - numax) / sp["env_sig"]) ** 2) / sp["bg"])
    m = _model(jnp.asarray(theta), nu, jnp.asarray(sp["ns"]), jnp.asarray(sp["dns"]), env, 0.0, sp["res"], al)[0]
    return np.asarray(m) * (1.0 if masked else sp["bg"])


def mode_shift(theta, rad, al=0.0):
    """shift(m, nu) for gmodes.predict_modes: the extra shift of the pure g modes of component m (μHz) that
    gives the mixed modes the splitting m δν_eff instead of m ζ δν_core."""
    dpi, q, d01, rot = theta[0], theta[2], theta[3], theta[4]

    def shift(m, nu):
        ns, dns = gm.radial_order(nu, rad)
        th = np.pi * (ns - 0.5 - d01)
        zeta = 1.0 / (1.0 + dpi * nu ** 2 * 1e-6 * dns * q / (np.sin(th) ** 2 + q ** 2 * np.cos(th) ** 2))
        deff = np.asarray(effective(zeta, rot, theta[9], theta[7], theta[10], theta[11], al)[0])
        return m * (deff / zeta - rot)
    return shift


def angles(theta, al=0.0):
    """(i_core, i_env, λ, β) in degrees."""
    ci, ce, cl = theta[7], theta[10], theta[11]
    ic = np.degrees(np.arccos(np.sqrt(np.clip(ci, 0.0, 1.0))))
    if al:
        return float(ic), float(ic), 0.0, 0.0
    cosb = float(effective(1.0, 1.0, 0.0, ci, ce, cl, 0.0)[2])
    return (float(ic), float(np.degrees(np.arccos(np.clip(ce, -1, 1)))),
            float(np.degrees(np.arccos(np.clip(cl, -1, 1)))), float(np.degrees(np.arccos(cosb))))


# -------------------------------------------------------------------------------- fit

def _optimise(theta, lo, hi, scale, data, res, al, broad=0.0, maxiter=ITER, prior=None):
    """L-BFGS-B within the bounds. prior = (rate, σ): adds the penalty (δν_env - rate)² / 2σ²; the value
    returned includes it."""
    x0 = np.clip(np.asarray(theta, float), lo, hi)

    def f(u):
        x = x0 + u * scale
        v, g = _vg(jnp.asarray(x), *data, broad, res, al)
        v, g = float(v), np.asarray(g) * scale
        if prior is not None:
            z = (x[9] - prior[0]) / prior[1]
            v += 0.5 * z * z
            g = g.copy(); g[9] += z / prior[1] * scale[9]
        return v, g

    out = minimize(f, np.zeros(len(x0)), jac=True, method="L-BFGS-B",
                   bounds=list(zip((lo - x0) / scale, (hi - x0) / scale)),
                   options=dict(maxiter=maxiter, maxfun=int(1.5 * maxiter), ftol=1e-9))
    return np.clip(x0 + out.x * scale, lo, hi), float(out.fun)


def _errors(theta, lo, hi, data, res, al, fixed=(), prior=None):
    """1σ errors and covariance from the Hessian over the parameters that are free and off their bounds."""
    n = len(theta)
    err, cov = np.full(n, np.nan), np.full((n, n), np.nan)
    try:
        H = np.array(_hess(jnp.asarray(theta), *data, 0.0, res, al))
        if prior is not None:
            H[9, 9] += 1.0 / prior[1] ** 2
        tol = 1e-6 * np.maximum(1.0, np.abs(theta))
        free = [i for i in range(n) if i not in fixed
                and (not np.isfinite(lo[i]) or lo[i] + tol[i] < theta[i] < hi[i] - tol[i])]
        cov[np.ix_(free, free)] = np.linalg.inv(H[np.ix_(free, free)])
        d = np.diag(cov)
        err = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        pass
    return err, cov


def _angle_errors(theta, cov):
    """Errors (degrees) of i_core, i_env, λ, β by linear propagation (nan where a parameter is on a bound)."""
    out = []
    base = np.array(angles(theta))
    J = np.zeros((4, len(theta)))
    for k in (7, 10, 11):
        h = 1e-4 if 1e-4 < theta[k] < 1 - 1e-4 or (k != 7 and -1 + 1e-4 < theta[k]) else -1e-4
        t = np.array(theta, float); t[k] += h
        J[:, k] = (np.array(angles(t)) - base) / h
    for j in range(4):
        idx = [k for k in (7, 10, 11) if J[j, k] != 0.0]
        if not idx or not np.all(np.isfinite(cov[np.ix_(idx, idx)])):
            out.append(np.nan)
            continue
        v = J[j, idx] @ cov[np.ix_(idx, idx)] @ J[j, idx]
        out.append(float(np.sqrt(v)) if v > 0 else np.nan)
    return out


def bounds(th_g, nu_keep):
    """(lo, hi, scale) of the 12 parameters around the gmodes solution th_g."""
    span = 1e6 / nu_keep[0] - 1e6 / nu_keep[-1]
    dpi_step = gm.DPI_PHASE_STEP * th_g[0] ** 2 / span
    lo = np.array([th_g[0] * (1 - DPI_REL), -np.inf, gm.WIDE["q_bounds"][0], gm.D01_BOUNDS[0], 0.0,
                   np.log(0.05), np.log(gm.G0_BOUNDS[0]), 1e-4, gm.JIT_BOUNDS[0], 0.0, -1.0, -1.0])
    hi = np.array([th_g[0] * (1 + DPI_REL), np.inf, gm.WIDE["q_bounds"][1], gm.D01_BOUNDS[1],
                   gm.WIDE["rot_max"] * 1.2, np.log(1e4), np.log(gm.G0_BOUNDS[1]), 1.0 - 1e-4, gm.JIT_BOUNDS[1],
                   ENV_MAX, 1.0, 1.0])
    scale = np.array([dpi_step, 0.02, 0.01, 0.005, 0.01, 0.3, 0.3, 0.1, 0.01, 0.01, 0.1, 0.1])
    return lo, hi, scale


def fit_data(th_g, data, res, lo, hi, scale):
    """The three nested fits on the padded likelihood arrays `data` (gmodes.prepare_spectrum). Returns
    (th0, nll0), (th_al, nll_al), (th_mis, nll_mis), n_start."""
    fix = lambda idx, val: (np.where(np.isin(np.arange(12), idx), val, lo), np.where(np.isin(np.arange(12), idx), val, hi))
    # core only: δν_env = 0 (the angles of the envelope are then irrelevant)
    lo0, hi0 = lo.copy(), hi.copy()
    lo0[9:] = hi0[9:] = 0.0
    th0, nll0 = _optimise(np.r_[th_g[:9], 0.0, 0.0, 0.0], lo0, hi0, scale, data, res, 1.0)

    # aligned: the envelope on the core's axis (al = 1; ce, cl unused, fixed)
    loa, hia = lo.copy(), hi.copy()
    loa[10:] = hia[10:] = 0.0
    best = (nll0, th0.copy())
    n_start = 0
    for e in ENV_GRID:
        t = th0.copy(); t[9] = e
        n_start += 1
        th, val = _optimise(t, loa, hia, scale, data, res, 1.0)
        if val < best[0]:
            best = (val, th)
    nll_al, th_al = best

    # misaligned (al = 0): starts from the core and the aligned optimum
    starts = []
    cic = np.sqrt(th_al[7])
    t = th_al.copy(); t[10], t[11] = cic, 1.0                    # the aligned optimum itself
    starts.append(t)
    for base in (th0, th_al):
        for e in ENV_GRID:
            for ce in CE_GRID:
                for cl in CL_GRID:
                    t = base.copy(); t[9], t[10], t[11] = e, ce, cl
                    starts.append(t)
    n_start += len(starts)
    short = sorted((_optimise(t, lo, hi, scale, data, res, 0.0, broad=START_BROAD, maxiter=ITER_START)[::-1]
                    for t in starts), key=lambda x: x[0])
    picked = [starts[0]]
    for v, t in short:
        if any(abs(t[9] - u[9]) < 0.01 and abs(t[10] - u[10]) < 0.15 and abs(t[11] - u[11]) < 0.15 for u in picked):
            continue
        picked.append(t)
        if len(picked) >= N_OPT + 1:
            break
    best = (np.inf, None)
    for t in picked:
        th, val = _optimise(t, lo, hi, scale, data, res, 0.0)
        if val < best[0]:
            best = (val, th)
    th_mis, nll_mis = _optimise(best[1], lo, hi, scale, data, res, 0.0)       # polish the winner
    return (th0, nll0), (th_al, nll_al), (th_mis, nll_mis), n_start


def fit_given_env(th0, data, res, lo, hi, scale, env_in, e_env_in=None):
    """The aligned and the misaligned model with the envelope rate given: fixed at env_in, or with the penalty
    (δν_env - env_in)² / 2 e_env_in². th0: the core-only optimum. Returns (th_al, nll_al), (th_mis, nll_mis),
    prior (None when fixed), (lo, hi) used for the misaligned fit; the nll include the penalty."""
    lo, hi = lo.copy(), hi.copy()
    prior = None
    if e_env_in is not None and np.isfinite(e_env_in) and e_env_in > 0:
        prior = (float(env_in), float(e_env_in))
        hi[9] = max(hi[9], env_in + 5.0 * e_env_in)
    else:
        lo[9] = hi[9] = env_in
    loa, hia = lo.copy(), hi.copy()
    loa[10:] = hia[10:] = 0.0
    t = th0.copy(); t[9] = env_in
    best = (np.inf, None)
    for f in (1.0, 0.9, 1.1):                                    # δν_core has to move with a fast aligned envelope
        s = t.copy(); s[4] = np.clip(th0[4] * f, lo[4], hi[4])
        th, val = _optimise(s, loa, hia, scale, data, res, 1.0, prior=prior)
        if val < best[0]:
            best = (val, th)
    nll_al, th_al = best
    starts = [np.r_[th_al[:10], np.sqrt(th_al[7]), 1.0]]
    for base in (th0, th_al):
        for ce in CE_GRID_C:
            for cl in CL_GRID_C:
                s = base.copy(); s[9], s[10], s[11] = env_in, ce, cl
                starts.append(s)
    short = sorted((_optimise(s, lo, hi, scale, data, res, 0.0, broad=START_BROAD, maxiter=ITER_START,
                              prior=prior)[::-1] for s in starts), key=lambda x: x[0])
    picked = [starts[0]]
    for v, s in short:
        if any(abs(s[10] - u[10]) < 0.15 and abs(s[11] - u[11]) < 0.15 for u in picked):
            continue
        picked.append(s)
        if len(picked) >= N_OPT + 2:
            break
    best = (np.inf, None)
    for s in picked:
        th, val = _optimise(s, lo, hi, scale, data, res, 0.0, prior=prior)
        if val < best[0]:
            best = (val, th)
    th_mis, nll_mis = _optimise(best[1], lo, hi, scale, data, res, 0.0, prior=prior)
    return (th_al, nll_al), (th_mis, nll_mis), prior, (lo, hi)


def theta_gmodes(g):
    """The 9 gmodes parameters from a row of gmodes_fits.csv."""
    incl0 = float(g["incl"]) if np.isfinite(g["incl"]) else 90.0
    return np.array([g["dpi"], g["eps_g"], g["q"], g["d01"], g["rot"], np.log(g["H0"]), np.log(g["gamma0"]),
                     np.cos(np.radians(incl0)) ** 2, g["jit"]])


def fit_rot(nu, snr, numax, dnu, eps, d02, g, star="star", verbose=False, env_in=None, e_env_in=None):
    """Fit the core-only, aligned and misaligned two-zone models from the gmodes solution g (a row of
    gmodes_fits.csv: dpi, eps_g, q, d01, rot, H0, gamma0, incl, jit, dlnL). Returns a dict.
    env_in, e_env_in: the envelope rate δν_env = Ω_env / 2π = 1 / P_rot known from outside and its error (μHz;
    no error: fixed) -- the aligned and misaligned models are then fitted at that rate too (columns *_c)."""
    t0 = time.time()
    sp = gm.prepare_spectrum(nu, snr, numax, dnu, eps, d02, star=star)
    data, res, keep = sp["data"], sp["res"], sp["keep"]
    sp["nu"] = np.asarray(nu, float)
    th_g = theta_gmodes(g)
    lo, hi, scale = bounds(th_g, nu[keep])
    sum_s = float(np.sum(sp["snr"][keep]))
    nll_g = float(_nll(jnp.asarray(np.r_[np.clip(th_g, lo[:9], hi[:9]), 0.0, 0.0, 0.0]), *data, 0.0, res, 1.0))
    dlnL_check = (sum_s - nll_g) - float(g["dlnL"])

    (th0, nll0), (th_al, nll_al), (th1, nll1), n_start = fit_data(th_g, data, res, lo, hi, scale)
    if nll1 > nll_al:                                            # nested: never worse than the aligned fit
        th1, nll1 = th_al.copy(), nll_al
        th1[10], th1[11] = np.sqrt(th_al[7]), 1.0
    err_al, _ = _errors(th_al, lo, hi, data, res, 1.0, fixed=(10, 11))
    err, cov = _errors(th1, lo, hi, data, res, 0.0)
    ic, ie, lam, beta = angles(th1)
    e_ic, e_ie, e_lam, e_beta = _angle_errors(th1, cov)
    dlnL_al_core, dlnL_mis_al = nll0 - nll_al, nll_al - nll1
    dpi, eps_g, q, d01, rot, lnH, lnG0, ci, jit, env, ce, cl = th1
    flags = []
    if env > ENV_MAX - 1e-3:
        flags.append("env_bound")
    if env > 2.0 * rot:
        flags.append("env_fast")
    if ci > CI_HIGH:
        flags.append("pole_on")
    if min(dpi - lo[0], hi[0] - dpi) < 1e-3 * dpi:
        flags.append("dpi_edge")
    # the envelope rate given from outside
    c = dict(env_in=np.nan, e_env_in=np.nan, dlnL_al_c=np.nan, dlnL_mis_c=np.nan, dlnL_c=np.nan, detect_mis_c=False,
             rot_c=np.nan, e_rot_c=np.nan, env_c=np.nan, incl_c=np.nan, e_incl_c=np.nan, incl_env_c=np.nan,
             e_incl_env_c=np.nan, lam_c=np.nan, e_lam_c=np.nan, beta_c=np.nan, e_beta_c=np.nan)
    th_alc = th_c = None
    if env_in is not None and np.isfinite(env_in):
        (th_alc, nll_alc), (th_c, nll_c), prior, (loc, hic) = fit_given_env(th0, data, res, lo, hi, scale,
                                                                            float(env_in), e_env_in)
        if nll_c > nll_alc:
            th_c, nll_c = np.r_[th_alc[:10], np.sqrt(th_alc[7]), 1.0], nll_alc
        err_c, cov_c = _errors(th_c, loc, hic, data, res, 0.0, prior=prior)
        a, ea = angles(th_c), _angle_errors(th_c, cov_c)
        pen0 = 0.0 if prior is None else 0.5 * (env_in / prior[1]) ** 2      # the core-only model has δν_env = 0
        c = dict(env_in=float(env_in), e_env_in=np.nan if prior is None else prior[1],
                 dlnL_al_c=nll0 - nll_alc, dlnL_mis_c=nll_alc - nll_c, dlnL_c=nll0 - nll_c,
                 detect_mis_c=bool(nll_alc - nll_c >= DLNL_MIS and nll0 - nll_c >= 0.0),
                 rot_c=th_c[4], e_rot_c=err_c[4], env_c=th_c[9], incl_c=a[0], e_incl_c=ea[0], incl_env_c=a[1],
                 e_incl_env_c=ea[1], lam_c=a[2], e_lam_c=ea[2], beta_c=a[3], e_beta_c=ea[3])
        if th_c[9] > 2.0 * th_c[4] and "env_fast" not in flags:
            flags.append("env_fast")
        if nll0 - nll_c < -DLNL_MIS:
            flags.append("rate_rejected")
    th_modes = th1 if th_c is None else th_c
    modes = gm.predict_modes(th_modes[:9], sp["rad"], nu[keep][0] - 0.5 * dnu, nu[keep][-1] + 0.5 * dnu,
                             shift=mode_shift(th_modes, sp["rad"]))
    if verbose:
        print(f"{star}: core rot={th0[4]:.4f} | aligned rot={th_al[4]:.4f} env={th_al[9]:.4f} dlnL={dlnL_al_core:.1f} | "
              f"misaligned rot={rot:.4f} env={env:.4f} i_core={ic:.0f} i_env={ie:.0f} λ={lam:.0f} β={beta:.0f} "
              f"dlnL={dlnL_mis_al:.1f}  [{time.time() - t0:.1f} s]")
    return dict(
        star=star, numax=numax, dnu=sp["rad"]["dnu"], dpi=dpi, e_dpi=err[0], eps_g=eps_g % 1.0, q=q, d01=d01,
        rot=rot, e_rot=err[4], env=env, e_env=err[9], incl=ic, e_incl=e_ic, incl_env=ie, e_incl_env=e_ie,
        lam=lam, e_lam=e_lam, beta=beta, e_beta=e_beta, ratio=2.0 * rot / env if env > 1e-6 else np.nan,
        dlnL_al_core=dlnL_al_core, dlnL_mis_al=dlnL_mis_al, dlnL_mis_core=dlnL_al_core + dlnL_mis_al,
        detect_env=bool(dlnL_al_core >= DLNL_ENV),
        detect_mis=bool(dlnL_mis_al >= DLNL_MIS),
        model=("misaligned" if dlnL_mis_al >= DLNL_MIS or c["detect_mis_c"] else
               "aligned" if dlnL_al_core >= DLNL_ENV else "core"),
        **c, theta_al_c=th_alc, theta_c=th_c,
        rot_al=th_al[4], e_rot_al=err_al[4], env_al=th_al[9], e_env_al=err_al[9], incl_al=angles(th_al, 1.0)[0],
        rot_0=th0[4], incl_0=angles(th0, 1.0)[0], dpi_0=th0[0],
        dlnL_check=dlnL_check, n_start=n_start, flag=";".join(flags), seconds=time.time() - t0,
        # for plotting
        theta=th1, theta_al=th_al, theta0=th0, sp=sp, snr=np.asarray(snr, float), modes=modes)


# ------------------------------------------------------------------------ simulations

def simulate(theta, sp, numax, al=0.0, seed=0):
    """A spectrum drawn from the model: S/B of the kept bins (the padded likelihood arrays of sp["data"] with
    the S/B replaced), χ² (2 dof) noise around the model of theta."""
    rng = np.random.default_rng(seed)
    data = list(sp["data"])
    m = np.asarray(_model(jnp.asarray(theta), data[0], data[2], data[3], data[4], 0.0, sp["res"], al,
                          trig=(data[6], data[7]))[0])
    data[1] = jnp.asarray(m * rng.exponential(1.0, m.size))
    return data


def null_test(nu, snr, numax, dnu, eps, d02, g, n=20, seed=0, truth=None, al=0.0):
    """ΔlnL of the aligned and the misaligned model for n spectra simulated from the core-only fit of a star
    (truth=None), or from the 12 parameters `truth` (injection test). Returns a DataFrame, one row per
    spectrum: dlnL_al_core, dlnL_mis_al and the fitted rot, env, incl, incl_env, lam, beta."""
    sp = gm.prepare_spectrum(nu, snr, numax, dnu, eps, d02)
    th_g = theta_gmodes(g)
    lo, hi, scale = bounds(th_g, np.asarray(nu)[sp["keep"]])
    if truth is None:
        lo0, hi0 = lo.copy(), hi.copy()
        lo0[9:] = hi0[9:] = 0.0
        truth, al = _optimise(np.r_[th_g, 0.0, 0.0, 0.0], lo0, hi0, scale, sp["data"], sp["res"], 1.0)[0], 1.0
    rows = []
    for k in range(n):
        data = simulate(truth, sp, numax, al, seed + k)
        (th0, nll0), (th_al, nll_al), (th1, nll1), _ = fit_data(np.asarray(truth)[:9], data, sp["res"], lo, hi, scale)
        ic, ie, lam, beta = angles(th1)
        rows.append(dict(dlnL_al_core=nll0 - nll_al, dlnL_mis_al=nll_al - min(nll1, nll_al), rot=th1[4], env=th1[9],
                         rot_al=th_al[4], env_al=th_al[9], incl=ic, incl_env=ie, lam=lam, beta=beta))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- plot

def measured_splittings(r, th=None, thr=6.0):
    """Splittings read off the spectrum, for the figure: (ζ, δν [μHz], S/B) of the peaks on the m = ±1 ridges.
    Peaks are local maxima of the 3-bin mean S/B above thr inside the fit window; each is assigned to the
    nearest ridge of the aligned fit (m = 0 peaks are dropped), and its distance from the m = 0 ridge in the
    stretched period, Δτ, is converted back to a frequency splitting δν = |Δτ| ζ ν². In this plane the
    core-only model is the line ζ δν_core and an aligned envelope adds (1 - ζ) δν_env."""
    sp, th = r["sp"], r["theta_al"] if th is None else th
    nu, keep, ns, dns = sp["nu"], sp["keep"], sp["ns"], sp["dns"]
    sm = np.convolve(sp["snr"], np.ones(3) / 3, mode="same")
    i = np.flatnonzero(keep[1:-1] & (sm[1:-1] > thr) & (sm[1:-1] >= sm[:-2]) & (sm[1:-1] > sm[2:])) + 1
    if len(i) == 0:
        return np.array([]), np.array([]), np.array([])
    dpi, q, d01 = th[0], th[2], th[3]
    tp = np.pi * (ns[i] - 0.5 - d01)
    zeta = 1.0 / (1.0 + dpi * nu[i] ** 2 * 1e-6 * dns[i] * q / (np.sin(tp) ** 2 + q ** 2 * np.cos(tp) ** 2))
    cyc = zeta * dpi * nu[i] ** 2 * 1e-6                          # μHz per cycle of phase
    sh = np.asarray(effective(zeta, th[4], th[9], th[7], th[10], th[11], 1.0)[0]) / cyc
    phi = gm.tau_phase(nu[i], ns[i], th[:4])
    best_m, best_d = np.zeros(len(i), int), np.full(len(i), np.inf)
    for m in (-1, 0, 1):
        d = (phi + m * sh + 0.5) % 1.0 - 0.5                      # signed distance from ridge m (cycles)
        better = np.abs(d) < np.abs(best_d)
        best_m[better], best_d[better] = m, d[better]
    ok = (best_m != 0) & (np.abs(best_d) < 0.15)
    return zeta[ok], ((sh - best_m * best_d) * cyc)[ok], sm[i][ok]

def plot_rot(r):
    """Stretched period echelles of the three models with their ridges, δν_eff and i_eff against ζ, and the
    spectrum around νmax."""
    import matplotlib.pyplot as plt
    sp, numax, dnu = r["sp"], r["numax"], r["dnu"]
    nu, keep, ns, dns = sp["nu"], sp["keep"], sp["ns"], sp["dns"]
    sm = np.convolve(sp["snr"], np.ones(3) / 3, mode="same")
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 4, height_ratios=[3, 1.2], width_ratios=[1, 1, 1, 0.8], hspace=0.25, wspace=0.22)
    cols = {-1: "#DD8452", 0: "#C44E52", 1: "#DA8BC3"}
    # legend labels with the likelihood gain over the next simpler model; with an envelope rate given from
    # outside, the aligned and misaligned fits shown are the ones at that rate
    if r.get("theta_c") is not None:
        fits = (("core only", r["theta0"], 1.0), ("aligned", r["theta_al_c"], 1.0), ("misaligned", r["theta_c"], 0.0))
        given = (f"$\\delta\\nu_{{\\rm env}}$ = {r['env_in']:.3f}"
                 + (f" $\\pm$ {r['e_env_in']:.3f}" if np.isfinite(r["e_env_in"]) else "") + " given")
        labels = ("core only", f"aligned at the given rate ($\\Delta\\ln L$ = {r['dlnL_al_c']:+.1f} vs core only)",
                  f"misaligned at the given rate ($\\Delta\\ln L$ = {r['dlnL_mis_c']:+.1f} vs aligned)")
    else:
        fits = (("core only", r["theta0"], 1.0), ("aligned", r["theta_al"], 1.0), ("misaligned", r["theta"], 0.0))
        labels = ("core only", f"aligned ($\\Delta\\ln L$ = {r['dlnL_al_core']:+.1f} vs core only)",
                  f"misaligned ($\\Delta\\ln L$ = {r['dlnL_mis_al']:+.1f} vs aligned)")
    f = np.linspace(nu[keep][0], nu[keep][-1], 4000)
    nsf, dnsf = gm.radial_order(f, sp["rad"])
    for k, (title, th, al) in enumerate(fits):
        ax = fig.add_subplot(gs[0, k])
        dpi, q, d01 = th[0], th[2], th[3]
        ph = gm.tau_phase(nu, ns, th[:4]) % 1.0
        i = np.flatnonzero(keep & (sm > 2.5))
        for rep in (0, 1):
            ax.scatter(ph[i] + rep, nu[i], s=np.clip(sm[i], 0, 60) * 0.5, c="k", lw=0, alpha=0.4, rasterized=True)
        tp = np.pi * (nsf - 0.5 - d01)
        zeta = 1.0 / (1.0 + dpi * f ** 2 * 1e-6 * dnsf * q / (np.sin(tp) ** 2 + q ** 2 * np.cos(tp) ** 2))
        deff = np.asarray(effective(zeta, th[4], th[9], th[7], th[10], th[11], al)[0])
        for m in (-1, 0, 1):
            x = -m * (deff / zeta) * 1e6 / f ** 2 / dpi
            for rep in (-1, 0, 1, 2):
                xx = x % 1.0 + rep
                brk = np.r_[False, np.abs(np.diff(xx)) > 0.5]
                ax.plot(np.where(brk, np.nan, xx), f, color=cols[m], lw=0.9, alpha=0.8,
                        label=f"$m={m:+d}$" if rep == 0 else None)
        ax.set_xlim(0, 2); ax.set_ylim(nu[keep][0], nu[keep][-1])
        ax.set_xlabel(r"$\tau$ mod $\Delta\Pi_1$  [$\Delta\Pi_1$]")
        if k == 0:
            ax.set_ylabel(r"$\nu$ [$\mu$Hz]")
            ax.legend(loc="upper right", fontsize=8)
        ic, ie, lam, beta = angles(th, al)
        txt = f"{labels[k]}\n$\\Delta\\Pi_1$={dpi:.2f} s  $\\delta\\nu_{{\\rm core}}$={th[4]:.4f}  $i_{{\\rm core}}$={ic:.0f}°"
        if k:
            txt += f"\n$\\delta\\nu_{{\\rm env}}$={th[9]:.4f} $\\mu$Hz"
        if k == 2:
            txt += f"  $i_{{\\rm env}}$={ie:.0f}°  $\\lambda$={lam:.0f}°  $\\beta$={beta:.0f}°"
        ax.set_title(txt, fontsize=9, loc="left")

    # δν_eff and i_eff against ζ, with the splittings read off the spectrum
    gz = gs[0, 3].subgridspec(3, 1, hspace=0.08)
    axd, axr, axi = fig.add_subplot(gz[0]), fig.add_subplot(gz[1]), fig.add_subplot(gz[2])
    z = np.linspace(0.0, 1.0, 200)
    tha = fits[1][1]
    zp, dp, wp = measured_splittings(r, tha)
    axd.scatter(zp, dp, s=np.clip(wp, 4, 60) * 0.6, c="k", lw=0, alpha=0.45, zorder=1)
    axr.scatter(zp, dp - zp * tha[4], s=np.clip(wp, 4, 60) * 0.6, c="k", lw=0, alpha=0.45, zorder=1)
    for (title, th, al), c in zip(fits, ("0.5", "#4C72B0", "#C44E52")):
        deff, ci_eff, _ = effective(z, th[4], th[9], th[7], th[10], th[11], al)
        axd.plot(z, np.asarray(deff), color=c, label=title)
        axr.plot(z, np.asarray(deff) - z * tha[4], color=c)
        axi.plot(z, np.degrees(np.arccos(np.sqrt(np.asarray(ci_eff)))), color=c)
    axd.set_ylabel(r"$\delta\nu_{\rm eff}$ [$\mu$Hz]"); axd.legend(fontsize=7); axd.tick_params(labelbottom=False)
    axr.set_ylabel(r"$\delta\nu_{\rm eff}-\zeta\,\delta\nu_{\rm core}$", fontsize=8); axr.tick_params(labelbottom=False)
    lim = max(0.03, 1.5 * tha[9], 2.5 * float(np.std(dp - zp * tha[4])) if len(dp) > 3 else 0.0)
    axr.set_ylim(-lim, lim)
    axi.set_ylabel(r"$i_{\rm eff}$ [deg]"); axi.set_xlabel(r"$\zeta$"); axi.set_ylim(0, 90)
    for a in (axd, axr, axi):
        a.set_xlim(max(0.0, (zp.min() if len(zp) else 0.3) - 0.1), 1.0)
        a.tick_params(labelsize=8)

    axs = fig.add_subplot(gs[1, :])
    c = np.clip(numax, nu[keep][0] + 1.5 * dnu, nu[keep][-1] - 1.5 * dnu)
    w = (nu > c - 1.5 * dnu) & (nu < c + 1.5 * dnu)
    axs.plot(nu[w], r["snr"][w], color="0.6", lw=0.5)
    for (title, th, al), cc, lab in zip(fits, ("k", "#4C72B0", "#C44E52"), labels):
        axs.plot(nu[w], model_spectrum(th, sp, numax, al)[w], color=cc, lw=0.9, label=lab)
    ymax = np.percentile(r["snr"][w], 99.8)
    axs.set_ylim(0, ymax); axs.set_xlim(nu[w][0], nu[w][-1])
    axs.set_xlabel(r"$\nu$ [$\mu$Hz]"); axs.set_ylabel("S/B"); axs.legend(loc="upper left", fontsize=8)
    thm = fits[2][1]
    ratio = 2.0 * thm[4] / thm[9] if thm[9] > 1e-6 else np.nan
    fig.suptitle(f"{r['star']}  $\\nu_{{\\max}}$={numax:.1f} $\\mu$Hz  $\\Delta\\nu$={dnu:.3f} $\\mu$Hz   "
                 + (f"{given}   " if r.get("theta_c") is not None else "")
                 + f"$\\Omega_{{\\rm core}}/\\Omega_{{\\rm env}}$ = {ratio:.1f}   {r['flag']}", fontsize=10)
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
            r = fit_rot(nu, snr, job["numax"], job["dnu"], job["eps"], job["d02"], job["g"], star=star,
                        env_in=job.get("env_in"), e_env_in=job.get("e_env_in"))
        out = Path(job["out"])
        (out / "modes").mkdir(parents=True, exist_ok=True)
        r["modes"].assign(star=star).to_csv(out / "modes" / f"{star}_modes.csv", index=False, float_format="%.5f")
        if job["plot_path"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig = plot_rot(r)
                fig.savefig(job["plot_path"], dpi=100, bbox_inches="tight")
            plt.close(fig)
        row = {k: r[k] for k in RESULT_COLS}
        return row, (f"{star}  δν_core={r['rot']:.4f}  δν_env={r['env']:.4f}±{r['e_env']:.4f}  i={r['incl']:.0f}/"
                     f"{r['incl_env']:.0f}  β={r['beta']:.0f}  ΔlnL={r['dlnL_al_core']:.1f}/{r['dlnL_mis_al']:.1f}"
                     + (f"  | δν_env={r['env_in']:.3f} given: i_env={r['incl_env_c']:.0f}  β={r['beta_c']:.0f}  "
                        f"ΔlnL(mis-al)={r['dlnL_mis_c']:.1f}" if np.isfinite(r["env_in"]) else "")
                     + f"  {r['flag']}  check {r['dlnL_check']:+.1f}  [{r['seconds']:.1f} s]")
    except Exception as e:
        plt.close("all")
        return None, f"{star} FAILED: {e!r}"


def env_rate(prot=None, e_prot=None, env=None, e_env=None):
    """(δν_env, error) in μHz from a rotation period in days (δν_env = 1 / P) or a rate; None without either."""
    ok = lambda x: x is not None and np.isfinite(x) and x > 0
    if ok(env):
        return float(env), (float(e_env) if ok(e_env) else None)
    if ok(prot):
        return DAY_UHZ / prot, (DAY_UHZ * e_prot / prot ** 2 if ok(e_prot) else None)
    return None


def read_env(path):
    """{star: (δν_env, error or None)} from a table with star (or KIC) and prot / e_prot [days] or env / e_env."""
    from .batch import star_name
    t = pd.read_csv(path)
    key = "star" if "star" in t.columns else "KIC"
    out = {}
    for row in t.itertuples(index=False):
        d = row._asdict()
        r = env_rate(d.get("prot"), d.get("e_prot"), d.get("env"), d.get("e_env"))
        if r is not None:
            out[star_name(d[key])] = r
    return out


def select_stars(g):
    """Stars with a gmodes fit without flags other than ALLOWED_FLAGS and a measured splitting."""
    flag = g["flag"].fillna("").astype(str).map(lambda f: set(f.split(";")) - ALLOWED_FLAGS - {""})
    return g[(flag.map(len) == 0) & (g["rot"] > 0)]


def main():
    from . import batch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true", help="every selected star (see select_stars)")
    p.add_argument("--bg-dir", required=True)
    p.add_argument("--bg-fits", default=None)
    p.add_argument("--pmodes-csv", required=True)
    p.add_argument("--gmodes-csv", required=True)
    p.add_argument("--out", default="gmodes_rot")
    p.add_argument("--plot-dir", default=None)
    p.add_argument("-o", "--output", default=None, help="figure file (single star)")
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="only the first N selected stars (testing)")
    p.add_argument("--env-csv", default=None,
                   help="envelope rotation known from outside, per star: columns star (or KIC) and prot [days] "
                        "or env [μHz = 1 / period], optionally e_prot / e_env (without: the rate is fixed)")
    p.add_argument("--prot", type=float, default=None, help="surface rotation period [days] of the named star(s)")
    p.add_argument("--e-prot", type=float, default=None, help="its error [days]")
    p.add_argument("--env", type=float, default=None, help="... or the rate δν_env = Ω_env / 2π [μHz]")
    p.add_argument("--e-env", type=float, default=None, help="its error [μHz]")
    args = p.parse_args()
    given = read_env(args.env_csv) if args.env_csv else {}
    one = env_rate(args.prot, args.e_prot, args.env, args.e_env)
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
    csv_path = out / "gmodes_rot_fits.csv"
    done = set(pd.read_csv(csv_path)["star"]) if args.skip_done and csv_path.exists() else set()
    jobs = []
    for _, row in sel.iterrows():
        star = row["star"]
        if star in done:
            continue
        pr = pm.loc[star]
        jobs.append(dict(star=star, path=str(bg_dir / f"{star}.bg.parquet"), numax=float(bg.loc[star, "numax"]),
                         dnu=float(pr["dnu"]), eps=float(pr["eps"]), d02=float(pr["d02"]), g=row.to_dict(),
                         env_in=(one or given.get(star, (None, None)))[0],
                         e_env_in=(one or given.get(star, (None, None)))[1],
                         out=str(out), plot_path=(str(Path(args.plot_dir) / f"{star}.png") if args.plot_dir
                                                  else (args.output if len(sel) == 1 else None))))
    print(f"{len(jobs)} stars to fit", flush=True)
    rows, failed, dt = batch.run(_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, RESULT_COLS, sort="numax"),
                                 every=20)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)


if __name__ == "__main__":
    main()
