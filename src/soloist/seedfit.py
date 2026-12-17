"""Free Lorentzian fits of seeded modes, order by order: the first fit that soloist.crossings makes of a spectrum
(l=0 and l=2 on the p-mode pattern and one l=1 mode per order, each a Lorentzian with its own frequency, power and
linewidth on a flat baseline per order; L-BFGS-B with analytic gradients, χ² likelihood with 2 degrees of freedom).

This is not the peakbagging: soloist.peakbag fits the list of the identification and nothing else. Here are
fit_modes() as soloist.crossings calls it (multiplets=False, rotation=False), its helpers, range_from_numax() (the
frequency range of a mode list from νmax) and m0_table() (a table of multiplet components brought to one row per
mode). fit_modes() can also search the spectrum for further peaks and label them with the l=1 modes predicted by
soloist.gmodes; no command of the package uses that search. The function is kept as it is so that the
identification gives the same numbers.
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaincc, gammaln


# --- window and seeds
N_DNU = 4.5            # radial orders with ν_{n,0} within νmax ± N_DNU Δν (the gmodes mode lists reach this far)
N_DNU_MAX = 9.0        # ... and at most this far when the range follows the data (mode_range)
RANGE_K = 1.25         # ... half-window of the search in FWHM of the envelope (range_from_numax)
RANGE_MIN, RANGE_SIG = 0.25, 5.0   # ... an order has modes when its peak stands this much / this many σ above its median
EDGE = 0.07            # an order's group starts this far (Δν) below its l=2 mode
SHIFT_L0, SHIFT_L2 = 0.04, 0.05     # frequency box of the seeded modes (Δν)
SHIFT_L1 = 0.08                     # ... of the seeded l=1 modes of a main-sequence star (their own curvature)
L02_WIN = 0.10         # first fit of l=0, 2 alone: from this far below l=2 to this far above l=0 (Δν)
L3_REGION = (0.10, 0.29)            # x = n* mod 1 of the l=3 modes
L1_REGION_LO = 0.05                 # the dipole region starts this far above l=0 (and ends EDGE below l=2)
L2_NEAR = 0.05         # an unmatched peak this close (Δν) to the order's l=2 mode is an l=2 (mixed) mode
L3_WIDTH = 0.25        # ... and one in the l=3 region is l=3 if broader than this × the median radial linewidth

# --- model
RES_FWHM = 1.0         # resolution broadening added to Γ, in bins
GAMMA_MIN = 0.05       # lower bound of Γ, in bins
BASE_BOUNDS = (0.5, 2.0)
GAMMA0_DEFAULT = 0.15  # μHz, radial linewidth assumed for the expected l=1 widths when neither the fit nor gmodes gives one
L0_MIN_H = 3.0         # radial modes higher than this (S/B) give the radial linewidth Γ0 for the expected l=1 widths
GAMMA_PRED_MAX = 3.0   # a matched mixed mode may be this many times broader than expected, Γ0 (1 - ζ) (+ 2 bins)

# --- peak search
SCALES = (1, 3, 5, 9, 15, 25, 41, 67, 109)   # smoothing widths in bins
SCALE_MAX = 0.06       # ... up to this fraction of Δν (and at least 5 bins)
DWARF_DNU = 25.0       # above this Δν (subgiants, main-sequence stars) the linewidth limits scale with Δν and the
                       # search widths go on beyond SCALES up to SCALE_MAX Δν (modes several μHz wide)
DWARF_NMIN = 0.15      # ... and start at this fraction of the radial linewidth: a mode several hundred bins wide looks
                       # like a forest of spikes, each of which a search down to one bin would fit
DWARF_GLO = 0.002      # ... smallest linewidth in Δν (0.2 μHz at Δν = 100), and
DWARF_BASE = (0.9, 1.4)             # ... bounds of an order's baseline (giants: BASE_BOUNDS)
DWARF_Z_BLIND = 30.0   # ... blind peaks need this instead of Z_BLIND: the S/B of a dwarf is not flat to better than
                       # 10-20% (the granulation shoulder below νmax), and with ~10,000 bins per order a broad 3%
                       # excess is "significant"; 55 such l=1 peaks were fitted in KIC 6106415, which has 9 l=1 modes.
                       # The modes of a dwarf come from the pattern (seeds) and from the predicted mixed modes
DWARF_L3_P = 0.5       # ... a peak of the l=3 region is l=3 only below this × the median power of the radial modes:
                       # the mixed l=1 modes of a subgiant fall anywhere in the order (of 32 peaks labelled l=3 in
                       # 33 subgiants, 20 were l=1 modes of Li et al. 2020 at 0.6-2.1 × the radial power and one
                       # an l=3 mode, at 0.46)
L02_LIST_BOX = {0: 0.012, 2: 0.015}   # ... box (Δν) of an l=0 / l=2 seed placed on the smooth ridge of soloist.crossings
L3_D13 = 5.0 / 3.0     # ... l=3 candidates at the l=1 p mode minus this × δν02
DWARF_G = (0.12, 0.15, 0.015)       # ... l=0 and l=2 / peak linewidth limits and the seeds' start width, in Δν
N_PASS = 3             # search / refit rounds
Z_PRED = 8.5           # -ln p needed by a peak matched to a predicted mixed mode
Z_BLIND = 3.0          # a blind peak needs z >= ln(N_bins / n) + Z_BLIND (5% false alarms per scale and star)
TOL_GAP = 0.4          # a peak is matched to a prediction within this fraction of the gap to the next one
TOL_MIN, TOL_MAX = 2.0, 0.03        # ... at least TOL_MIN bins, at most TOL_MAX Δν
BAD_G_FLAGS = ("low_snr", "no_comb", "few_peaks", "p_like")   # gmodes solutions not used for identification

# --- significance
DLNL_KEEP = 5.0        # peaks below this are removed
DLNL_SEP = 3.0         # ... and those whose removal costs less than this once the neighbours are refitted
DLNL_DETECT = 8.0      # `detected`, peaks
DLNL_DETECT_SEED = 6.0 # `detected`, seeded l=0 and l=2 modes (their position is known beforehand)

MODE_COLS = ["star", "l", "m", "n_p", "n_g", "id", "fc", "e_fc", "gamma", "e_gamma", "height", "e_height",
             "power", "e_power", "amp", "e_amp", "zeta", "nu_pred", "blend", "dlnL", "dlnL_sep", "detected", "z", "scale",
             "order", "base", "flag", "mult"]
RESULT_COLS = ["star", "numax", "dnu", "eps", "d02", "n_orders", "n_modes", "n_detected",
               "n_l0", "n_l0_det", "n_l2", "n_l2_det", "n_l3", "n_l3_det", "n_l1", "n_l1_det", "n_l1_id",
               "n_unid", "gamma0", "base", "rms_pred", "dlnL", "incl", "e_incl", "incl_lo", "incl_hi", "n_mult",
               "n_mult2", "rot_core", "e_rot_core", "rot_env", "e_rot_env", "rot_core0", "e_rot_core0", "dlnL_tied",
               "incl_p", "incl_p_lo", "incl_p_hi", "split_p", "split_p_lo", "split_p_hi", "split_sini",
               "split_sini_lo", "split_sini_hi", "prot_p", "dlnL_rot", "n_rot", "rot_flag", "rot_time",
               "l1_from", "p_flag", "g_flag", "flag", "time"]


# ------------------------------------------------------------------------ model

def lorentz(nu, f, P, G, res_w):
    """Resolution-broadened Lorentzians, one row per mode: (2 P / π Γ') / (1 + 4 (ν - f)² / Γ'²)."""
    Go = G + res_w
    x = (nu[None, :] - f[:, None]) * (2.0 / Go)[:, None]
    return ((2.0 / np.pi) * P / Go)[:, None] / (1.0 + x * x)


def _nll_grad(theta, nu, s, wt, rest, fc, sh, res_w, fit_b):
    """χ² (2 dof) negative log-likelihood of one block and its gradient. theta = [ln b, t_k, ln P_k, ln Γ_k]
    with ν_k = fc_k + sh_k t_k; rest = the part of the model that is held fixed."""
    k = len(fc)
    b = np.exp(theta[0])
    P, G = np.exp(theta[1 + k:1 + 2 * k]), np.exp(theta[1 + 2 * k:])
    Go = G + res_w
    x = (nu[None, :] - (fc + sh * theta[1:1 + k])[:, None]) * (2.0 / Go)[:, None]
    L = 1.0 / (1.0 + x * x)
    AL = ((2.0 / np.pi) * P / Go)[:, None] * L
    m = rest + b + AL.sum(0)
    val = np.sum(wt * (np.log(m) + s / m))
    g = wt * (m - s) / (m * m)
    ALg = AL * g
    grad = np.empty_like(theta)
    grad[0] = b * g.sum() if fit_b else 0.0
    grad[1:1 + k] = (ALg * L * x).sum(1) * 4.0 * sh / Go
    grad[1 + k:1 + 2 * k] = ALg.sum(1)
    grad[1 + 2 * k:] = (ALg * (1.0 - 2.0 * L)).sum(1) * G / Go
    return val, grad


def _fisher_errors(nu, wt, rest, b, f, P, G, res_w, free_f, free_g, fit_b):
    """1σ errors of (ln b, f_k, ln P_k, ln Γ_k) and the ln P - ln Γ covariances from the inverse Fisher matrix;
    free_f / free_g: modes whose frequency / linewidth is not on a bound (the others get nan and are left out)."""
    k = len(f)
    Go = G + res_w
    x = (nu[None, :] - f[:, None]) * (2.0 / Go)[:, None]
    L = 1.0 / (1.0 + x * x)
    AL = ((2.0 / np.pi) * P / Go)[:, None] * L
    m = rest + b + AL.sum(0)
    J = np.empty((1 + 3 * k, len(nu)))
    J[0] = b
    J[1:1 + k] = AL * L * x * (4.0 / Go)[:, None]
    J[1 + k:1 + 2 * k] = AL
    J[1 + 2 * k:] = AL * (1.0 - 2.0 * L) * (G / Go)[:, None]
    free = np.r_[fit_b, free_f, np.ones(k, bool), free_g]
    Jf = J[free]
    F = (Jf * (wt / (m * m))) @ Jf.T
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    try:
        cov = np.linalg.inv(F / np.outer(d, d)) / np.outer(d, d)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(F / np.outer(d, d)) / np.outer(d, d)
    full = np.full((1 + 3 * k, 1 + 3 * k), np.nan)
    full[np.ix_(free, free)] = cov
    var = np.diag(full).copy()
    var[var <= 0] = np.nan
    err = np.sqrt(var)
    cov_pg = full[np.arange(1 + k, 1 + 2 * k), np.arange(1 + 2 * k, 1 + 3 * k)]
    return err[0], err[1:1 + k], err[1 + k:1 + 2 * k], err[1 + 2 * k:], cov_pg


def _fit_block(nu, s, wt, rest, lnb, fc, sh, f, lnP, lnG, lnG_lo, lnG_hi, res_w, fit_b=True, maxiter=400,
               base_bounds=BASE_BOUNDS):
    """Optimise one block of modes (and its baseline). Returns (nll, ln b, f, ln P, ln Γ)."""
    k = len(fc)
    t0 = np.clip((f - fc) / sh, -1.0, 1.0)
    theta0 = np.r_[lnb, t0, lnP, np.clip(lnG, lnG_lo, lnG_hi)]
    lb = np.log(base_bounds)
    bounds = ([(lb[0], lb[1]) if fit_b else (lnb, lnb)] + [(-1.0, 1.0)] * k + [(-25.0, 25.0)] * k
              + list(zip(lnG_lo, lnG_hi)))
    r = minimize(_nll_grad, theta0, args=(nu, s, wt, rest, fc, sh, res_w, fit_b), jac=True, method="L-BFGS-B",
                 bounds=bounds, options=dict(maxiter=maxiter, maxcor=20))
    th = r.x
    return float(r.fun), th[0], fc + sh * th[1:1 + k], th[1 + k:1 + 2 * k], th[1 + 2 * k:]


# ------------------------------------------------------------------- peak search

def _z_mean(y, n):
    """-ln of the probability that the mean of n unit-exponential bins exceeds y."""
    a = n * np.maximum(y, 0.0)
    q = gammaincc(n, a)
    z = -np.log(np.maximum(q, 1e-300))
    big = q < 1e-280
    if big.any():
        z[big] = a[big] - (n - 1) * np.log(a[big]) + gammaln(n)
    return z


def find_peaks(ratio, ok, nmax_bin, scales=SCALES, zmin=Z_PRED, nmin=1):
    """Peaks of the ratio spectrum / model at several smoothing widths.

    For each width n (bins) the centred running mean is turned into z = -ln p; local maxima of z above zmin in
    bins with ok and n <= nmax_bin are candidates. They are taken in order of z; a candidate whose window
    overlaps the window of a peak already taken is dropped (the most significant scale describes a peak; the
    edge of a broad peak is not a second one). A real neighbour hidden this way shows up in the next round,
    in the ratio to the model that then includes the first. Returns index, n, z and the mean ratio of the
    accepted peaks, sorted by index."""
    N = len(ratio)
    cs = np.r_[0.0, np.cumsum(ratio)]
    idx, nn, zz, yy = [], [], [], []
    for n in scales:
        h = n // 2
        if n > N // 3:
            break
        if n < nmin:                                        # dwarfs: no peaks much narrower than the modes
            continue
        sm = np.ones(N)
        sm[h:N - h] = (cs[n:] - cs[:-n]) / n
        z = _z_mean(sm, n)
        i = np.arange(1, N - 1)
        pk = i[(z[i] > z[i - 1]) & (z[i] >= z[i + 1]) & (z[i] > zmin) & ok[i] & (n <= nmax_bin[i])]
        idx.append(pk); nn.append(np.full(len(pk), n)); zz.append(z[pk]); yy.append(sm[pk])
    idx, nn, zz, yy = (np.concatenate(a) for a in (idx, nn, zz, yy))
    window = np.zeros(N, bool)          # windows of the accepted peaks
    sel = []
    for j in np.argsort(zz)[::-1]:
        i, h = idx[j], nn[j] // 2
        if window[max(i - h, 0):i + h + 1].any():
            continue
        sel.append(j)
        window[max(i - h, 0):i + h + 1] = True
    sel = np.array(sorted(sel, key=lambda j: idx[j]), int)
    return idx[sel], nn[sel], zz[sel], yy[sel]


# ------------------------------------------------------------- mixed-mode predictions

def prepare_predictions(pred, gamma0, incl, rot, res, numax, env_sig):
    """Predicted l=1 modes (DataFrame m, n_p, n_g, nu, zeta of soloist.gmodes) -> one row per mode the data
    can separate: predictions closer than max(2 bins, 0.7 Γ0 (1 - ζ)) are merged into the one with the largest
    expected height (`blend` = number merged, frequency = the height-weighted mean). Without rotation only
    m = 0 is kept. Adds gamma_exp = Γ0 (1 - ζ)."""
    p = pred.sort_values("nu").reset_index(drop=True)
    if not (np.isfinite(rot) and rot > 0):
        p = p[p["m"] == 0].reset_index(drop=True)
    if len(p) == 0:
        return None
    ci = np.cos(np.radians(incl)) ** 2 if np.isfinite(incl) else 1.0 / 3.0
    vis = np.where(p["m"].to_numpy() == 0, ci, 0.5 * (1.0 - ci)) if (np.isfinite(rot) and rot > 0) else 1.0
    g_exp = gamma0 * (1.0 - p["zeta"].to_numpy())
    h_exp = (np.maximum(vis, 0.02) * np.exp(-0.5 * ((p["nu"].to_numpy() - numax) / env_sig) ** 2)
             * g_exp / (g_exp + res))
    nu = p["nu"].to_numpy()
    close = np.diff(nu) < np.maximum(2.0 * res, 0.7 * np.minimum(g_exp[1:], g_exp[:-1]))
    cluster = np.r_[0, np.cumsum(~close)]
    rows = []
    for c in np.unique(cluster):
        j = np.flatnonzero(cluster == c)
        best = j[np.argmax(h_exp[j])]
        rows.append(dict(m=int(p["m"][best]), n_p=int(p["n_p"][best]), n_g=int(p["n_g"][best]),
                         nu=float(np.sum(nu[j] * h_exp[j]) / np.sum(h_exp[j])), zeta=float(p["zeta"][best]),
                         gamma_exp=float(g_exp[best]), blend=len(j)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ the fit

class _Modes:
    """Growing table of modes as numpy arrays (one entry per mode)."""
    FIELDS = dict(l=int, kind=int, grp=int, fc=float, sh=float, f=float, lnP=float, lnG=float, g_hi=float,
                  pid=int, z=float, scale=int)
    SEED, PEAK = 0, 1

    def __init__(self):
        for k, t in self.FIELDS.items():
            setattr(self, k, np.empty(0, t))

    def __len__(self):
        return len(self.f)

    def add(self, **kw):
        for k, t in self.FIELDS.items():
            setattr(self, k, np.r_[getattr(self, k), np.atleast_1d(np.asarray(kw[k], t))])

    def keep(self, mask):
        for k in self.FIELDS:
            setattr(self, k, getattr(self, k)[mask])


def fit_modes(nu, snr, numax, dnu, eps, d02, alpha=None, pred=None, gamma0=None, incl=np.nan, rot=np.nan,
              bkg=None, nyquist=None, star="star", n_dnu=N_DNU, n_pass=N_PASS, z_pred=Z_PRED, z_blind=Z_BLIND,
              dlnl_keep=DLNL_KEEP, dlnl_sep_min=DLNL_SEP, dlnl_detect=DLNL_DETECT, dlnl_detect_seed=DLNL_DETECT_SEED,
              seed_l02=True, multiplets=True, incl_mode="global", mcmc=0, d01=None, rotation=True, pred_seed=False):
    """Fit the seeded modes of one star (and, when no l=1 mode is seeded, search for further peaks). Returns a dict:
    `modes` (DataFrame, MODE_COLS), the per-star summary (RESULT_COLS) and the arrays a figure needs.

    nu, snr       background-normalised spectrum (mean 1 away from the modes), μHz
    numax, dnu, eps, d02   p-mode asymptotic values (d02 in μHz), e.g. from soloist.pmodes
    alpha         curvature of the radial pattern (default: Mosser et al. 2013 scaling)
    pred          predicted l=1 mixed modes: DataFrame with m, n_p, n_g, nu, zeta (the modes/<star>_modes.csv
                  of soloist.gmodes); None: the l=1 peaks are fitted but not identified
    gamma0, incl, rot   radial linewidth [μHz], inclination [deg] and δν_rot [μHz] of the gmodes fit: they set
                  the expected widths and which predictions are merged (not the fitted values)
    bkg           background level [ppm²/μHz] on the grid of nu (power / S/B), for amplitudes in ppm
    nyquist       Nyquist frequency [μHz] of the apodisation correction of the amplitudes
    seed_l02      False: no l=0 / l=2 seeds either, every mode is found as a peak (for tests on noise)
    d01           δν01 of soloist.pmodes [μHz]: for a main-sequence star (Δν > DWARF_DNU, no predicted mixed modes)
                  one l=1 mode per order is seeded at ν_{n,0} + Δν / 2 - δν01, like the l=0 and l=2 modes
    pred_seed     True (Δν > DWARF_DNU): `pred` is the complete l=1 list of soloist.crossings (the p modes of the
                  pattern and the few g modes coupled to them): one l=1 mode is seeded at each of its frequencies
                  (a list without g modes, n_g = 0 throughout, is a p-like star: as with pred=None, at these positions)
    multiplets, rotation, incl_mode, mcmc   accepted and ignored: every mode stays a free Lorentzian here
                  (multiplets and rotation are fitted by soloist.peakbag)

    A star with Δν > DWARF_DNU whose l=1 modes are seeded (on the p pattern or on the list of soloist.crossings)
    gets no other modes: no search for peaks.
    """
    from .gmodes import alpha_mosser, fit_radial, locate_radial, radial_order
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)
    good = np.isfinite(snr) & (snr > 0)
    lo, hi = numax - (n_dnu + 1.5) * dnu, numax + (n_dnu + 1.5) * dnu
    sel = good & (nu > lo) & (nu < hi)
    if sel.sum() < 100:
        raise ValueError(f"{star}: too few points in the window ({sel.sum()})")
    nu, s = nu[sel], snr[sel]
    bkg = None if bkg is None else np.asarray(bkg, float)[sel]
    res = float(np.median(np.diff(nu)))
    res_w = RES_FWHM * res
    N = len(nu)

    # ---- radial pattern and groups
    rad = dict(dnu=float(dnu), eps=float(eps), nmax=float(numax / dnu - eps),
               alpha=float(alpha_mosser(dnu) if alpha is None else alpha))
    for _ in range(2):
        rad = fit_radial(locate_radial(nu, s, rad, numax, n_dnu), rad, numax)
    ns, _ = radial_order(nu, rad)
    dnu = rad["dnu"]
    d02 = float(np.clip(d02, 0.05 * dnu, 0.25 * dnu))
    n_lo = int(np.ceil(np.interp(max(numax - n_dnu * dnu, nu[0] + (d02 + EDGE * dnu)), nu, ns)))
    n_hi = int(np.floor(np.interp(min(numax + n_dnu * dnu, nu[-1] - 0.9 * dnu), nu, ns)))
    if n_hi - n_lo < 1:
        raise ValueError(f"{star}: fewer than two radial orders in the spectrum")
    orders = np.arange(n_lo, n_hi + 1)
    c0 = np.interp(orders, ns, nu)                           # l=0 guesses
    c2 = c0 - d02
    edges = np.r_[c2 - EDGE * dnu, np.interp(n_hi + 1, ns, nu) - d02 - EDGE * dnu]
    ie = np.searchsorted(nu, edges)                          # group g = bins ie[g]:ie[g+1]
    n_grp = len(orders)
    grp_of_bin = np.clip(np.searchsorted(edges, nu, side="right") - 1, -1, n_grp)
    grp_of_bin[grp_of_bin == n_grp] = -1
    in_grp = grp_of_bin >= 0
    x_bin = ns - np.floor(ns)                                # position in the order

    g0_hi, g2_hi = min(0.6, 0.12 * dnu), min(1.0, 0.20 * dnu)
    dwarf = dnu > DWARF_DNU
    if dwarf:
        g0_hi, g2_hi = DWARF_G[0] * dnu, DWARF_G[1] * dnu
    g_lo = GAMMA_MIN * res
    base_bounds = BASE_BOUNDS
    if dwarf:           # modes as wide as a tenth of Δν: a low baseline plus broad Lorentzians would fit the noise floor
        g_lo, base_bounds = max(g_lo, DWARF_GLO * dnu), DWARF_BASE
        z_blind = max(z_blind, DWARF_Z_BLIND)
    g0_hi, g2_hi = max(g0_hi, 4 * res), max(g2_hi, 6 * res)

    l02_seed = None
    if pred_seed and pred is not None and "l" in pred.columns:      # soloist.crossings also lists its l=0 and l=2
        l02_seed = {q: np.sort(pred.loc[pred["l"] == q, "nu"].to_numpy()) for q in (0, 2)}
        pred = pred[pred["l"] == 1]
    seed_l1 = bool(dwarf and seed_l02 and (pred is None or len(pred) == 0) and d01 is not None and np.isfinite(d01))
    seed_mix = bool(dwarf and seed_l02 and pred_seed and pred is not None and len(pred) > 0)
    p_list = None
    if seed_mix and not np.any(pred["n_g"] != 0):           # soloist.crossings without g modes: the p modes of its
        seed_mix, seed_l1 = False, True                     # pattern (δν01 a parabola in n) instead of one δν01
        p_list = np.sort(pred.loc[(pred["m"] == 0) & (pred["nu"] > edges[0]) & (pred["nu"] < edges[-1]), "nu"].to_numpy())
    P_ = None
    M = _Modes()
    base = np.zeros(n_grp)                                   # ln baseline per group
    k_sm = max(int(round(0.012 * dnu / res)) | 1, 3)
    sm = np.convolve(s, np.ones(k_sm) / k_sm, mode="same")
    if seed_l02:
        for g in range(n_grp):
            gi2, gi0 = (DWARF_G[2] * dnu,) * 2 if dwarf else (min(0.25, 0.7 * g2_hi), min(0.15, 0.7 * g0_hi))
            seeds = [(2, c2[g], SHIFT_L2, gi2, g2_hi), (0, c0[g], SHIFT_L0, gi0, g0_hi)]
            for l, c, shf, gi, ghi in seeds:
                if l02_seed is not None and len(l02_seed[l]):       # on the smooth ridge, in a small box
                    a = l02_seed[l][np.argmin(np.abs(l02_seed[l] - c))]
                    if abs(a - c) < 0.08 * dnu:
                        c, shf = float(a), L02_LIST_BOX[l]
                near = np.abs(nu - c) < 0.03 * dnu
                h = max(float(sm[near].max()) - 1.0, 0.5) if near.any() else 0.5
                M.add(l=l, kind=M.SEED, grp=g, fc=c, sh=min(shf * dnu, 0.45 * d02), f=c,
                      lnP=np.log(0.5 * np.pi * h * (gi + res_w)), lnG=np.log(gi), g_hi=ghi, pid=-1, z=np.nan,
                      scale=0)

    def comps(idx, sl=slice(None)):
        return lorentz(nu[sl], M.f[idx], np.exp(M.lnP[idx]), np.exp(M.lnG[idx]), res_w)

    def model_all():
        m = np.ones(N)
        for g in range(n_grp):
            m[ie[g]:ie[g + 1]] = np.exp(base[g])
        if len(M):
            for j0 in range(0, len(M), 64):                  # in chunks: bounded memory
                m += comps(np.arange(j0, min(j0 + 64, len(M)))).sum(0)
        return m

    def fit_group(g, fit_b=True, wt=None, maxiter=400):
        sl = slice(ie[g], ie[g + 1])
        if sl.stop - sl.start < 10:
            return
        own = np.flatnonzero(M.grp == g)
        oth = np.flatnonzero(M.grp != g)
        rest = comps(oth, sl).sum(0) if len(oth) else np.zeros(sl.stop - sl.start)
        w = np.ones(sl.stop - sl.start) if wt is None else wt[sl]
        if len(own) == 0:
            if fit_b:                                        # baseline alone: mean of the residual
                base[g] = np.log(np.clip(np.mean(s[sl] - rest), *base_bounds))
            return
        _, base[g], M.f[own], M.lnP[own], M.lnG[own] = _fit_block(
            nu[sl], s[sl], w, rest, base[g], M.fc[own], M.sh[own], M.f[own], M.lnP[own], M.lnG[own],
            np.full(len(own), np.log(g_lo)), np.log(M.g_hi[own]), res_w, fit_b=fit_b, maxiter=maxiter,
            base_bounds=base_bounds)

    # ---- 1. l=0 and l=2 alone, on their own stretch of each order, baseline 1
    if seed_l02:
        w02 = np.zeros(N)
        for g in range(n_grp):
            w02[(nu > c2[g] - L02_WIN * dnu) & (nu < c0[g] + L02_WIN * dnu)] = 1.0
        for g in range(n_grp):
            fit_group(g, fit_b=False, wt=w02, maxiter=200)

    # ---- 1b. seeded l=1 modes of a star with Δν > DWARF_DNU, added once l=0 and l=2 are in place (put in together
    #          with them, they move to the edge of their box in a fit that gives their region no weight):
    #          the p modes of the pattern, or the list of soloist.crossings (p modes and the g modes coupled to them)
    if seed_l1 or seed_mix:
        zeta1 = None
        if seed_mix:
            q = pred[(pred["m"] == 0) & (pred["nu"] > edges[0]) & (pred["nu"] < edges[-1])].sort_values("nu")
            f1, zeta1 = q["nu"].to_numpy(), q["zeta"].to_numpy()
        else:
            f1 = p_list if p_list is not None else c0 + 0.5 * dnu - d01
        g0_fit = float(np.median(np.exp(M.lnG[M.l == 0])))
        g1 = np.clip(g0_fit * (1.0 - (zeta1 if seed_mix else 0.0)) * np.ones(len(f1)), 4.0 * g_lo, 0.7 * g2_hi)
        if seed_mix:
            P_ = pd.DataFrame(dict(m=0, n_p=q["n_p"].to_numpy(int), n_g=q["n_g"].to_numpy(int), nu=f1, zeta=zeta1,
                                   gamma_exp=g1, blend=1))
        gap1 = np.minimum(np.r_[np.inf, np.diff(f1)], np.r_[np.diff(f1), np.inf])
        ratio = s / model_all()
        for j, c in enumerate(f1):
            sh = min(SHIFT_L1 * dnu, 0.45 * gap1[j])
            k = max(int(round(g1[j] / res)) | 1, 3)                       # start on the excess, smoothed over the width
            a, b = np.searchsorted(nu, [c - sh - 0.5 * k * res, c + sh + 0.5 * k * res])
            f, h = c, 0.5
            if b - a > k + 2:
                r_sm = np.convolve(ratio[a:b], np.ones(k) / k, mode="valid")
                x_sm = nu[a:b][(k - 1) // 2:(k - 1) // 2 + len(r_sm)]
                ins = np.abs(x_sm - c) < 0.9 * sh
                if ins.any():
                    i = np.flatnonzero(ins)[np.argmax(r_sm[ins])]
                    f, h = float(x_sm[i]), max(float(r_sm[i]) - 1.0, 0.5)
            M.add(l=1, kind=M.SEED, grp=int(np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_grp - 1)),
                  fc=c, sh=sh, f=f, lnP=np.log(0.5 * np.pi * h * (g1[j] + res_w)), lnG=np.log(g1[j]), g_hi=g2_hi,
                  pid=j if seed_mix else -1, z=np.nan, scale=0)
        for _ in range(2):
            for g in range(n_grp):
                fit_group(g)
        # l=3 candidates, one per order at ν_π - (5/3) δν02 (δν13 / δν02 = 5/3 asymptotically): kept only if the
        # data ask for them (dlnL >= dlnl_detect) and they are fainter than DWARF_L3_P of the radial modes
        f_pi = p_list if p_list is not None else c0 + 0.5 * dnu - (d01 if d01 is not None and np.isfinite(d01) else 0.0)
        if seed_mix:
            f_pi = c0 + 0.5 * dnu - (d01 if d01 is not None and np.isfinite(d01) else 0.0)
        for c in np.asarray(f_pi) - L3_D13 * d02:
            if not (edges[0] + 0.05 * dnu < c < edges[-1] - 0.05 * dnu) or np.abs(M.f - c).min() < 0.035 * dnu:
                continue
            M.add(l=3, kind=M.PEAK, grp=int(np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_grp - 1)), fc=c,
                  sh=0.03 * dnu, f=c, lnP=np.log(0.5 * np.pi * 0.3 * (g0_fit + res_w)), lnG=np.log(g0_fit), g_hi=g2_hi,
                  pid=-1, z=np.nan, scale=-3)
        for g in range(n_grp):
            fit_group(g)

    # ---- predictions: expected widths from the radial linewidth just fitted (else the gmodes Γ0)
    use_pred = pred is not None and len(pred) > 0
    env_sig = 0.66 * numax ** 0.88 / 2.355
    if seed_mix:
        use_pred = len(P_) > 0
    elif p_list is not None:
        use_pred = False
    elif use_pred:
        ok0 = (M.l == 0) & (np.exp(M.lnP - np.log(np.exp(M.lnG) + res_w)) * 2 / np.pi > L0_MIN_H) \
            & (np.exp(M.lnG) > res) & (np.exp(M.lnG) < 0.97 * M.g_hi)
        if ok0.sum() >= 2:
            gamma0 = float(np.median(np.exp(M.lnG[ok0])))
        elif gamma0 is None or not np.isfinite(gamma0):
            gamma0 = GAMMA0_DEFAULT
        P_ = prepare_predictions(pred[(pred["nu"] > edges[0]) & (pred["nu"] < edges[-1])], float(gamma0), incl,
                                 rot, res, numax, env_sig)
        use_pred = P_ is not None and len(P_) >= 3
    if use_pred:
        p_nu = P_["nu"].to_numpy()
        gap = np.minimum(np.r_[np.inf, np.diff(p_nu)], np.r_[np.diff(p_nu), np.inf])
        p_tol = np.clip(TOL_GAP * gap, TOL_MIN * res, TOL_MAX * dnu)
        p_taken = np.zeros(len(p_nu), bool)
        p_ghi = np.clip(GAMMA_PRED_MAX * P_["gamma_exp"].to_numpy() + 2.0 * res, 4.0 * res, g0_hi)

    # ---- largest smoothing width per bin
    n_max = max(SCALE_MAX * dnu / res, 5.0)
    n_min = 1
    if dwarf:                                                    # search widths from DWARF_NMIN of the radial linewidth
        g_seed = np.exp(M.lnG[(M.l == 0)]) if len(M) else np.array([])
        n_min = int(max(DWARF_NMIN * (np.median(g_seed) if len(g_seed) else DWARF_G[2] * dnu) / res, 1))
    scales = list(SCALES)
    while dwarf and scales[-1] * 1.65 < n_max:                   # broad modes: wider smoothing, same geometric step
        scales.append(int(round(scales[-1] * 1.65)) | 1)
    scales = tuple(scales)
    nmax_bin = np.full(N, n_max)
    x2 = 1.0 - d02 / dnu
    l1_region = (x_bin > L1_REGION_LO) & (x_bin < x2 - EDGE)
    l3_region = (x_bin > L3_REGION[0]) & (x_bin < L3_REGION[1])
    if use_pred:
        lim = np.clip(1.5 * P_["gamma_exp"].to_numpy() / res + 2.0, 3.0, np.maximum(0.5 * gap / res, 3.0))
        lim_bin = np.interp(nu, p_nu, lim)
        only_l1 = l1_region & ~l3_region
        nmax_bin[only_l1] = np.minimum(nmax_bin[only_l1], lim_bin[only_l1])

    # ---- 2. search the ratio for peaks, add, refit; repeat. With predictions, a last round without the limit
    #         on the smoothing width picks up what is left as broad excess (blended or unresolved modes).
    n_ok = int(in_grp.sum())
    rounds = [nmax_bin] * n_pass + ([np.full(N, n_max)] if use_pred else [])
    if seed_l1 or seed_mix:                                  # a dwarf with seeded l=1 modes: the seeds, nothing else
        rounds = []
    for ipass, nmax_now in enumerate(rounds):
        ratio = s / model_all()
        idx, nn, zz, yy = find_peaks(ratio, in_grp, nmax_now, scales=scales, zmin=min(z_pred, z_blind + 1.0),
                                     nmin=n_min)
        new = 0
        for i, n, z, y in sorted(zip(idx, nn, zz, yy), key=lambda a: -a[2]):
            f = nu[i]
            Go = np.exp(M.lnG) + res_w
            if len(M) and np.any(np.abs(M.f - f) < np.maximum(1.5 * res, 0.3 * Go)):
                continue                                     # an existing mode sits here
            pid = -1
            if use_pred:
                j = int(np.argmin(np.abs(p_nu - f)))
                if abs(p_nu[j] - f) <= p_tol[j] and not p_taken[j] and n <= max(lim[j], 3.0):
                    pid = j
            if z < (z_pred if pid >= 0 else np.log(max(n_ok / n, 1.0)) + z_blind):
                continue
            d = np.abs(M.f - f).min() if len(M) else np.inf
            sh = float(np.clip(0.45 * d, 1.5 * res, max(2.0 * res, 0.5 * n * res)))
            g = int(grp_of_bin[i])
            mixed = pid >= 0
            ghi = p_ghi[pid] if mixed else g2_hi
            G0 = 0.5 * res if n == 1 else min(0.5 * n * res, 0.7 * ghi)
            if mixed:
                G0 = float(np.clip(P_["gamma_exp"][pid], 0.3 * res, 0.7 * ghi))
                p_taken[pid] = True
            mloc = s[i] / ratio[i]
            M.add(l=1, kind=M.PEAK, grp=g, fc=f, sh=sh, f=f, lnP=np.log(1.5 * max(y - 1.0, 0.2) * mloc * n * res),
                  lnG=np.log(G0), g_hi=ghi, pid=pid, z=z, scale=n)
            new += 1
        if new == 0 and ipass:
            if ipass >= n_pass - 1:
                break
            continue
        for g in range(n_grp):
            fit_group(g)

    # ---- 3. significance. dlnL: the mode removed, everything else fixed (is there power here);
    #         dlnL_sep: the mode removed and its neighbours refitted (is it needed as a separate mode)
    def dlnl_fixed():
        out = np.full(len(M), np.inf)
        m = model_all()
        for g in range(n_grp):
            sl = slice(ie[g], ie[g + 1])
            own = np.flatnonzero(M.grp == g)
            if len(own) == 0 or sl.stop - sl.start < 10:
                continue
            m0 = m[sl][None, :] - comps(own, sl)
            out[own] = (np.sum(np.log(m0) + s[sl] / m0, axis=1) - np.sum(np.log(m[sl]) + s[sl] / m[sl]))
        return out, m

    def neighbours(k, Go_all):
        return np.flatnonzero((np.abs(M.f - M.f[k]) < 3.0 * (Go_all + Go_all[k])) & (np.arange(len(M)) != k))

    def dlnl_sep(which, m_full):
        Go_all = np.exp(M.lnG) + res_w
        out = np.full(len(which), np.nan)
        for q, k in enumerate(which):
            hw = max(10.0 * Go_all[k], 20.0 * res)
            i0, i1 = np.searchsorted(nu, [M.f[k] - hw, M.f[k] + hw])
            sl = slice(i0, i1)
            nb = neighbours(k, Go_all)
            m0 = m_full[sl] - comps(np.array([k]), sl)[0]
            without = np.sum(np.log(m0) + s[sl] / m0)
            if len(nb):
                rest = m0 - comps(nb, sl).sum(0)             # baseline and far modes, fixed
                without = min(without, _fit_block(
                    nu[sl], s[sl], np.ones(i1 - i0), rest, -30.0, M.fc[nb], M.sh[nb], M.f[nb], M.lnP[nb],
                    M.lnG[nb], np.full(len(nb), np.log(g_lo)), np.log(M.g_hi[nb]), res_w, fit_b=False,
                    maxiter=40)[0])
            out[q] = without - np.sum(np.log(m_full[sl]) + s[sl] / m_full[sl])
        return out

    # remove peaks the data do not ask for: not enough power, or absorbed by the neighbours. Several at a time
    # when they are not each other's neighbours; the orders touched are refitted and tested again.
    # (Tried and not adopted: testing the removal also from a start in which the nearest neighbour
    # stands in for both modes. It merged real neighbouring modes: on simulated RGB spectra the isolated
    # unresolved modes with H > 10 found fell from 85% to 67% and the false modes rose from 0.8 to 1.3 per star.)
    d_fix, m_full = dlnl_fixed()
    d_sep = dlnl_sep(np.arange(len(M)), m_full)
    for _ in range(6):
        p0_now = np.median(np.exp(M.lnP[(M.kind == M.SEED) & (M.l == 0)])) if np.any((M.kind == M.SEED) & (M.l == 0)) else np.inf
        bad = np.flatnonzero((M.kind == M.PEAK) & ((d_fix < dlnl_keep) | (d_sep < dlnl_sep_min)
                                                    | ((M.scale == -3) & ((d_fix < dlnl_detect) | (np.exp(M.lnP) > DWARF_L3_P * p0_now)))))
        if len(bad) == 0:
            break
        Go_all = np.exp(M.lnG) + res_w
        drop = np.zeros(len(M), bool)
        blocked = np.zeros(len(M), bool)
        for k in bad[np.argsort(np.minimum(d_fix[bad], d_sep[bad]))]:
            if not blocked[k]:
                drop[k] = True
                blocked[neighbours(k, Go_all)] = True
        if use_pred:
            p_taken[M.pid[drop & (M.pid >= 0)]] = False
        touched = np.unique(M.grp[drop])
        M.keep(~drop)
        d_fix, d_sep = d_fix[~drop], d_sep[~drop]
        for g in touched:
            fit_group(g)
        d_fix, m_full = dlnl_fixed()
        redo = np.flatnonzero(np.isin(M.grp, touched))
        d_sep[redo] = dlnl_sep(redo, m_full)
    for g in range(n_grp):
        fit_group(g)
    d_fix, m_full = dlnl_fixed()
    d_sep = dlnl_sep(np.arange(len(M)), m_full)
    dlnl = d_fix

    # ---- 5. errors
    e_f, e_lnP, e_lnG, cov_pg = (np.full(len(M), np.nan) for _ in range(4))
    e_base = np.full(n_grp, np.nan)
    at_bound = np.abs(M.f - M.fc) > 0.98 * M.sh
    g_min, g_max = M.lnG < np.log(g_lo) + 1e-3, M.lnG > np.log(M.g_hi) - 1e-3
    for g in range(n_grp):
        sl = slice(ie[g], ie[g + 1])
        own = np.flatnonzero(M.grp == g)
        if len(own) == 0 or sl.stop - sl.start < 10:
            continue
        oth = np.flatnonzero(M.grp != g)
        rest = comps(oth, sl).sum(0) if len(oth) else np.zeros(sl.stop - sl.start)
        e_base[g], e_f[own], e_lnP[own], e_lnG[own], cov_pg[own] = _fisher_errors(
            nu[sl], np.ones(sl.stop - sl.start), rest, np.exp(base[g]), M.f[own], np.exp(M.lnP[own]),
            np.exp(M.lnG[own]), res_w, ~at_bound[own], ~(g_min[own] | g_max[own]), True)

    # ---- 6. identification and the table
    P, G = np.exp(M.lnP), np.exp(M.lnG)
    Go = G + res_w
    ns_f = np.interp(M.f, nu, ns)
    x_f = ns_f - np.floor(ns_f)
    l = M.l.copy()
    seed = M.kind == M.SEED
    detected = dlnl >= np.where(seed, dlnl_detect_seed, dlnl_detect)
    g0_med = float(np.median(G[seed & (l == 0) & detected])) if np.any(seed & (l == 0) & detected) else np.nan
    broad = G > max(L3_WIDTH * (g0_med if np.isfinite(g0_med) else GAMMA0_DEFAULT), 2.0 * res)
    f_l2 = np.full(n_grp, np.nan)
    for k in np.flatnonzero(seed & (l == 2)):
        f_l2[M.grp[k]] = M.f[k]
    pk = ~seed
    in_l3 = (x_f > L3_REGION[0]) & (x_f < L3_REGION[1])
    is_l3 = np.zeros(len(M), bool)
    p0_med = float(np.median(P[seed & (l == 0) & detected])) if np.any(seed & (l == 0) & detected) else np.inf
    faint = P < DWARF_L3_P * p0_med if dwarf else np.ones(len(M), bool)
    for g in range(n_grp):                                    # the strongest broad peak of the l=3 region
        c = np.flatnonzero(pk & in_l3 & broad & faint & (M.grp == g))
        if len(c):
            is_l3[c[np.argmax(P[c])]] = True
    pid = M.pid.copy()
    pid[is_l3] = -1
    near_l2 = pk & (pid < 0) & ~is_l3 & (np.abs(M.f - f_l2[M.grp]) < L2_NEAR * dnu)
    in_l1 = (x_f > L1_REGION_LO) & (x_f < x2 - EDGE)
    l[pk] = np.where(is_l3[pk], 3, np.where(pid[pk] >= 0, 1, np.where(near_l2[pk], 2, np.where(in_l1[pk], 1, -1))))
    l[M.scale == -3] = 3                                     # the l=3 candidates of a seeded star
    n_p = np.where(l == 0, np.round(ns_f), np.where(l == 2, orders[M.grp] - 1.0,
                   np.where(l == 3, np.floor(ns_f) - 1.0, np.floor(ns_f))))
    matched = pid >= 0
    col = lambda name, fill=np.nan: np.where(matched, P_[name].to_numpy()[np.clip(pid, 0, None)], fill) if use_pred \
        else np.full(len(M), fill)
    n_p = np.where(matched, col("n_p"), n_p)

    height = (2.0 / np.pi) * P / Go
    e_height = height * np.sqrt(np.clip(e_lnP ** 2 + (G / Go * e_lnG) ** 2 - 2.0 * G / Go * cov_pg, 0, None))
    e_height = np.where(np.isfinite(e_lnG), e_height, height * e_lnP)
    amp = e_amp = np.full(len(M), np.nan)
    if bkg is not None:
        lev = np.interp(M.f, nu, bkg)
        if nyquist is not None and np.isfinite(nyquist):
            lev = lev / np.sinc(M.f / (2.0 * nyquist)) ** 2
        amp = np.sqrt(P * lev)
        e_amp = 0.5 * amp * e_lnP
    flags = [";".join(n for n, on in (("at_bound", at_bound[k]), ("unresolved", G[k] < res_w),
                                       ("gamma_max", g_max[k])) if on) for k in range(len(M))]
    modes = pd.DataFrame(dict(
        star=star, l=l, m=col("m"), n_p=n_p, n_g=col("n_g"),
        id=np.where(seed & matched, "cross", np.where(seed, "p", np.where(matched, "asymp", "peak"))),
        fc=M.f, e_fc=e_f, gamma=G, e_gamma=G * e_lnG, height=height, e_height=e_height,
        power=P, e_power=P * e_lnP, amp=amp, e_amp=e_amp, zeta=col("zeta"), nu_pred=col("nu"),
        blend=col("blend"), dlnL=dlnl, dlnL_sep=d_sep, detected=detected, z=M.z, scale=M.scale, order=orders[M.grp],
        base=np.exp(base[M.grp]), flag=flags, mult=pd.array([pd.NA] * len(M), dtype="Int64")), columns=MODE_COLS)
    order_ = np.argsort(M.f)
    modes = modes.iloc[order_].reset_index(drop=True)
    for c in ("m", "n_p", "n_g", "blend"):
        modes[c] = modes[c].astype("Int64")

    det = modes["detected"].to_numpy()
    cnt = lambda q: int(np.sum(q))
    ml = modes["l"].to_numpy()
    idm = (modes["id"] == "asymp").to_numpy()
    flat = np.sum(np.log(np.ones(n_ok)) + s[in_grp])
    full = np.sum(np.log(m_full[in_grp]) + s[in_grp] / m_full[in_grp])
    summary = dict(
        star=star, numax=numax, dnu=dnu, eps=rad["eps"], d02=d02, n_orders=n_grp, n_modes=len(modes),
        n_detected=cnt(det), n_l0=cnt(ml == 0), n_l0_det=cnt((ml == 0) & det), n_l2=cnt(ml == 2),
        n_l2_det=cnt((ml == 2) & det), n_l3=cnt(ml == 3), n_l3_det=cnt((ml == 3) & det), n_l1=cnt(ml == 1),
        n_l1_det=cnt((ml == 1) & det), n_l1_id=cnt(idm), n_unid=cnt(ml == -1), gamma0=float(g0_med),
        base=float(np.median(np.exp(base))),
        rms_pred=float(np.sqrt(np.mean((modes["fc"] - modes["nu_pred"])[idm & det] ** 2))) if cnt(idm & det) else np.nan,
        dlnL=float(flat - full))
    f = []
    if not use_pred:
        f.append("no_gmodes")
    if summary["n_l0_det"] < 3:
        f.append("few_l0")
    if not 0.8 <= summary["base"] <= 1.25:
        f.append("base_off")
    summary["flag"] = ";".join(f)
    out = dict(summary, modes=modes, nu=nu, snr=s, model=m_full, rad=rad, ns=ns, edges=edges, orders=orders,
               res=res, use_pred=use_pred, pred=P_ if use_pred else None, g_rot=float(rot))
    out["seed_l1"], out["seed_mix"] = seed_l1, seed_mix
    out["l1_from"] = ("pattern" if seed_l1 else "crossings" if seed_mix else "gmodes" if use_pred else "search")
    out.update(n_mult=0, n_rot=0, rot_flag="")              # no multiplets or rotation here (soloist.peakbag fits them)
    return out


def range_from_numax(numax, dnu, k=RANGE_K, n_min=N_DNU, n_max=N_DNU_MAX):
    """Half-window of the mode search in units of Δν from νmax alone: k times the FWHM of the oscillation envelope,
    0.66 νmax^0.88 μHz (Mosser et al. 2012), i.e. νmax ± 1.25 FWHM = ± 2.9 σ of the Gaussian for the default k (the
    envelope width varies with νmax and the window follows it). In units of this FWHM the reference lists reach
    1.4 (LEGACY, Lund et al. 2017), 1.1 (Li et al. 2020) and 0.85 (our own lists) from νmax in the median; k = 1.25
    holds 93% of their modes (89%, 100%, 100%), k = 1.0 83%, k = 1.4 96%. Half-widths: 6.9, 6.3, 6.1 Δν in the median."""
    return float(np.clip(k * 0.66 * numax ** 0.88 / dnu, n_min, n_max))


def mode_range(nu, snr, numax, dnu, n_min=N_DNU, n_max=N_DNU_MAX):
    """(Not used: range_from_numax replaced it; kept for comparison.)
    How far from νmax modes can be seen, in units of Δν (the half-window n_dnu of fit_modes). The S/B spectrum is
    smoothed over 0.02 Δν; an order (a stretch of Δν centred k Δν from νmax) has modes when the highest point of the
    smoothed spectrum in it stands max(RANGE_MIN, RANGE_SIG σ) above its median there, σ the noise of the smoothed
    spectrum (a contrast inside the order: the level of the S/B of a dwarf is not flat). Going outwards on each side, the range
    ends before two orders in a row without modes. Returns the larger side + 0.5, between n_min and n_max.
    (A fixed νmax ± 4.5 Δν holds 74% of the reference modes; the LEGACY lists reach ± 7-8 Δν.)"""
    nu, snr = np.asarray(nu, float), np.asarray(snr, float)
    ok = np.isfinite(snr) & (nu > numax - (n_max + 1.0) * dnu) & (nu < numax + (n_max + 1.0) * dnu)
    x, y = nu[ok], snr[ok]
    if len(x) < 100:
        return float(n_min)
    k = max(int(0.02 * dnu / np.median(np.diff(x))), 1)
    sm = np.convolve(y, np.ones(k) / k, mode="same")
    thr = max(RANGE_MIN, RANGE_SIG / np.sqrt(k))
    far = 0
    for sign in (-1.0, 1.0):
        miss, last = 0, 0
        for j in range(1, int(n_max) + 1):
            w = (x > numax + sign * (j - 0.5) * dnu) & (x < numax + sign * (j + 0.5) * dnu)
            if w.sum() > k and sm[w].max() - np.median(sm[w]) > thr:
                last, miss = j, 0
            else:
                miss += 1
                if miss >= 2:
                    break
        far = max(far, last)
    return float(np.clip(far + 0.5, n_min, n_max))


def m0_table(modes, multiplets):
    """The mode table with one row per mode: every rotational multiplet as a single l=1 row at its m = 0 frequency
    (ν0, width and total power of the multiplet table; `detected` if any component is; flag m0), the rows of its
    m = -1, 0, +1 components dropped, and with them the unidentified l=1 peaks that sit inside the multiplet
    (within the splitting plus a linewidth of ν0: the same mode found once more by the search).
    (The identification works with the m = 0 frequencies only.)"""
    md = modes.copy()
    if multiplets is None or len(multiplets) == 0 or not md["mult"].notna().any():
        return md
    mu = multiplets.set_index("mult") if "mult" in multiplets.columns else multiplets
    keep = md["mult"].isna().to_numpy().copy()
    rows = []
    for i, comp in md[~keep].groupby(md.loc[~keep, "mult"].astype(int)):
        if i not in mu.index:
            continue
        m_ = mu.loc[i]
        row = comp.iloc[int(np.argmin(comp["m"].fillna(9).abs().to_numpy()))].copy()
        row["m"], row["fc"], row["e_fc"] = 0, m_["nu0"], m_["e_nu0"]
        row["gamma"], row["e_gamma"], row["power"], row["e_power"] = m_["gamma"], m_["e_gamma"], m_["power"], m_["e_power"]
        row["amp"], row["e_amp"] = m_.get("amp", np.nan), m_.get("e_amp", np.nan)
        row["detected"], row["flag"] = bool(comp["detected"].astype(bool).any()), "m0"
        rows.append(row)
        span = abs(float(m_["split"])) + float(m_["gamma"]) if np.isfinite(m_["split"]) else float(m_["gamma"])
        keep &= ~((md["id"] == "peak") & (md["l"] == 1) & (np.abs(md["fc"] - m_["nu0"]) < span)).to_numpy()
    out = pd.concat([md[keep], pd.DataFrame(rows)], ignore_index=True) if rows else md[keep]
    return out.sort_values("fc").reset_index(drop=True)
