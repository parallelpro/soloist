"""Significance of a mode (lnK) and what the model leaves unexplained (residual peaks)."""
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import gamma as gamma_dist

import numpy as np
import pandas as pd

from .constants import (GRID_COLS, BASE, BOX_L3, CORE_GAIN, CORE_N, CORE_SPAN, DWARF_DNU, G_MIN_BINS, H_FLOOR, H_MAX, H_MIN, H_SCAN, L02_WIN, L3_GAIN, L3_GAIN_RG, L3_PMAX, L3_RANGE, L3_RANGE_RG, L3_VIS, L3_VIS_START, L3_ZETA, LNK_DETECT, MODE_COLS, N_RESID_FLAG, N_RK, N_SEED_ALL, P1_GMAX, RESCAN_GAIN, ROT_COLS, ROT_MAX, SEED_GAIN, STAR_COLS, V1_TYPICAL)  # noqa: F401


def _excess_peaks(ratio, z_extra):
    """Number of separate excess peaks of a spectrum / model ratio, and the largest significance above the level."""
    N = len(ratio)
    hit, zmax = np.zeros(N, bool), 0.0
    for n in (1, 3, 9, 27):
        if N < 4 * n:
            continue
        r = np.convolve(ratio, np.ones(n) / n, mode="same")
        z = -gamma_dist.logsf(r * n, n)
        lev = np.log(N / n) + z_extra
        hit |= z > lev
        zmax = max(zmax, float(np.max(z - lev)))
    k = np.flatnonzero(hit)
    n_peaks = int(np.sum(np.diff(k) > 27) + 1) if len(k) else 0
    return n_peaks, zmax


def lnk(F, j, m_full, h_max, n_h=14, n_g=5, max_shift=60):
    """ln evidence ratio of mode j (uniform in its box, log-uniform in height between H_MIN and h_max and in linewidth), the
    gain in ln L of the fitted mode, and the 95% upper limit of its height. For a linewidth of many bins the
    spectrum is taken in blocks of Γ' / 6 (the χ² likelihood of a block with a constant model needs only its mean)."""
    k = F.k
    box, f0, l = k["box"][j], k["f0"][j], int(k["l"][j])
    res = F.res
    offs, es = F.comp(j)
    reach = float(np.abs(offs).max())
    lG = np.linspace(np.log(k["g_lo"][j]), np.log(k["g_hi"][j]), n_g)
    half = box + reach + 8.0 * (np.exp(lG[-1]) + res)
    I0, I1 = np.searchsorted(F.nu, [f0 - half, f0 + half])
    w = F.window(j)
    a, b = max(w.start, I0), min(w.stop, I1)
    own = np.zeros(I1 - I0)
    own[a - I0:b - I0] = F.profile(j, F.nu[a:b])
    r_all = np.maximum(m_full[I0:I1] - own, 1e-3)
    s_all, nu_all = F.s[I0:I1], F.nu[I0:I1]
    dlnl = float(np.sum(np.log(r_all) + s_all / r_all) - np.sum(np.log(r_all + own) + s_all / (r_all + own)))
    H = np.r_[0.0, np.geomspace(H_MIN, h_max, n_h)]
    emax = es.max()
    per_g = np.empty((n_g, len(H)))
    for a_, lg in enumerate(lG):
        Gp = np.exp(lg) + res
        hw = box + reach + 8.0 * Gp
        i0, i1 = np.searchsorted(nu_all, [f0 - hw, f0 + hw])
        d = max(int(Gp / (6.0 * res)), 1)
        n = ((i1 - i0) // d) * d
        if n < d:
            per_g[a_] = 0.0
            continue
        blk = lambda v: v[i0:i0 + n].reshape(-1, d).mean(1)
        nu, s, r = blk(nu_all), blk(s_all), blk(r_all)
        step = max(res, 0.3 * Gp)
        ns = int(np.clip(2.0 * box / step + 1, 3, max_shift))
        shifts = np.linspace(f0 - box, f0 + box, ns)
        T = np.zeros((ns, len(nu)))
        for off, e in zip(offs, es):
            if e > 0:
                x = 2.0 * (nu[None, :] - shifts[:, None] - off) / Gp
                T += (e / emax) / (1.0 + x * x)                # the strongest component has height H
        base = np.sum(np.log(r) + s / r)
        gain = np.empty((ns, len(H)))
        for c_, h in enumerate(H):
            mm = r[None, :] + h * T
            gain[:, c_] = d * (base - np.sum(np.log(mm) + s[None, :] / mm, axis=1))
        per_g[a_] = logsumexp(gain, axis=0) - np.log(ns)       # uniform in the box
    lh = logsumexp(per_g, axis=0) - np.log(n_g)                # log-uniform in linewidth
    lnK = float(logsumexp(lh[1:]) - np.log(n_h))               # log-uniform in height between H_MIN and h_max
    # the model without the mode may raise the baseline of its order instead (a broad weak mode and the baseline
    # trade off: on noise the fitted baseline lies below 1 and every mode of the order would look significant)
    g = int(k["grp"][j])
    sl = slice(F.ie[g], F.ie[g + 1])
    a2, b2 = max(w.start, sl.start), min(w.stop, sl.stop)
    rg, sg = m_full[sl].copy(), F.s[sl]
    if b2 > a2:
        rg[a2 - sl.start:b2 - sl.start] -= F.profile(j, F.nu[a2:b2])
    rg = np.maximum(rg, 1e-3)
    b0 = float(np.exp(F.base[g]))
    cost = lambda d: float(np.sum(np.log(rg + d) + sg / (rg + d)))
    o = minimize_scalar(cost, bounds=(min(BASE[F.dwarf][0] - b0, 0.0), max(BASE[F.dwarf][1] - b0, 0.0)), method="bounded",
                        options=dict(xatol=2e-3))
    d_base = max(cost(0.0) - float(o.fun), 0.0)
    lnK, dlnl = lnK - d_base, dlnl - d_base
    wh = np.gradient(H)                                        # the upper limit: uniform in height (trapezoid weights)
    ph = np.exp(lh - lh.max()) * wh
    h_up = float(np.interp(0.95, np.cumsum(ph) / np.sum(ph), H))
    return lnK, dlnl, h_up
