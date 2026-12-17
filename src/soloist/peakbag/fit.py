"""The procedure for one star (fit_star) and its tables."""
import copy
import os
import time

import numpy as np
import pandas as pd

from .constants import (GRID_COLS, BASE, BOX_L3, CORE_GAIN, CORE_N, CORE_SPAN, DWARF_DNU, G_MIN_BINS, H_FLOOR, H_MAX, H_MIN, H_SCAN, L02_WIN, L3_GAIN, L3_GAIN_RG, L3_PMAX, L3_RANGE, L3_RANGE_RG, L3_VIS, L3_VIS_START, L3_ZETA, LNK_DETECT, MODE_COLS, N_RESID_FLAG, N_RK, N_SEED_ALL, P1_GMAX, RESCAN_GAIN, ROT_COLS, ROT_MAX, SEED_GAIN, STAR_COLS, V1_TYPICAL)  # noqa: F401
from ..modeid import make_list as build_list   # the list is the identification's (soloist.modeid)
from .l3 import l3_add, l3_scan
from .model import Fit, vis
from .rotation import rotation_grid
from .significance import _excess_peaks, lnk


def components(modes, incl, min_share=0.02, unresolved=0.016):
    """A mode table written out in rotational components, one row per peak of the spectrum (for comparisons with
    lists that give every peak): ν + m δν + asym / 2 (l=1, m = ±1; asym = ν(+1) + ν(-1) - 2 ν(0)) or ν + m δν, for every m
    whose share of the height at the inclination `incl` [deg] is above min_share, with amplitude × sqrt(share) and
    a column m. A multiplet whose splitting is below its linewidth or `unresolved` [μHz; two bins of a 4-year
    spectrum] is one peak and stays one row with its whole amplitude (m = 0)."""
    c = np.cos(np.radians(incl)) ** 2 if np.isfinite(incl) else 1.0
    rows = []
    for q in modes.to_dict("records"):
        l, sp = int(q["l"]), q.get("split", np.nan)
        g = q["gamma"] if np.isfinite(q["gamma"]) else 0.0
        if l == 0 or not np.isfinite(sp) or sp <= max(g, unresolved):
            rows.append(dict(q, m=0.0))
            continue
        asym = q.get("asym", 0.0)
        asym = asym if np.isfinite(asym) else 0.0
        for mm, e in zip(*vis(l, c)):
            if e > min_share:
                rows.append(dict(q, m=mm, fc=q["fc"] + mm * sp + (0.5 * asym if mm else 0.0),
                                 amp=q["amp"] * np.sqrt(e) if np.isfinite(q["amp"]) else np.nan,
                                 power=q["power"] * e if np.isfinite(q["power"]) else np.nan,
                                 e_power=q["e_power"] * e if np.isfinite(q["e_power"]) else np.nan))
    d = pd.DataFrame(rows, columns=list(modes.columns) + ["m"]) if rows else modes.assign(m=np.nan)
    d = d.sort_values("fc").reset_index(drop=True)
    d["gamma"] = d["gamma"].fillna(0.0)
    return d


def fit_star(nu, snr, numax, dnu, job, n_dnu, bkg=None, nyquist=np.nan, free_splittings=False, smooth=None):
    """Peakbag one star from its list. Returns dict(modes=DataFrame, row=dict, list=DataFrame, F=Fit, model=array,
    rot_post=the posterior of the rotation grid with its likelihood grid, or None).
    free_splittings: also fit every detected, resolved l=1 multiplet with its own splitting (columns split_free, e_split_free): a
    test of the two-rate law, which the fit itself follows exactly.
    smooth (off by default; None: on when the environment has SOLOIST_PEAKBAG_SMOOTH=1): the power and the linewidth
    of the modes follow functions of frequency (a Gaussian envelope, of the amplitude² when `bkg` is given, with
    Gaussian priors on the visibilities; a power law), each mode Gaussian around them in
    ln, mixed l=1 modes scaled by 1 - ζ and every component of a mixed multiplet by its own ζ; the row then also
    carries LAW_COLS. A string (or SOLOIST_PEAKBAG_SMOOTH=<string>) switches the parts one by one, for tests:
    "laws+comp" is what True means; "dip" adds a dip to the linewidth (Δν > 25 μHz), "window" replaces the Lorentzian
    of width Γ + res by the exact profile of a mode observed for 1 / res (about 2.4 times the time)."""
    t0 = time.time()
    if smooth is None:
        smooth = os.environ.get("SOLOIST_PEAKBAG_SMOOTH", "0")
        smooth = False if smooth in ("", "0") else True if smooth == "1" else smooth
    parts = set(smooth.split("+")) if isinstance(smooth, str) else {"laws", "comp"}     # a string: single parts (tests)
    star = job["star"]
    L, route, flags, rot0, zg, dnu = build_list(job, dnu, numax, n_dnu, nu, snr)
    dwarf = route.startswith("crossings")                      # the list of soloist.crossings: broad modes on a smooth
    #                                                            ridge (every such star has Δν > 25 μHz); else a giant
    res = float(nu[1] - nu[0])
    f0s = np.sort(L.loc[L["l"] == 0, "nu"].to_numpy())
    d02 = job["d02"]
    cut = np.r_[f0s[0] - dnu, f0s, f0s[-1] + dnu] - 1.6 * d02  # orders: from below an l=2 mode to below the next
    edges = cut[(cut > nu[1]) & (cut < nu[-2])]
    keep = (nu >= edges[0]) & (nu <= edges[-1])
    F = Fit(nu, snr, numax, dnu, edges, dwarf)
    F.zg = zg
    if smooth and bkg is not None:                             # --smooth: the law of the power is that of the amplitude²
        lev = np.asarray(bkg, float)
        if np.isfinite(nyquist) and nyquist > 0:
            lev = lev / np.sinc(nu / (2.0 * nyquist)) ** 2
        ok = np.isfinite(lev) & (lev > 0)
        if ok.sum() > 1:
            F.lnb = (nu[ok], np.log(lev[ok]))
    g_lo = max(G_MIN_BINS * res, 0.002 * dnu if dwarf else 0.0)
    g0_hi, g2_hi = (0.12 * dnu, 0.15 * dnu) if dwarf else (max(min(0.6, 0.12 * dnu), 4 * res), max(min(1.0, 0.2 * dnu), 6 * res))
    g_init = 0.015 * dnu if dwarf else min(0.15, 0.7 * g0_hi)
    F._m = np.ones_like(nu)
    for _, r in L[L["l"].isin([0, 2])].iterrows():
        F.add(id_=r["id"], l=int(r["l"]), f0=r["nu"], box=r["box"], lnP=0.0, lnG=np.log(g_init), g_lo=g_lo,
              g_hi=g0_hi if r["l"] == 0 else g2_hi, zeta=0.0, n_p=r["n_p"])
        j = len(F) - 1
        h = F.start_on_excess(j, g_init)
        F.k["lnP"][j] = np.log(0.5 * np.pi * h * (g_init + res))
    w02 = np.zeros(len(nu))                                    # first pass: l=0 and l=2 on their own stretch of the
    for v in f0s:                                              # order, baseline 1 (the l=1 modes are not in yet)
        w02[(nu > v - d02 - L02_WIN * dnu) & (nu < v + L02_WIN * dnu)] = 1.0
    F.fit_all(1, fit_b=False, wt=w02, maxiter=200)
    is0 = F.k["l"] == 0
    gamma0 = float(np.median(np.exp(F.k["lnG"][is0])))
    h0 = 2.0 * np.exp(F.k["lnP"][is0]) / (np.pi * (np.exp(F.k["lnG"][is0]) + res))      # heights of the radial modes
    h0_med = float(np.median(h0))
    o0 = np.argsort(F.k["f"][is0])
    f0_fit, h0_fit = F.k["f"][is0][o0].copy(), h0[o0].copy()
    H0 = lambda f: np.interp(f, f0_fit, h0_fit)
    d03, gain3 = np.nan, 0.0
    if smooth:                                                 # the laws of power and linewidth, from the radial pass
        F.start_laws()
        F.sm.update(laws="laws" in parts, comp="comp" in parts, window="window" in parts)
        if "dip" in parts and dwarf:                           # the linewidth with a dip (a part for tests)
            F.sm["dip"] = [0.0, numax, 0.4]
        F.fit_laws(robust=True)
    # ---- l=1 seeds
    L1 = L[L["l"] == 1].reset_index(drop=True)
    n_listed = len(L1)
    if len(L1) > N_SEED_ALL:                                   # dense list: the modes that could be seen
        G1 = gamma0 * (1.0 - L1["zeta"].to_numpy())
        x = (np.arange(-60, 61) * res)[None, :]
        h = (V1_TYPICAL * H0(L1["nu"].to_numpy()) * G1 / (G1 + res))[:, None] / (1.0 + 4.0 * x ** 2 / (G1 + res)[:, None] ** 2)
        h = h / np.interp(L1["nu"].to_numpy(), nu, F.model())[:, None]      # against the l=0 / l=2 profiles it lies in
        L1 = L1[np.sum(h - np.log1p(h), axis=1) >= SEED_GAIN].reset_index(drop=True)
        flags.append("l1_selected")
    # ---- rotation start: the identification's values for a giant, a small grid otherwise
    if np.isfinite(rot0[0]) and np.isfinite(rot0[1]):
        F.c, F.core, F.env = float(np.cos(np.radians(rot0[0])) ** 2), float(rot0[1]), 0.0
        starts = [[F.c, F.core, 0.0], [F.c, F.core, 0.3 * F.core]]
    else:
        F.c, F.core, F.env = 0.4, 0.0, 0.0                     # single Lorentzians until the rotation step
        starts = None
    m_now = F.model()
    for _, r in L1.sort_values("zeta").iterrows():             # the most p-like first: each takes its peaks in turn
        p_like = r["id"] == "p"
        g1 = float(np.clip(gamma0 * (1.0 - r["zeta"]), 2.0 * g_lo, 0.7 * g2_hi))
        ghi = g2_hi if (dwarf or p_like) else max(3.0 * gamma0 * (1.0 - r["zeta"]) + 2 * res, 4 * res)
        if p_like:
            g1, ghi = 0.04 * dnu, P1_GMAX * dnu
        F.add(id_=r["id"], l=1, f0=r["nu"], box=max(r["box"], 1.5 * res), lnP=0.0, lnG=np.log(g1), g_lo=g_lo, g_hi=ghi,
              zeta=r["zeta"], n_p=r["n_p"], n_g=r["n_g"])
        j = len(F) - 1
        F.place(j, m_now, width=g1)                            # the whole multiplet, not its strongest peak
        w = F.window(j)
        m_now[w] += F.profile(j, nu[w])
    mixed = bool(np.any(F.k["zeta"][F.k["l"] == 1] > 0.05))
    if smooth:
        F.sm["mixed"] = mixed
        F.fit_laws(robust=True)                                # with the l=1 seeds where they were placed
    F.fit_all(2)
    # ---- rotation. grid: p-mode l=1 (Δν > 25 μHz, no mixed mode): soloist.peakbag.rotgrid, on the singlet fit;
    #      turns: mixed l=1 modes (the multiplets of g-dominated modes are resolved): modes and rotation in turn;
    #      none: no l=1 solution (p_like), no l=1 modes (suppressed, l1_low_snr): the splitting cannot be told from
    #      the linewidth of a few broad modes
    post = None
    rot_mode = "grid" if dwarf and not mixed and np.any(F.k["l"] == 1) else "turns" if mixed else "none"
    if rot_mode == "grid":
        F.core = F.env = 0.0
        post = rotation_grid(F, star)
        if post is None:
            rot_mode = "none"
        else:
            if smooth:
                F.sm["rot_in"] = True
            F.fit_all(1)
    if rot_mode == "turns":
        if smooth:
            F.sm["rot_in"] = True
        if starts is not None:                                 # a giant: the splitting of the identification, checked
            keep_k, keep_b, keep_r, nll_old = {a: v.copy() for a, v in F.k.items()}, F.base.copy(), (F.c, F.core, F.env), F.nll()
            keep_sm = copy.deepcopy(F.sm)
            if F.scan_core():
                F.fit_all(2)
                if F.nll() > nll_old - CORE_GAIN:              # the whole fit is not better there: back to the start
                    F.k, F.base, (F.c, F.core, F.env) = keep_k, keep_b, keep_r
                    F.sm = keep_sm
                else:
                    starts = [[F.c, F.core, 0.0], [F.c, F.core, 0.3 * F.core]]
        if starts is None:
            base = [max(0.3 * gamma0, 2 * res), max(0.8 * gamma0, 4 * res), max(2.0 * gamma0, 8 * res)]
            starts = [[c_, s_, s_] for c_ in (0.15, 0.5, 0.85) for s_ in base]
        for _ in range(2):
            F.fit_rotation(mixed, starts)
            starts = [[F.c, F.core, F.env]]
            F.fit_all(1)
        moved = F.rescan()                                     # multiplets that sit better elsewhere in their box
        if moved:
            F.fit_all(1, groups=moved)
            F.fit_rotation(mixed, starts)
            F.fit_all(1)
    if rot_mode == "none":
        F.core = F.env = 0.0
        F.refresh()
    is0 = F.k["l"] == 0
    # ---- l=3, after l=0, 1, 2 (not part of their peakbagging; δν03 one number per star from the
    #      spectrum collapsed over the orders, the modes single Lorentzians). The collapse = the gain in ln L of one
    #      template per order (widths and, times one visibility, powers of the radial modes) against the offset.
    if dwarf:                                                  # against the fitted model: what is left over
        sc, rad3 = l3_scan(F, d02)
        if sc:
            best = max(sc, key=lambda q: q[0])
            gain3 = float(best[0])
            if gain3 >= L3_GAIN:
                d03 = best[1] * d02
                l3_add(F, best, rad3, g_lo)
                F.fit_all(1)
    else:
        # a giant: the l=3 mode lies among g-dominated l=1 modes, whose seeds have taken part of its power in narrow
        # peaks, so nothing is left over. The offset is looked for with those seeds out of the model (a maximum
        # inside the range: towards its lower end the p-dominated l=1 modes gain for any template); the ridge is
        # then fitted together with the l=1 seeds, and kept if the fit loses L3_GAIN_RG without it
        l1 = np.flatnonzero(F.k["l"] == 1)
        forest = set(l1[F.k["zeta"][l1] > L3_ZETA].tolist())
        sc, rad3 = l3_scan(F, d02, m=F.model(skip=forest), rng=L3_RANGE_RG)
        gains = [q[0] for q in sc]
        tops = [i for i in range(1, len(sc) - 1) if gains[i] > gains[i - 1] and gains[i] >= gains[i + 1]]
        if tops:
            best = sc[max(tops, key=lambda i: gains[i])]
            keep_k, keep_b, keep_ids = {a: v.copy() for a, v in F.k.items()}, F.base.copy(), list(F.ids)
            keep_sm = copy.deepcopy(F.sm)
            l3_add(F, (best[0], best[1], min(best[2], L3_VIS_START), best[3]), rad3, g_lo)
            F.fit_all(1)
            is3 = np.flatnonzero(F.k["l"] == 3)
            m_with, m_wo = F.model(), F.model(skip=set(is3.tolist()))
            gain3 = float(np.sum(np.log(m_wo) + snr / m_wo) - np.sum(np.log(m_with) + snr / m_with))
            if gain3 >= L3_GAIN_RG:
                d03 = best[1] * d02
            else:
                F.k, F.base, F.ids = keep_k, keep_b, keep_ids
                F.sm = keep_sm
                F.refresh()
    # ---- significance
    m_full = F.model()
    is0 = F.k["l"] == 0
    h0 = 2.0 * np.exp(F.k["lnP"][is0]) / (np.pi * (np.exp(F.k["lnG"][is0]) + res))
    h_max = H_MAX * max(float(np.median(h0)), H_FLOOR)
    K = len(F)
    lnK, dlnl, h_up = np.zeros(K), np.zeros(K), np.zeros(K)
    for j in range(K):
        lnK[j], dlnl[j], h_up[j] = lnk(F, j, m_full, h_max)
    det = lnK >= LNK_DETECT
    c_fit = (F.c, F.core, F.env)
    # ---- errors: Fisher matrix per order
    e_f, e_lnP, e_lnG = np.full(K, np.nan), np.full(K, np.nan), np.full(K, np.nan)
    k = F.k
    blocks = []
    for g in range(F.n_grp):
        own = np.flatnonzero(k["grp"] == g)
        sl = slice(F.ie[g], F.ie[g + 1])
        if not len(own) or sl.stop - sl.start < 10:
            continue
        D = [np.full(sl.stop - sl.start, np.exp(F.base[g]))]
        free = [True]
        for j in own:
            _, df, dP, dG = F.profile(j, nu[sl], grad=True)
            D += [df, dP, dG]
            free += [abs(k["f"][j] - k["f0"][j]) < 0.98 * k["box"][j], True,
                     np.log(k["g_lo"][j]) + 1e-3 < k["lnG"][j] < np.log(k["g_hi"][j]) - 1e-3]
        D, free = np.array(D), np.array(free)
        Fm = (D[free] / m_full[sl] ** 2) @ D[free].T
        if F.sm is not None and F.sm["laws"]:                  # --smooth: the priors of ln P and ln Γ
            _, _, wP, wG = F.law(own)
            pr = np.zeros(len(free))
            pr[2::3], pr[3::3] = wP, wG
            Fm = Fm + np.diag(pr[free])
        blocks.append((sl, D[free], Fm))
        try:
            cov = np.diag(np.linalg.pinv(Fm))
        except np.linalg.LinAlgError:
            continue
        e = np.full(len(free), np.nan)
        e[free] = np.sqrt(np.maximum(cov, 0.0))
        e_f[own], e_lnP[own], e_lnG[own] = e[1::3], e[2::3], e[3::3]
    # star-level errors. turns: the Fisher matrix of (cos² i, δν_core, δν_env) with the modes of every order
    # marginalised (Schur complement of the per-order blocks): the rotation and the mode frequencies are correlated,
    # and errors at fixed modes are too small. grid: half the 16-84% range of the posterior.
    cov = np.full((3, 3), np.nan)
    incl = float(np.degrees(np.arccos(np.sqrt(np.clip(F.c, 0, 1))))) if rot_mode != "none" else np.nan
    e_incl = np.nan
    if rot_mode == "turns":
        v0 = np.array([float(np.clip(F.c, 1e-4, 1 - 1e-4)), F.core, F.env])
        hs = np.array([0.01, max(0.01 * max(F.core, 0.05), 1e-3), max(0.01 * max(F.env, 0.05), 1e-3)])

        def model_at(v):
            F.c, F.core, F.env = float(np.clip(v[0], 1e-6, 1 - 1e-6)), max(v[1], 0.0), max(v[2], 0.0)
            F.refresh()
            return F.model()

        dS = []
        for a in range(3):
            e = np.zeros(3)
            e[a] = hs[a]
            up, dn = v0 + e, v0 - e
            dn[a] = max(dn[a], 0.0)                            # one-sided at a bound (δν_env is often 0)
            dS.append((model_at(up) - model_at(dn)) / (up[a] - dn[a]))
        model_at(v0)
        F.c, F.core, F.env = c_fit
        F.refresh()
        A = np.zeros((3, 3))
        for sl, Dg, Fm in blocks:
            S = np.array([d[sl] for d in dS])
            w = 1.0 / m_full[sl] ** 2
            B = (S * w) @ Dg.T
            A += (S * w) @ S.T - B @ np.linalg.pinv(Fm) @ B.T
        try:
            ci = np.linalg.inv(A)
            if np.all(np.diag(ci) > 0):
                cov = ci
        except np.linalg.LinAlgError:
            pass
        with np.errstate(divide="ignore", invalid="ignore"):
            e_incl = float(np.degrees(np.sqrt(cov[0, 0]) / (2.0 * np.sqrt(max(F.c * (1 - F.c), 1e-4)))))
    elif post is not None:
        cov[1:, 1:] = (0.5 * (post["split_p_hi"] - post["split_p_lo"])) ** 2
        e_incl = 0.5 * (post["incl_p_hi"] - post["incl_p_lo"])
    # ---- residual
    z_extra = 30.0 if dwarf else 3.0
    n_resid, z_resid = _excess_peaks((snr / m_full)[keep], z_extra)
    if n_resid >= N_RESID_FLAG:
        flags.append("unmodelled")
    # ---- table
    P, G = np.exp(k["lnP"]), np.exp(k["lnG"])
    if F.sm is not None:                                       # --smooth: the power of all components (each with its own ζ)
        P = P * np.array([float(F.comp(j)[1].sum()) if k["l"][j] == 1 else 1.0 for j in range(K)])
    # ---- optional test of the splitting law: each detected l=1 multiplet whose components are resolved gets its
    #      own splitting (the offsets of its m = ±1 components scaled by one factor), everything else held
    s_free, e_s_free = np.full(K, np.nan), np.full(K, np.nan)
    if free_splittings and rot_mode != "none":
        from scipy.optimize import minimize_scalar
        for j in np.flatnonzero((k["l"] == 1) & det):
            sp = abs(F.split(j))
            if not sp > max(G[j], 2.0 * res):
                continue
            w = F.window(j)
            r_, s_ = np.maximum(m_full[w] - F.profile(j, nu[w]), 1e-3), snr[w]
            om, op = float(k["om"][j]), float(k["op"][j])

            def cost(a):
                k["om"][j], k["op"][j] = a * om, a * op
                y = r_ + F.profile(j, nu[w])
                return float(np.sum(np.log(y) + s_ / y))

            o = minimize_scalar(cost, bounds=(0.6, 1.4), method="bounded", options=dict(xatol=1e-4))
            a, h = float(o.x), 0.01
            curv = (cost(a + h) - 2.0 * cost(a) + cost(a - h)) / h ** 2
            k["om"][j], k["op"][j] = om, op
            s_free[j], e_s_free[j] = a * sp, sp / np.sqrt(curv) if curv > 0 else np.nan
    height = 2.0 * P / (np.pi * (G + res))
    split = np.array([F.split(j) for j in range(K)])
    z = k["zeta"]
    with np.errstate(invalid="ignore"):
        e_split = np.sqrt(np.where(k["l"] == 1, z ** 2 * cov[1, 1] + (1 - z) ** 2 * cov[2, 2] + 2 * z * (1 - z) * cov[1, 2], cov[2, 2]))
    amp = np.full(K, np.nan)
    if bkg is not None:
        lev = np.interp(k["f"], nu, bkg)
        if np.isfinite(nyquist) and nyquist > 0:
            lev = lev / np.sinc(k["f"] / (2.0 * nyquist)) ** 2
        amp = np.sqrt(P * lev)
    mflag = np.array(["" if d else "not_detected" for d in det], dtype=object)
    at_edge = np.abs(k["f"] - k["f0"]) > 0.98 * k["box"]
    mflag[at_edge & det] = "at_bound"
    modes = pd.DataFrame(dict(
        star=star, l=k["l"], n_p=k["n_p"], n_g=k["n_g"], id=F.ids, fc=np.where(det, k["f"], k["f0"]), e_fc=np.where(det, e_f, np.nan),
        split=np.where(np.isin(k["l"], (1, 2)) & (rot_mode != "none"), split, np.nan),
        e_split=np.where(np.isin(k["l"], (1, 2)) & (rot_mode != "none"), e_split, np.nan),
        asym=np.where(k["l"] == 1, k["op"] + k["om"], np.nan), split_free=s_free, e_split_free=e_s_free, gamma=np.where(det, G, np.nan),
        e_gamma=np.where(det, G * e_lnG, np.nan), height=np.where(det, height, np.nan), power=np.where(det, P, np.nan),
        e_power=np.where(det, P * e_lnP, np.nan), amp=np.where(det, amp, np.nan), zeta=np.where(k["l"] == 1, z, np.nan),
        nu_list=k["f0"], box=k["box"], dlnL=dlnl, lnK=lnK, detected=det, h_up=np.where(det, np.nan, h_up), order=k["grp"],
        flag=mflag))[MODE_COLS].sort_values("fc").reset_index(drop=True)
    cnt = lambda l, d=None: int(np.sum((k["l"] == l) & (det if d else True)))
    rot = dict({c: np.nan for c in ROT_COLS}, rot_flag="")
    if rot_mode == "grid":                                     # posterior medians and 16-84% ranges; the modes sit at
        rot.update(incl=post["incl_p"], incl_lo=post["incl_p_lo"], incl_hi=post["incl_p_hi"], split_env=post["split_p"],     # the most
                   split_env_lo=post["split_p_lo"], split_env_hi=post["split_p_hi"], split_sini=post["split_sini"],       # likely point
                   split_sini_lo=post["split_sini_lo"], split_sini_hi=post["split_sini_hi"], incl_best=incl, split_best=F.env,
                   dlnL_rot=post["dlnL_rot"], rot_flag=post["rot_flag"])
    elif rot_mode == "turns":                                  # fitted values and their marginal errors
        e_c, e_e = float(np.sqrt(cov[1, 1])), float(np.sqrt(cov[2, 2]))
        rot.update(incl=incl, incl_lo=max(incl - e_incl, 0.0), incl_hi=min(incl + e_incl, 90.0), split_core=F.core,
                   split_core_lo=max(F.core - e_c, 0.0), split_core_hi=F.core + e_c, split_env=F.env, split_env_lo=max(F.env - e_e, 0.0),
                   split_env_hi=F.env + e_e, incl_best=incl, split_best=F.env)
    row = dict(star=star, numax=numax, dnu=dnu, route=route, n_modes=K, n_detected=int(det.sum()), n_l0=cnt(0), n_l0_det=cnt(0, 1),
               n_l1=cnt(1), n_l1_det=cnt(1, 1), n_l2=cnt(2), n_l2_det=cnt(2, 1), n_l3=cnt(3), n_l3_det=cnt(3, 1), n_listed_l1=n_listed,
               gamma0=float(np.median(G[k["l"] == 0])), rot=rot_mode, **rot,
               d03=d03, dlnL_l3=gain3, n_resid=n_resid, z_resid=z_resid, time=time.time() - t0, flag=";".join(flags))
    if F.sm is not None:
        row.update(F.law_row(det))
    return dict(modes=modes, row=row, list=L, F=F, model=m_full, keep=keep, rot_post=post)
