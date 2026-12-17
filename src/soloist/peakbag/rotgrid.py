"""Rotation and inclination of a main-sequence star (or a subgiant without mixed modes) from its p modes: the `grid`
rotation of soloist.peakbag, for stars whose l=1 modes are p modes (soloist.peakbag.rotation hands it the fit with
every mode a single Lorentzian).

In that fit every mode of such a star is one Lorentzian, so the l=1 and l=2 linewidths include the rotational
splitting. Here the detected l=0, 1, 2 modes are refitted as multiplets:

    mode (n, l):   ν_m = ν_nl + m δν_s                 m = -l .. l, one splitting δν_s for the star
                   Γ_m = Γ_nl                           one linewidth per order: that of its l=0 mode, taken to
                                                        the l=1 and l=2 modes along the trend of ln Γ with ν of
                                                        the radial modes (Γ depends on frequency, not on l)
                   P_m = P_nl E_lm(i)                   P_nl = total power; E_lm from one inclination i:
                       l=1:  E_0 = cos² i,              E_±1 = sin² i / 2
                       l=2:  E_0 = (3 cos² i - 1)² / 4, E_±1 = (3/2) cos² i sin² i,  E_±2 = (3/8) sin⁴ i
                   (Gizon & Solanki 2003). No asymmetry of the multiplets, no latitudinal or radial differential
                   rotation: δν_s = Ω / 2π averaged over the envelope, so P_rot = 11.574 / δν_s days.

The likelihood is evaluated on a grid of (cos i, δν_s sin i): at each point ν_nl, P_nl, Γ_nl and the baseline of
every order are refitted (L-BFGS-B with analytic gradients, each started from the better of its neighbours'
solutions, and refitted when a neighbour's solution turns out better: the fit of an order has more than one
minimum), first on a coarse grid over δν_s sin i up to P_MAX Δν, then on a finer one over the part within
COARSE_DLNL of the maximum, then zoomed until the likelihood is resolved (at most N_ZOOM times). An l=1 mode starts
at the centroid of the power around it and stays close to it: a multiplet is symmetric about its m = 0 frequency.
The data constrain δν_s sin i and, more weakly, i; the pair (i, δν_s) follows a curved ridge that a Gaussian error
cannot describe, hence the grid. The posterior is the profile likelihood on that grid times the prior: isotropic
orientation (flat in cos i) and flat in δν_s sin i, with δν_s below SPLIT_MAX Δν (flat in δν_s instead would add a
factor 1 / sin i, and a star whose inclination the data do not constrain would come out pole-on with a large
splitting; with this prior it returns the isotropic 60° [33, 81]). Reported are medians and the 16-84% range of i,
δν_s and δν_s sin i (ROT_COLS), the gain over no rotation (dlnL_rot) and the grid itself (r["rot_grid"], written to
<out>/rot/<star>.rot.npz by the command line).

The spectrum is binned for this step (to at most BIN_GAMMA of the narrowest fitted linewidth and BIN_MAX μHz): for
the mean of n χ² bins the log likelihood is n (ln M + S / M), the same expression, and a dwarf's modes are tens to
hundreds of bins wide.

The mode table: the rows of the refitted modes get ν_nl (the m = 0 frequency), the intrinsic Γ_nl and the total
power of the fit at the most likely grid point, with Fisher errors at fixed (i, δν_s), and the flag `rot`. A peak
of the first fit within MERGE Δν of a seeded l=1 or l=2 mode was a resolved component of its multiplet (slow
rotators with narrow lines): it is taken out of the model and of the table. r["modes_free"] keeps the table of the
first fit.

Flags (rot_flag): no_rot (dlnL_rot < DLNL_ROT: the splitting is an upper limit), p_edge (the likelihood still
rises at the largest δν_s sin i searched), few_modes (fewer than MIN_MODES l=1, 2 modes: not fitted).

Cost: 5 s per star (median; up to 25 s for the fastest rotators).

Validation. The numbers of the peakbagging as it runs (Hall et al. 2021, injections) are in the docstring of
soloist.peakbag. Those below were measured with this grid on its own, started from free single-Lorentzian fits
over νmax ± 4.5 Δν (one seeded l=1 mode per order and no other peaks).
    Injection (60 simulated stars, Δν = 100 μHz, isotropic i, δν_s 0.3-3 μHz, Γ 0.8-5 μHz, radial height 4-30 ×
    background, 3 years): rotation detected in 58; the truth is inside the 16-84% range for 62% (i), 62% (δν_s), 59%
    (δν_s sin i) -- the ranges are about 15% too narrow; median error 1.3° in i and 0.015 μHz in δν_s sin i; beyond
    three times the half-range: 3%, 3%, 7%.
    LEGACY stars against Hall et al. (2021): all 64 stars fitted, rotation detected in 47. For the 33 of those with a
    clean p-mode identification and Hall's flag 0: δν_s sin i ours / Hall median 0.990, within 20% for 76%, median
    |difference| 0.12 μHz (errors: ours 0.08, Hall 0.04), 3 of 33 beyond 3 combined σ; i: median |difference| 11°,
    errors ours 10°, Hall 8° (their linewidths follow a smooth function over all orders and their fit covers more
    orders).
    Where it fails: (a) a wrong l=0 / l=2 identification by soloist.pmodes gives a confident wrong answer (KIC
    9098294: 2.09 ± 0.08 against 0.36 μHz, flags d02_bound;h0_lt_h2 there) -- do not use a rotation fit of a star
    with those flags; (b) 10 clean stars are not detected (dlnL_rot < 5) where Hall quotes a value: most are
    consistent upper limits, at their low inclinations (25-40°) or with lines broader than 3 μHz; KIC 9206432
    (Γ = 6 μHz, Hall 1.55 μHz at 34°) is not: we find δν_s sin i < 0.38; (c) KIC 9414417 and 11253226 differ by 2-4
    of their own half-ranges (1.33 against 1.09, 2.14 against 2.55 μHz); (d) a subgiant taken for p_like because
    soloist.pmodes swapped its ridges gets a rotation fit that means nothing (KIC 7668623, 8702606, 10147635). Hall's
    own pole-on solutions with flag 2 (KIC 6603624, 8760414, 8938364: i = 7-9°, periods of 1-2 d) are not reproduced:
    we find no rotation signal there.
    Tied linewidths (one per order) against a free linewidth for every l=1 mode: median |difference| in δν_s sin i
    0.10 instead of 0.14 μHz on the detected stars.
"""
import time

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

from types import SimpleNamespace


def lorentz(nu, f, P, G, res_w):
    """Resolution-broadened Lorentzians, one row per mode: (2 P / π Γ') / (1 + 4 (ν - f)² / Γ'²)."""
    Go = G + res_w
    x = (nu[None, :] - f[:, None]) * (2.0 / Go)[:, None]
    return ((2.0 / np.pi) * P / Go)[:, None] / (1.0 + x * x)


# constants shared with soloist.seedfit (the same values)
pb = SimpleNamespace(RES_FWHM=1.0, GAMMA_MIN=0.05, DWARF_GLO=0.002, DWARF_G=(0.12, 0.15, 0.015), DWARF_BASE=(0.9, 1.4),
                     lorentz=lorentz)

P_MAX = 0.07            # δν_s sin i searched up to this fraction of Δν
SPLIT_MAX = 0.10        # prior: δν_s below this fraction of Δν
N_P_COARSE, U_COARSE = 18, (0.15, 0.5, 0.85)
N_P, N_U = 14, 10       # the fine grid over all cos i, and (again) the zoom on what is within ZOOM_DLNL of its top
COARSE_DLNL = 12.0      # the fine grid covers the δν_s sin i within this of the coarse maximum
ZOOM_DLNL = 8.0
N_ZOOM = 3              # at most this many zooms (until the likelihood covers half the grid both ways)
MERGE = (0.09, 0.06)    # a first-stage peak this close (Δν) to a seeded l=1 / l=2 mode is a component of its multiplet
CEN_WIN = 0.10          # an l=1 mode starts at the centroid of the power within this (Δν) of it, twice over, ...
CEN_BOX = (0.3, 0.005, 4.0)         # ... and may move by this × Γ, this × Δν or this many centroid errors
BIN_GAMMA, BIN_MAX = 0.12, 0.08     # bin width: this fraction of the narrowest linewidth, at most this [μHz]
NU_BOX = (0.5, 0.01)    # a mode may move by this fraction of its first-stage linewidth and at least this × Δν
MIN_MODES = 8           # detected l=1, 2 modes needed
MIN_TREND, TREND_MAX = 4, 1.0       # radial modes needed for the trend of ln Γ with ν; its slope at most this per Δν
DLNL_ROT = 5.0
MAXITER = 40
ROT_COLS = ["incl_p", "incl_p_lo", "incl_p_hi", "split_p", "split_p_lo", "split_p_hi", "split_sini",
            "split_sini_lo", "split_sini_hi", "prot_p", "dlnL_rot", "n_rot", "rot_flag", "rot_time"]


def vis(l, m, c):
    """Height share of component m of a degree-l mode at cos² i = c (sums to 1 over m)."""
    l, m, c = np.asarray(l), np.abs(np.asarray(m)), np.asarray(c, float)
    e1 = np.where(m == 0, c, 0.5 * (1.0 - c))
    e2 = np.where(m == 0, 0.25 * (3.0 * c - 1.0) ** 2, np.where(m == 1, 1.5 * c * (1.0 - c), 0.375 * (1.0 - c) ** 2))
    return np.where(l == 0, 1.0, np.where(l == 1, e1, e2))


class _Block:
    """The l=0, 1, 2 modes of one radial order as multiplets. θ = [ln b, a_k, ln P_k, ln Γ_j] with
    ν_k = c0_k + s0_k a_k (a in [-1, 1]); wj maps a mode to its linewidth parameter."""

    def __init__(self, nu, s, w, rest, lnb, base_bounds, l, f, P, G, s0, lnG_lo, lnG_hi, res_w, trend=None):
        self.nu, self.s, self.w, self.rest, self.res_w = nu, s, float(w), rest, res_w
        self.K = K = len(l)
        self.l = np.asarray(l, int)
        self.c0, self.s0 = np.asarray(f, float), np.asarray(s0, float)
        zero = np.flatnonzero(self.l == 0)
        wj, lnG0, self.gr = np.zeros(K, int), [], np.ones(K)
        for k in np.argsort(self.l, kind="stable"):                  # l=0 first, so that the others can point at them
            if self.l[k] > 0 and len(zero) and (self.l[k] == 2 or trend is not None):
                z = zero[np.argmin(np.abs(self.c0[zero] - self.c0[k]))]
                wj[k] = wj[z]
                if trend is not None:                                # Γ follows the trend of the radial linewidths
                    self.gr[k] = np.exp(trend * (self.c0[k] - self.c0[z]))
            else:
                wj[k] = len(lnG0)
                lnG0.append(np.log(G[k]))
        self.wj, self.J = wj, len(lnG0)
        self.kc = np.concatenate([np.full(2 * li + 1, k) for k, li in enumerate(self.l)]).astype(int)
        self.mc = np.concatenate([np.arange(-li, li + 1) for li in self.l]).astype(float)
        self.lc = self.l[self.kc]
        self.iA, self.iP, self.iG = 1, 1 + K, 1 + 2 * K
        self.theta = np.r_[lnb, np.zeros(K), np.log(P), np.clip(lnG0, lnG_lo, lnG_hi)]
        lb = np.log(base_bounds)
        self.bounds = [(lb[0], lb[1])] + [(-1.0, 1.0)] * K + [(-25.0, 25.0)] * K + [(lnG_lo, lnG_hi)] * self.J

    def unpack(self, th):
        K = self.K
        return (np.exp(th[0]), self.c0 + self.s0 * th[self.iA:self.iA + K], np.exp(th[self.iP:self.iP + K]),
                np.exp(th[self.iG:])[self.wj] * self.gr)

    def parts(self, th, split, c):
        b, nu0, P, G = self.unpack(th)
        k = self.kc
        f = nu0[k] + self.mc * split
        Go = (G + self.res_w)[k]
        x = (self.nu[None, :] - f[:, None]) * (2.0 / Go)[:, None]
        L = 1.0 / (1.0 + x * x)
        ALk = ((2.0 / np.pi) * P[k] / Go)[:, None] * L
        return b, ALk, vis(self.lc, self.mc, c), L, x, Go, G[k]

    def model(self, th, split, c):
        b, ALk, E, *_ = self.parts(th, split, c)
        return self.rest + b + (E[:, None] * ALk).sum(0)

    def nll_grad(self, th, split, c):
        K, k = self.K, self.kc
        b, ALk, E, L, x, Go, Gc = self.parts(th, split, c)
        m = self.rest + b + (E[:, None] * ALk).sum(0)
        val = self.w * np.sum(np.log(m) + self.s / m)
        g = self.w * (m - self.s) / (m * m)
        Ag = ALk * g
        grad = np.empty_like(th)
        grad[0] = b * g.sum()
        grad[self.iA:self.iA + K] = np.bincount(k, E * (Ag * L * x).sum(1) * 4.0 / Go, K) * self.s0
        grad[self.iP:self.iP + K] = np.bincount(k, E * Ag.sum(1), K)
        grad[self.iG:] = np.bincount(self.wj[k], E * (Ag * (1.0 - 2.0 * L)).sum(1) * Gc / Go, self.J)
        return val, grad

    def fit(self, split, c, theta=None, maxiter=MAXITER):
        r = minimize(self.nll_grad, self.theta if theta is None else theta, args=(split, c), jac=True,
                     method="L-BFGS-B", bounds=self.bounds, options=dict(maxiter=maxiter, maxcor=15))
        return float(r.fun), r.x

    def errors(self, th, split, c):
        """Fisher errors of θ at fixed (split, c); nan for parameters on a bound."""
        K, k = self.K, self.kc
        b, ALk, E, L, x, Go, Gc = self.parts(th, split, c)
        AL = E[:, None] * ALk
        m = self.rest + b + AL.sum(0)
        J = np.zeros((len(th), len(self.nu)))
        J[0] = b
        Jf, JG = AL * L * x * (4.0 / Go)[:, None], AL * (1.0 - 2.0 * L) * (Gc / Go)[:, None]
        for c_ in range(len(k)):
            i = k[c_]
            J[self.iA + i] += Jf[c_] * self.s0[i]
            J[self.iP + i] += AL[c_]
            J[self.iG + self.wj[i]] += JG[c_]
        lo, hi = np.array(self.bounds, float).T
        free = (th > lo + 1e-6 * (1 + np.abs(lo))) & (th < hi - 1e-6 * (1 + np.abs(hi)))
        e = np.full(len(th), np.nan)
        F = (J[free] * (self.w / (m * m))) @ J[free].T
        d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
        try:
            e[free] = np.sqrt(np.clip(np.diag(np.linalg.inv(F / np.outer(d, d))), 0, None)) / d
        except np.linalg.LinAlgError:
            pass
        return e


def _quantiles(x, w, q=(0.16, 0.5, 0.84)):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(q, cw / cw[-1], x[o])


def posterior(u, p, lnl, split_max):
    """Medians and 16-84% ranges of i [deg], δν_s and δν_s sin i from the grid lnl[u, p] (u = cos i)."""
    u0, u1 = (0.0 if u[0] < 0.11 else u[0]), (1.0 if u[-1] > 0.89 else u[-1])   # a grid over all i: out to 0 and 90°
    uu = u0 + (u1 - u0) * (np.arange(240) + 0.5) / 240.0
    pp = np.linspace(p[0], p[-1], 300)
    f = RegularGridInterpolator((u, p), lnl - lnl.max(), bounds_error=False, fill_value=None)
    U, Pm = np.meshgrid(np.clip(uu, u[0], u[-1]), pp, indexing="ij")
    sini = np.sqrt(1.0 - uu ** 2)[:, None]
    split = pp[None, :] / sini
    w = np.exp(np.clip(f(np.c_[U.ravel(), Pm.ravel()]).reshape(U.shape), -700, 0)) * (split <= split_max)
    if not w.sum() > 0:
        return dict()
    inc = np.degrees(np.arccos(uu))
    qi = _quantiles(inc, w.sum(1))
    qs = _quantiles(split.ravel(), w.ravel())
    qp = _quantiles(pp, w.sum(0))
    return dict(incl_p=qi[1], incl_p_lo=qi[0], incl_p_hi=qi[2], split_p=qs[1], split_p_lo=qs[0], split_p_hi=qs[2],
                split_sini=qp[1], split_sini_lo=qp[0], split_sini_hi=qp[2])


def fit_rotation(r, bkg=None, nyquist=None, verbose=False, tie_width=True):
    """The grid for a star with p-mode l=1 modes (see the module docstring).
    r: the result so far. Returns r with ROT_COLS, `rot_grid`, the refitted rows of `modes` and the model updated."""
    t0 = time.time()
    out = dict(r)
    out.update({c: np.nan for c in ROT_COLS})
    out.update(n_rot=0, rot_flag="", rot_grid=None)
    modes, nu, s, edges, res, dnu = r["modes"], r["nu"], r["snr"], r["edges"], r["res"], r["dnu"]
    lm = modes["l"].to_numpy()
    use = ((modes["id"] == "p") & modes["detected"].astype(bool) & np.isin(lm, (0, 1, 2))).to_numpy()
    if np.sum(use & (lm > 0)) < MIN_MODES:
        out["rot_flag"] = "few_modes"
        return out
    fc, G, P = modes["fc"].to_numpy(float), modes["gamma"].to_numpy(float), modes["power"].to_numpy(float)
    res_w = pb.RES_FWHM * res
    # peaks of the first stage next to a seeded l=1, 2 mode are components of its multiplet: they leave the model,
    # their power goes to the mode and the mode starts at the centroid
    c_start, P_start, merged = fc.copy(), P.copy(), np.zeros(len(modes), bool)
    box = np.maximum(NU_BOX[0] * G, NU_BOX[1] * dnu)
    seeds = np.flatnonzero(use & (lm > 0))
    for j in np.flatnonzero((modes["id"] != "p").to_numpy()):
        k = seeds[np.argmin(np.abs(fc[seeds] - fc[j]))]
        if abs(fc[k] - fc[j]) < MERGE[lm[k] - 1] * dnu:
            merged[j] = True
            P_start[k] += P[j]
            if lm[k] == 2:
                c_start[k] = (c_start[k] * (P_start[k] - P[j]) + fc[j] * P[j]) / P_start[k]
                box[k] = max(box[k], 2.0 * abs(c_start[k] - fc[k]))
    # an l=1 multiplet is symmetric about ν_n1 whatever the inclination: its centre is the centroid of the power
    # there, which the data give to a fraction of the splitting. With the centre free over more than a splitting,
    # an equator-on doublet is also fitted by m = 0 on one component and m = 1 on the other (twice the splitting).
    for k in np.flatnonzero(use & (lm == 1)):
        c = fc[k]
        for _ in range(2):
            i0, i1 = np.searchsorted(nu, [c - CEN_WIN * dnu, c + CEN_WIN * dnu])
            d = s[i0:i1] - float(modes["base"].to_numpy(float)[k])
            if d.sum() <= 0:
                break
            c = float(np.sum(nu[i0:i1] * d) / d.sum())
        else:
            e_c = float(np.sqrt(np.sum((nu[i0:i1] - c) ** 2)) / d.sum())
            if abs(c - fc[k]) < CEN_WIN * dnu and e_c < 0.02 * dnu:
                c_start[k], box[k] = c, max(CEN_BOX[0] * G[k], CEN_BOX[1] * dnu, CEN_BOX[2] * e_c)
    nb = int(max(1, min(BIN_GAMMA * np.min(G[use]), BIN_MAX) // res))
    ie = np.searchsorted(nu, edges)
    lnG_lo = np.log(max(pb.GAMMA_MIN * res, pb.DWARF_GLO * dnu))
    lnG_hi = np.log(pb.DWARF_G[1] * dnu)
    binned = lambda a, sl: a[sl][:(len(a[sl]) // nb) * nb].reshape(-1, nb).mean(1)
    # the linewidth as a function of frequency: slope of ln Γ of the detected radial modes (first stage)
    trend = None
    z = use & (lm == 0)
    if tie_width and z.sum() >= MIN_TREND:
        sl_, ic = np.polyfit(fc[z], np.log(G[z]), 1)
        trend = float(np.clip(sl_, -TREND_MAX / dnu, TREND_MAX / dnu))
    blocks = []
    for g in range(len(edges) - 1):
        sl = slice(ie[g], ie[g + 1])
        k = np.flatnonzero(use & (fc >= edges[g]) & (fc < edges[g + 1]))
        if len(k) == 0 or (sl.stop - sl.start) // nb < 10:
            continue
        nu_b = binned(nu, sl)
        rest = np.zeros(len(nu_b))
        other = np.flatnonzero(~use & ~merged)
        for j0 in range(0, len(other), 64):
            j = other[j0:j0 + 64]
            rest += pb.lorentz(nu_b, fc[j], P[j], G[j], res_w).sum(0)
        b0 = modes["base"].to_numpy(float)[k[0]]
        B = _Block(nu_b, binned(s, sl), nb, rest, np.log(b0 if np.isfinite(b0) and b0 > 0 else 1.0), pb.DWARF_BASE,
                   lm[k], c_start[k], P_start[k], np.clip(G[k], np.exp(lnG_lo), np.exp(lnG_hi)),
                   box[k], lnG_lo, lnG_hi, res_w, trend)
        B.rows, B.sl, B.g = k, sl, g
        blocks.append(B)
    if not blocks:
        out["rot_flag"] = "few_modes"
        return out

    def grid(us, ps, start):
        """lnL on the grid (cos i = us) x (δν_s sin i = ps) and the solutions [u][p][block]. Each order is fitted
        from the better of its two neighbours' solutions (start: θ per block for the first point); a second pass
        in the other direction refits a point from a neighbour whose solution does better there, so that one
        branch of a multi-modal fit is followed over the whole grid (otherwise the likelihood is jagged in i)."""
        nU, nP = len(us), len(ps)
        val = np.zeros((nU, nP))
        TH = [[[None] * len(blocks) for _ in range(nP)] for _ in range(nU)]
        arg = lambda a, j: (ps[j] / np.sqrt(max(1.0 - us[a] ** 2, 1e-12)), us[a] ** 2)
        for i, B in enumerate(blocks):
            v, th = np.zeros((nU, nP)), {}
            for a in range(nU):
                for j in range(nP):
                    cand = ([th[a, j - 1]] if j else []) + ([th[a - 1, j]] if a else []) or [start[i]]
                    if len(cand) > 1:
                        cand = [min(cand, key=lambda q: B.nll_grad(q, *arg(a, j))[0])]
                    v[a, j], th[a, j] = B.fit(*arg(a, j), cand[0])
            for _ in range(2):
                changed = False
                for a in reversed(range(nU)):
                    for j in reversed(range(nP)):
                        for a2, j2 in ((a + 1, j), (a, j + 1), (a - 1, j), (a, j - 1)):
                            if 0 <= a2 < nU and 0 <= j2 < nP and B.nll_grad(th[a2, j2], *arg(a, j))[0] < v[a, j] - 0.02:
                                v2, t2 = B.fit(*arg(a, j), th[a2, j2])
                                if v2 < v[a, j] - 0.02:
                                    v[a, j], th[a, j], changed = v2, t2, True
                if not changed:
                    break
            val -= v
            for a in range(nU):
                for j in range(nP):
                    TH[a][j][i] = th[a, j]
        return val, TH

    # no rotation, then the coarse grid
    th0 = []
    nll0 = 0.0
    for B in blocks:
        v, t_ = B.fit(0.0, 1.0, maxiter=200)
        nll0 += v
        th0.append(t_)
    pc = P_MAX * dnu * np.linspace(0.0, 1.0, N_P_COARSE) ** 1.5
    uc = np.array(U_COARSE)
    lc, thc = grid(uc, pc, th0)
    best = lc.max()
    near = np.flatnonzero(lc.max(0) > best - COARSE_DLNL)
    j0, j1 = max(near[0] - 1, 0), min(near[-1] + 1, len(pc) - 1)
    flags = []
    if np.argmax(lc.max(0)) == len(pc) - 1:
        flags.append("p_edge")
    # the fine grid over all inclinations, then once more over the part that carries the likelihood
    pf = np.linspace(pc[j0], pc[j1], N_P)
    uf = (np.arange(N_U) + 0.5) / N_U
    ac, jc = np.unravel_index(np.argmax(lc[:, j0:j1 + 1]), lc[:, j0:j1 + 1].shape)
    lf, thf = grid(uf, pf, thc[int(np.argmin(np.abs(uc - uf[0])))][j0])
    for _ in range(N_ZOOM):
        ok = lf > lf.max() - ZOOM_DLNL
        au, ap = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
        du, dp = uf[1] - uf[0], pf[1] - pf[0]
        if len(au) > 0.5 * len(uf) and len(ap) > 0.5 * len(pf):
            break                                                # resolved: the likelihood covers half the grid
        u0, u1 = max(uf[au[0]] - du, 0.0), min(uf[au[-1]] + du, 0.999)
        p0, p1 = max(pf[ap[0]] - dp, 0.0), pf[ap[-1]] + dp
        st = thf[max(au[0] - 1, 0)][max(ap[0] - 1, 0)]
        uf, pf = np.linspace(u0, u1, N_U + 2), np.linspace(p0, p1, N_P)
        lf, thf = grid(uf, pf, st)
    a, j = np.unravel_index(np.argmax(lf), lf.shape)
    top = (lf[a, j], thf[a][j], pf[j] / np.sqrt(1.0 - uf[a] ** 2), uf[a] ** 2)
    out.update(posterior(uf, pf, lf, SPLIT_MAX * dnu))
    dl = float(max(top[0], best) + nll0)
    if dl < DLNL_ROT:
        flags.append("no_rot")

    # the mode table at the most likely grid point
    _, th_best, split, c = top
    new = modes.copy()
    model = r["model"].copy()
    for B, th in zip(blocks, th_best):
        _, th = B.fit(split, c, th, maxiter=200)
        e = B.errors(th, split, c)
        b, nu0, Pk, Gk = B.unpack(th)
        # the model on the unbinned grid of this order
        full = _Block(nu[B.sl], s[B.sl], 1.0, np.zeros(B.sl.stop - B.sl.start), th[0], pb.DWARF_BASE, B.l, B.c0, Pk, Gk,
                      B.s0, lnG_lo, lnG_hi, res_w)
        full.wj, full.J, full.gr = B.wj, B.J, B.gr
        other = np.flatnonzero(~use & ~merged)
        rest = np.zeros(B.sl.stop - B.sl.start)
        for j0_ in range(0, len(other), 64):
            j = other[j0_:j0_ + 64]
            rest += pb.lorentz(nu[B.sl], fc[j], P[j], G[j], res_w).sum(0)
        full.rest = rest
        model[B.sl] = full.model(th, split, c)
        for i, j in enumerate(B.rows):
            Go = Gk[i] + res_w
            e_lnP, e_lnG = e[B.iP + i], e[B.iG + B.wj[i]]
            lev = np.nan
            if bkg is not None:
                lev = float(np.interp(nu0[i], nu, bkg))
                if nyquist is not None and np.isfinite(nyquist):
                    lev /= np.sinc(nu0[i] / (2.0 * nyquist)) ** 2
            amp = np.sqrt(Pk[i] * lev) if np.isfinite(lev) else np.nan
            vals = dict(fc=nu0[i], e_fc=e[B.iA + i] * B.s0[i], gamma=Gk[i], e_gamma=Gk[i] * e_lnG, power=Pk[i],
                        e_power=Pk[i] * e_lnP, height=(2.0 / np.pi) * Pk[i] / Go, e_height=(2.0 / np.pi) * Pk[i] * e_lnP / Go,
                        amp=amp, e_amp=0.5 * amp * e_lnP, base=b)
            for key, v in vals.items():
                new.at[new.index[j], key] = v
            fl = str(new["flag"].iloc[j])
            new.at[new.index[j], "flag"] = ";".join(x for x in (fl if fl not in ("nan", "None", "<NA>") else "", "rot") if x)
    new = new[~merged]
    out.update(modes=new.sort_values("fc").reset_index(drop=True), modes_free=r.get("modes_free", modes), model=model,
               dlnL_rot=dl, n_rot=int(np.sum(use & (lm > 0))), rot_flag=";".join(flags),
               prot_p=11.574 / out["split_p"] if np.isfinite(out.get("split_p", np.nan)) and out["split_p"] > 0 else np.nan,
               rot_grid=dict(u=uf, p=pf, lnl=lf, u_coarse=uc, p_coarse=pc, lnl_coarse=lc, nll0=nll0, n_bin=nb,
                             split_best=split, incl_best=float(np.degrees(np.arccos(np.sqrt(c))))),
               rot_time=time.time() - t0)
    if verbose:
        print(f"{r.get('star', '')}: i = {out['incl_p']:.0f} (+{out['incl_p_hi'] - out['incl_p']:.0f} "
              f"-{out['incl_p'] - out['incl_p_lo']:.0f}) deg, split = {out['split_p']:.2f}, split sin i = "
              f"{out['split_sini']:.2f} μHz, dlnL_rot = {dl:.1f}, {out['n_rot']} modes, bin x{nb}, {out['rot_time']:.1f} s")
    return out


# ------------------------------------------------------------------------ figure and simulation

def plot_rotation(r, path=None):
    """The grid of a fit_rotation result: likelihood over (i, δν_s sin i) and the three marginals."""
    import matplotlib.pyplot as plt
    g = r["rot_grid"]
    u, p, lnl = g["u"], g["p"], g["lnl"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)
    inc = np.degrees(np.arccos(u))
    cs = ax[0].contourf(p, inc, np.clip(lnl - lnl.max(), -12, 0), levels=np.linspace(-12, 0, 13), cmap="Blues")
    fig.colorbar(cs, ax=ax[0], label=r"$\Delta\ln L$")
    ax[0].plot(g["split_best"] * np.sin(np.radians(g["incl_best"])), g["incl_best"], "+", color="#C44E52", ms=10)
    ax[0].set(xlabel=r"$\delta\nu_s \sin i$ ($\mu$Hz)", ylabel=r"$i$ (deg)", ylim=(0, 90))
    ii = np.linspace(2, 89.5, 200)
    for q, ls in ((r["split_p"], "-"), (r["split_p_lo"], ":"), (r["split_p_hi"], ":")):
        ax[1].plot(ii, q * np.sin(np.radians(ii)), ls, color="#4C72B0", lw=1)
    ax[1].errorbar(r["incl_p"], r["split_sini"], xerr=[[r["incl_p"] - r["incl_p_lo"]], [r["incl_p_hi"] - r["incl_p"]]],
                   yerr=[[r["split_sini"] - r["split_sini_lo"]], [r["split_sini_hi"] - r["split_sini"]]], fmt="o",
                   color="#C44E52", capsize=2)
    ax[1].set(xlabel=r"$i$ (deg)", ylabel=r"$\delta\nu_s \sin i$ ($\mu$Hz)", xlim=(0, 90), ylim=(0, None))
    fig.suptitle(f"{r.get('star', '')}   i = {r['incl_p']:.0f} [{r['incl_p_lo']:.0f}, {r['incl_p_hi']:.0f}] deg   "
                 rf"$\delta\nu_s$ = {r['split_p']:.2f} [{r['split_p_lo']:.2f}, {r['split_p_hi']:.2f}] $\mu$Hz   "
                 rf"$\Delta\ln L$ = {r['dlnL_rot']:.0f}   {r['rot_flag']}", fontsize=9)
    if path is not None:
        fig.savefig(path, dpi=110)
    return fig
