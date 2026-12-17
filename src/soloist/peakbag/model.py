"""The model and its optimiser: rotational multiplets on a flat baseline per radial order (class Fit)."""
from scipy.optimize import minimize

import numpy as np
import pandas as pd

from .constants import DIP, ENV_NU, ENV_SIG, G_SLOPE, LAW_COLS, LNV1, LNV2, LNV_PRIOR, LNW, R_ZETA, S_LN, S_LN_MIXED
from .constants import (GRID_COLS, BASE, BOX_L3, CORE_GAIN, CORE_N, CORE_SPAN, DWARF_DNU, G_MIN_BINS, H_FLOOR, H_MAX, H_MIN, H_SCAN, L02_WIN, L3_GAIN, L3_GAIN_RG, L3_PMAX, L3_RANGE, L3_RANGE_RG, L3_VIS, L3_VIS_START, L3_ZETA, LNK_DETECT, MODE_COLS, N_RESID_FLAG, N_RK, N_SEED_ALL, P1_GMAX, RESCAN_GAIN, ROT_COLS, ROT_MAX, SEED_GAIN, STAR_COLS, V1_TYPICAL)  # noqa: F401


def vis(l, c):
    """Height shares of the components m = -l..l at cos² i = c."""
    if l == 0:
        return np.array([0.0]), np.array([1.0])
    if l == 1:
        e = [0.5 * (1 - c), c, 0.5 * (1 - c)]
    elif l == 2:
        e2, e1 = 0.375 * (1 - c) ** 2, 1.5 * c * (1 - c)
        e = [e2, e1, 0.25 * (3 * c - 1) ** 2, e1, e2]
    else:
        e3, e2, e1 = 0.3125 * (1 - c) ** 3, 1.875 * c * (1 - c) ** 2, 0.1875 * (5 * c - 1) ** 2 * (1 - c)
        e = [e3, e2, e1, 0.25 * c * (5 * c - 3) ** 2, e1, e2, e3]
    return np.arange(-l, l + 1.0), np.array(e)


class Fit:
    """The modes of one star and their fit. Arrays per mode: l, f0 (listed), box, f, lnP, lnG, g_lo, g_hi, zeta, grp."""

    def __init__(self, nu, s, numax, dnu, edges, dwarf):
        self.nu, self.s, self.numax, self.dnu, self.dwarf = nu, s, numax, dnu, dwarf
        self.res = float(nu[1] - nu[0])
        self.edges = np.asarray(edges)                         # order boundaries [μHz]
        self.ie = np.searchsorted(nu, self.edges)
        self.n_grp = len(self.edges) - 1
        self.base = np.zeros(self.n_grp)                       # ln baseline per order
        self.k = {a: np.array([], t) for a, t in (("l", int), ("f0", float), ("box", float), ("f", float), ("lnP", float),
                                                    ("lnG", float), ("g_lo", float), ("g_hi", float), ("zeta", float),
                                                    ("grp", int), ("n_p", float), ("n_g", float), ("p_hi", float),
                                                    ("op", float), ("om", float), ("rp", float), ("rm", float))}
        self.ids = []
        self.c, self.core, self.env = 0.5, 0.0, 0.0            # cos² i, δν_core, δν_env
        self.zg = None                                         # (ν, ζ(ν)) of the l=1 relation, when the list has one
        self.sm = None                                         # the laws of power and linewidth (--smooth), else None
        self.lnb = None                                        # (ν, ln of background / attenuation): the law of the power
        #                                                        is then that of the amplitude² (--smooth), else of P as fitted

    def __len__(self):
        return len(self.k["l"])

    def add(self, id_="list", **kw):
        kw["grp"] = int(np.clip(np.searchsorted(self.edges, kw["f0"], side="right") - 1, 0, self.n_grp - 1))
        kw.setdefault("f", kw["f0"])
        kw.setdefault("n_p", np.nan)
        kw.setdefault("n_g", np.nan)
        kw.setdefault("p_hi", 30.0)
        kw.setdefault("op", 0.0)
        kw.setdefault("om", 0.0)
        kw.setdefault("rp", 1.0)
        kw.setdefault("rm", 1.0)
        for a in self.k:
            self.k[a] = np.append(self.k[a], kw[a])
        self.ids.append(id_)

    def drop(self, mask):
        for a in self.k:
            self.k[a] = self.k[a][~mask]
        self.ids = [i for i, m in zip(self.ids, mask) if not m]

    def split(self, j):
        """Splitting of mode j: half the distance between its m = +1 and m = -1 components (l=1), δν_env (l=2, 3)."""
        l = self.k["l"][j]
        return 0.0 if l in (0, 3) else (0.5 * (self.k["op"][j] - self.k["om"][j]) if l == 1 else self.env)

    def offsets(self, f, z):
        """ν(m = -1) - ν(m = 0) and ν(m = +1) - ν(m = 0) of l=1 modes at the frequencies f (arrays). With ζ(ν) of the
        relation: the two-rate law followed along the way, dν/dλ = m [ζ(ν) δν_core + (1 - ζ(ν)) δν_env], λ = 0..1
        (a component that crosses a p mode has another ζ than its m = 0 mode); without: first order, ζ of the list."""
        f, z = np.asarray(f, float), np.asarray(z, float)
        if self.zg is None or max(self.core, self.env) <= 0:
            d = z * self.core + (1.0 - z) * self.env
            return -d, d
        out = []
        for sgn in (-1.0, 1.0):
            def rate(v):
                zz = np.interp(v, self.zg[0], self.zg[1])
                return sgn * (zz * self.core + (1.0 - zz) * self.env)
            v, h = f.copy(), 1.0 / N_RK
            for _ in range(N_RK):
                k1 = rate(v)
                k2 = rate(v + 0.5 * h * k1)
                k3 = rate(v + 0.5 * h * k2)
                k4 = rate(v + h * k3)
                v = v + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            out.append(v - f)
        return out[0], out[1]

    def refresh(self, js=None):
        """Component offsets of the l=1 modes (all, or those of js) at their present frequencies and the present rates."""
        k = self.k
        js = np.flatnonzero(k["l"] == 1) if js is None else np.array([j for j in js if k["l"][j] == 1], int)
        if len(js):
            k["om"][js], k["op"][js] = self.offsets(k["f"][js], k["zeta"][js])
            if self.sm is not None:                            # (1 - ζ) of the m = ±1 components relative to m = 0
                k["rm"][js] = k["rp"][js] = 1.0
                if self.sm["comp"] and self.zg is not None and max(self.core, self.env) > 0:
                    w0 = np.maximum(1.0 - np.interp(k["f"][js], self.zg[0], self.zg[1]), 1e-4)
                    for a, o in (("rm", "om"), ("rp", "op")):
                        k[a][js] = np.clip((1.0 - np.interp(k["f"][js] + k[o][js], self.zg[0], self.zg[1])) / w0, *R_ZETA)

    def comp(self, j):
        """(offsets, height shares) of the components of mode j."""
        l = int(self.k["l"][j])
        if l == 3:                                             # l=3: one Lorentzian
            return np.zeros(1), np.ones(1)
        ms, es = vis(l, self.c)
        if l == 1:
            if self.sm is not None:                            # --smooth: the power of a component follows its own ζ
                es = es * np.array([self.k["rm"][j], 1.0, self.k["rp"][j]])
            return np.array([self.k["om"][j], 0.0, self.k["op"][j]]), es
        return ms * self.env, es

    def profile(self, j, nu, f=None, lnP=None, lnG=None, grad=False):
        """Multiplet j on the frequencies nu; with grad also its derivatives to (f, ln P, ln Γ)."""
        f = self.k["f"][j] if f is None else f
        lnP = self.k["lnP"][j] if lnP is None else lnP
        G = np.exp(self.k["lnG"][j] if lnG is None else lnG)
        if self.sm is not None and self.sm["window"]:
            return self._profile_window(j, nu, f, lnP, G, grad)
        if self.sm is not None and self.k["l"][j] == 1 and (self.k["rm"][j] != 1.0 or self.k["rp"][j] != 1.0):
            return self._profile_zeta(j, nu, f, lnP, G, grad)
        Gp = G + self.res
        A = 2.0 * np.exp(lnP) / (np.pi * Gp)
        offs, es = self.comp(j)
        y = np.zeros_like(nu)
        if grad:
            df, dG = np.zeros_like(nu), np.zeros_like(nu)
        for off, e in zip(offs, es):
            if e <= 0:
                continue
            x = 2.0 * (nu - f - off) / Gp
            L = 1.0 / (1.0 + x * x)
            y += e * L
            if grad:
                df += e * 4.0 * x * L * L / Gp
                dG += e * (2.0 * x * x * L * L - L) / Gp
        if grad:
            return A * y, A * df, A * y, A * dG * G
        return A * y

    def _profile_zeta(self, j, nu, f, lnP, G, grad):
        """A mixed l=1 multiplet whose components have the power and the linewidth of their own ζ (--smooth): the
        shares of comp() carry the factor of the power, the linewidth of a component is Γ (1 - ζ_m) / (1 - ζ_0)."""
        offs, es = self.comp(j)
        P = np.exp(lnP)
        y = np.zeros_like(nu)
        if grad:
            df, dG = np.zeros_like(nu), np.zeros_like(nu)
        for off, e, w in zip(offs, es, (self.k["rm"][j], 1.0, self.k["rp"][j])):
            if e <= 0:
                continue
            Gp = G * w + self.res
            A = 2.0 * P * e / (np.pi * Gp)
            x = 2.0 * (nu - f - off) / Gp
            L = 1.0 / (1.0 + x * x)
            y += A * L
            if grad:
                df += A * 4.0 * x * L * L / Gp
                dG += A * (2.0 * x * x * L * L - L) / Gp * (G * w)
        if grad:
            return y, df, y, dG
        return y

    def _profile_window(self, j, nu, f, lnP, G, grad):
        """Multiplet j as it is seen in a series of length T = 1 / res: every component the Lorentzian convolved with
        the sinc² window, P 2 Re[1/s - (1 - exp(-s T)) / (s² T)] with s = π Γ + 2π i (ν - ν_m) (the transform of
        exp(-π Γ |t|) (1 - |t| / T)). T -> infinity: the Lorentzian of height 2 P / (π Γ); Γ -> 0: P T sinc²."""
        offs, es = self.comp(j)
        ws = (self.k["rm"][j], 1.0, self.k["rp"][j]) if self.k["l"][j] == 1 else np.ones(len(offs))
        P, T = np.exp(lnP), 1.0 / self.res
        y = np.zeros_like(nu)
        if grad:
            df, dG = np.zeros_like(nu), np.zeros_like(nu)
        for off, e, w in zip(offs, es, ws):
            if e <= 0:
                continue
            a = np.pi * G * w
            s = a + 2j * np.pi * (nu - f - off)
            E = np.exp(-s * T)
            q = (1.0 - E) / (s * s * T)
            y += 2.0 * P * e * (1.0 / s - q).real
            if grad:
                dg = 2.0 * q / s - (1.0 + E) / (s * s)       # d/ds of 1/s - (1 - E) / (s² T)
                df += 4.0 * np.pi * P * e * dg.imag
                dG += 2.0 * P * e * a * dg.real
        if grad:
            return y, df, y, dG
        return y

    def window(self, j, wide=1.0):
        if self.sm is not None and self.k["l"][j] == 1:
            G = np.exp(self.k["lnG"][j]) * max(1.0, self.k["rm"][j], self.k["rp"][j])
            return slice(*np.searchsorted(self.nu, [self.k["f"][j] - wide * max(40.0 * (G + self.res) + float(np.abs(self.comp(j)[0]).max()), 0.6 * self.dnu),
                                                    self.k["f"][j] + wide * max(40.0 * (G + self.res) + float(np.abs(self.comp(j)[0]).max()), 0.6 * self.dnu)]))
        half = wide * max(40.0 * (np.exp(self.k["lnG"][j]) + self.res) + float(np.abs(self.comp(j)[0]).max()), 0.6 * self.dnu)
        return slice(*np.searchsorted(self.nu, [self.k["f"][j] - half, self.k["f"][j] + half]))

    def model(self, skip=()):
        m = np.zeros_like(self.nu)
        for g in range(self.n_grp):
            m[self.ie[g]:self.ie[g + 1]] = np.exp(self.base[g])
        m[:self.ie[0]], m[self.ie[-1]:] = np.exp(self.base[0]), np.exp(self.base[-1])
        for j in range(len(self)):
            if j not in skip:
                sl = self.window(j)
                m[sl] += self.profile(j, self.nu[sl])
        return m

    def nll(self, lo=None, hi=None):
        i0, i1 = self.ie[0] if lo is None else lo, self.ie[-1] if hi is None else hi
        m = self.model()[i0:i1]
        return float(np.sum(np.log(m) + self.s[i0:i1] / m))

    def fit_group(self, g, maxiter=300, fit_b=True, wt=None):
        """The modes of order g and its baseline, the other orders held. fit_b=False, wt: the first pass of l=0 and
        l=2 (baseline held, weight only on their own stretch of the order: the l=1 modes are not in the model yet,
        and with a free baseline over the whole order both modes can be given up for a higher baseline)."""
        own = np.flatnonzero(self.k["grp"] == g)
        sl = slice(self.ie[g], self.ie[g + 1])
        if sl.stop - sl.start < 10 or not len(own):
            return
        nu, s = self.nu[sl], self.s[sl]
        wgt = 1.0 if wt is None else wt[sl]
        self.refresh(own)                                      # components at the present frequencies
        m_all = self.model()
        rest = m_all[sl] - np.exp(self.base[g])
        for j in own:
            w = self.window(j)
            a, b = max(w.start, sl.start), min(w.stop, sl.stop)
            if b > a:
                rest[a - sl.start:b - sl.start] -= self.profile(j, self.nu[a:b])
        rest = np.maximum(rest, 0.0)
        K = len(own)

        k = self.k
        fc, sh = k["f0"][own], k["box"][own]                   # frequencies in units of their boxes: -1..1
        pri = self.pri(own) if self.sm is not None and wt is None else None     # --smooth: Gaussian priors on ln P, ln Γ

        def fun(t):
            m = np.exp(t[0]) + rest
            parts = []
            for q, j in enumerate(own):
                y, df, dP, dG = self.profile(j, nu, fc[q] + sh[q] * t[1 + q], t[1 + K + q], t[1 + 2 * K + q], grad=True)
                m = m + y
                parts.append((df, dP, dG))
            w = wgt * (1.0 / m - s / (m * m))
            gr = np.empty(len(t))
            gr[0] = np.sum(w) * np.exp(t[0]) if fit_b else 0.0
            for q, (df, dP, dG) in enumerate(parts):
                gr[1 + q], gr[1 + K + q], gr[1 + 2 * K + q] = sh[q] * np.sum(w * df), np.sum(w * dP), np.sum(w * dG)
            if pri is not None:
                dP, dG = t[1 + K:1 + 2 * K] - pri[0], t[1 + 2 * K:] - pri[1]
                gr[1 + K:1 + 2 * K] += pri[2] * dP
                gr[1 + 2 * K:] += pri[3] * dG
                return float(np.sum(wgt * (np.log(m) + s / m))) + 0.5 * float(np.sum(pri[2] * dP * dP) + np.sum(pri[3] * dG * dG)), gr
            return float(np.sum(wgt * (np.log(m) + s / m))), gr

        t0 = np.r_[self.base[g], (k["f"][own] - fc) / sh, k["lnP"][own], k["lnG"][own]]
        bl, bh = BASE[self.dwarf]
        bnd = ([(np.log(bl), np.log(bh)) if fit_b else (self.base[g], self.base[g])] + [(-1.0, 1.0)] * K
               + [(-30.0, k["p_hi"][j]) for j in own] + [(np.log(k["g_lo"][j]), np.log(k["g_hi"][j])) for j in own])
        t0 = np.clip(t0, [b[0] for b in bnd], [b[1] for b in bnd])
        o = minimize(fun, t0, jac=True, method="L-BFGS-B", bounds=bnd, options=dict(maxiter=maxiter, maxcor=20))
        self.base[g] = o.x[0]
        k["f"][own], k["lnP"][own], k["lnG"][own] = fc + sh * o.x[1:1 + K], o.x[1 + K:1 + 2 * K], o.x[1 + 2 * K:]
        self.refresh(own)

    def fit_all(self, passes=2, groups=None, **kw):
        for _ in range(passes):
            for g in (range(self.n_grp) if groups is None else groups):
                self.fit_group(g, **kw)
            if self.sm is not None and "wt" not in kw:         # --smooth: the laws follow the modes, in turn with them
                self.fit_laws()

    def start_on_excess(self, j, width):
        """Put mode j on the largest excess of spectrum / model within its box (smoothed over its width)."""
        k = self.k
        i0, i1 = np.searchsorted(self.nu, [k["f0"][j] - k["box"][j], k["f0"][j] + k["box"][j]])
        if i1 - i0 < 3:
            return 0.3
        n = max(int(round((width + self.res) / self.res)), 1)
        pad = slice(max(i0 - n, 0), min(i1 + n, len(self.nu)))
        r = np.convolve(self.s[pad] / self._m[pad], np.ones(n) / n, mode="same")[i0 - pad.start:i1 - pad.start]
        q = int(np.argmax(r))
        k["f"][j] = self.nu[i0 + q]
        return max(r[q] - 1.0, 0.3)

    def _best(self, j, m_rest, width=None, heights=H_SCAN):
        """(gain in ln L, frequency, total height, own-window data) of the best place of multiplet j in its box
        against the model without it (m_rest): its template (components at the present rates and inclination,
        linewidth `width`) on a grid of positions and the heights given."""
        k = self.k
        l = int(k["l"][j])
        Gp = (np.exp(k["lnG"][j]) if width is None else width) + self.res
        f0, box = k["f0"][j], k["box"][j]
        ns = int(np.clip(2.0 * box / max(self.res, 0.3 * Gp) + 1, 3, 161))
        shifts = np.linspace(f0 - box, f0 + box, ns)
        if l == 1:
            es = vis(l, self.c)[1]
            om, op = self.offsets(shifts, np.full(ns, k["zeta"][j]))
            offs = np.stack([om, np.zeros(ns), op], axis=1)
        else:
            o1, es = self.comp(j)
            offs = np.tile(o1, (ns, 1))
        reach = box + float(np.abs(offs).max()) + 8.0 * Gp
        i0, i1 = np.searchsorted(self.nu, [f0 - reach, f0 + reach])
        if i1 - i0 < 3:
            return -np.inf, f0, heights[0], None
        nu, s, r = self.nu[i0:i1], self.s[i0:i1], np.maximum(m_rest[i0:i1], 1e-3)
        T = np.zeros((ns, len(nu)))                            # unit total height: Σ shares = 1
        for q, e in enumerate(es):
            if e > 0:
                x = 2.0 * (nu[None, :] - shifts[:, None] - offs[:, q:q + 1]) / Gp
                T += e / (1.0 + x * x)
        base = float(np.sum(np.log(r) + s / r))
        best = (-np.inf, f0, heights[0])
        for h in heights:
            mm = r[None, :] + h * T
            gain = base - np.sum(np.log(mm) + s[None, :] / mm, axis=1)
            q = int(np.argmax(gain))
            if gain[q] > best[0]:
                best = (float(gain[q]), float(shifts[q]), float(h))
        return best[0], best[1], best[2], (nu, s, r, base, Gp)

    def place(self, j, m_rest, width=None, move=None):
        """Put multiplet j at its best place in its box (see _best): sets f and ln P. move: only when that gains
        `move` in ln L over the present place and height (returns whether it moved)."""
        k = self.k
        gain, f, h, win = self._best(j, m_rest, width)
        if win is None:
            return False
        nu, s, r, base, Gp = win
        if move is not None:
            own = self.profile(j, nu)
            now = base - float(np.sum(np.log(r + own) + s / (r + own)))
            if gain < now + move or abs(f - k["f"][j]) < Gp:
                return False
        k["f"][j], k["lnP"][j] = f, np.log(0.5 * np.pi * h * Gp)
        self.refresh([j])
        return True

    def scan_core(self, span=CORE_SPAN, n=CORE_N):
        """δν_core looked for over ±span around its start, every mixed l=1 multiplet free to sit where it fits best
        in its box (its height and linewidth as fitted). The modes were fitted at the splitting of the start: with
        them held, the rotation fit cannot leave it by more than a frequency bin or so. Returns whether it moved;
        then the l=1 modes are placed again at the new splitting."""
        k = self.k
        l1 = np.flatnonzero(k["l"] == 1)
        js = l1[k["zeta"][l1] > 0.3]
        if len(js) < 3 or self.core <= 0:
            return False
        m_rest = self.model(skip=set(l1.tolist()))
        hs = {j: [2.0 * np.exp(k["lnP"][j]) / (np.pi * (np.exp(k["lnG"][j]) + self.res))] for j in js}
        core0, best = self.core, (-np.inf, self.core)
        for c in core0 * (1.0 + np.linspace(-span, span, n)):
            self.core = float(c)
            tot = sum(self._best(j, m_rest, None, hs[j])[0] for j in js)
            if tot > best[0]:
                best = (tot, float(c))
        self.core = best[1]
        if abs(best[1] / core0 - 1.0) < 0.6 * 2.0 * span / (n - 1):
            self.core = core0
            self.refresh()
            return False
        for j in l1[np.argsort(k["zeta"][l1])]:
            self.place(j, m_rest)
            w = self.window(j)
            m_rest[w] += self.profile(j, self.nu[w])
        return True

    def rescan(self):
        """Every l=1 multiplet looked for again in its box with the rotation now fitted (the first place was found
        with the rotation of the start). Returns the orders with a multiplet that moved."""
        moved = set()
        m_full = self.model()
        for j in np.flatnonzero(self.k["l"] == 1):
            w = self.window(j)
            own = np.zeros_like(m_full)
            own[w] = self.profile(j, self.nu[w])
            if self.place(j, m_full - own, move=RESCAN_GAIN):
                w2 = self.window(j)
                m_full = m_full - own
                m_full[w2] += self.profile(j, self.nu[w2])
                moved.add(int(self.k["grp"][j]))
        return sorted(moved)

    # ---- star-level rotation
    def fit_rotation(self, mixed, start):
        """cos² i, δν_core, δν_env with the modes held. mixed: the l=1 modes carry ζ > 0 (two rates), else one."""
        i0, i1 = self.ie[0], self.ie[-1]
        rot = np.flatnonzero(self.k["l"] > 0)
        m0 = self.model(skip=set(rot.tolist()))                 # baseline and radial modes: no rotation in them
        s = self.s[i0:i1]

        def f(v):
            self.c, self.core, self.env = float(np.clip(v[0], 0.0, 1.0)), abs(v[1]) if mixed else abs(v[2]), abs(v[2])
            if max(self.core, self.env) > ROT_MAX:
                return 1e30
            self.refresh()
            m = m0.copy()
            for j in rot:
                sl = self.window(j)
                m[sl] += self.profile(j, self.nu[sl])
            m = m[i0:i1]
            return float(np.sum(np.log(m) + s / m))

        vals = sorted((f(v0), i) for i, v0 in enumerate(start))  # the best two starts are polished
        best = None
        for _, i in vals[:2]:
            o = minimize(f, start[i], method="Nelder-Mead", options=dict(xatol=2e-3, fatol=0.02, maxiter=150))
            if best is None or o.fun < best.fun:
                best = o
        f(best.x)
        return best.fun

    # ---- the laws of power and linewidth (--smooth)
    def lnlev(self, f):
        """ln of the background level (corrected for the attenuation of the sampling) at f; 0 without a background.
        The fitted power P is relative to the background: ln P + lnlev is ln of the amplitude² [ppm²]."""
        return np.interp(f, *self.lnb) if self.lnb is not None else np.zeros(np.shape(f))

    def start_laws(self):
        """Start the laws from the radial pass (the l=0 and l=2 modes fitted freely on their own stretch).
        P: ln P0, centre, σ of the Gaussian envelope of the amplitude² (of the power relative to the background when
        no background was given), ln V1, ln V2.  G: ln Γ at νmax, exponent, ln W1 (p-like l=1 of a
        giant), ln W2 (l=2 of a giant).  dip (only with the part `dip`, Δν > DWARF_DNU): depth, centre, width.  rot_in: the rotation is in the
        model (before that the l=1, 2 modes of a dwarf are single peaks whose width holds the splitting: no prior
        on their linewidth).  mixed: the star has mixed l=1 modes."""
        k = self.k
        is0 = k["l"] == 0
        sig = float(np.clip(0.66 * self.numax ** 0.88 / 2.355, ENV_SIG[0] * self.numax, ENV_SIG[1] * self.numax))
        self.sm = dict(P=[float(np.max(k["lnP"][is0] + self.lnlev(k["f0"][is0]))), self.numax, sig, np.log(V1_TYPICAL), np.log(0.6)],
                       G=[float(np.median(k["lnG"][is0])), 0.0, 0.0, 0.0],
                       dip=None, rot_in=not self.dwarf, mixed=False, flag=set(),
                       laws=True, comp=True, window=False)

    def law(self, js):
        """(ln P, ln Γ) of the laws for the modes js and the weights 1 / s² of their Gaussian priors (0: no prior).
        The linewidth of the law stays inside the bounds of the mode."""
        k, sm = self.k, self.sm
        js = np.asarray(js, int)
        l, f = k["l"][js], k["f0"][js]
        lz = np.where(l == 1, np.log(np.maximum(1.0 - k["zeta"][js], 1e-3)), 0.0)
        isp = np.array([self.ids[j] == "p" for j in js], bool) & (l == 1) & (not self.dwarf)
        p0, nue, sig, v1, v2 = sm["P"]
        g0, a, w1, w2 = sm["G"]
        muP = p0 - 0.5 * ((f - nue) / sig) ** 2 + np.where(l == 1, v1, 0.0) + np.where(l == 2, v2, 0.0) + lz - self.lnlev(f)
        muG = g0 + a * np.log(f / self.numax) + np.where(isp, w1, 0.0) + np.where(l == 2, w2, 0.0) + lz
        if sm["dip"] is not None:
            d, nud, w = sm["dip"]
            muG = muG - d / (1.0 + (2.0 * np.log(f / nud) / w) ** 2)
        muG = np.clip(muG, np.log(k["g_lo"][js]), np.log(k["g_hi"][js]))
        s = np.array([S_LN_MIXED if (ll == 1 and sm["mixed"]) else S_LN.get(int(ll), np.inf) for ll in l])
        wP = 1.0 / s ** 2
        wG = np.where((l == 0) | sm["rot_in"], wP, 0.0)
        return muP, muG, wP, wG

    def pri(self, js):
        """law(js) as the priors of a fit, or None when the laws are only followed, not applied (tests)."""
        return self.law(js) if self.sm["laws"] else None

    def fit_laws(self, robust=False):
        """The laws given the modes: least squares of ln P and ln Γ of the modes about them, each mode with the weight
        of its prior (with the modes' own fit in turn this is the joint maximum of likelihood x priors). The
        visibilities ln V1, ln V2 have Gaussian priors of their own (LNV_PRIOR). robust: the
        start, on modes fitted without the laws (a mode that was given up must not pull them)."""
        from scipy.optimize import least_squares
        k, sm = self.k, self.sm
        js = np.flatnonzero(k["l"] <= 2)
        if np.sum(k["l"][js] == 0) < 3:
            return
        l, f = k["l"][js], k["f0"][js]
        lz = np.where(l == 1, np.log(np.maximum(1.0 - k["zeta"][js], 1e-3)), 0.0)
        isp = np.array([self.ids[j] == "p" for j in js], bool) & (l == 1) & (not self.dwarf)
        _, _, wP, wG = self.law(js)
        if robust:                                             # every degree counts at the start
            wG = wP.copy() if not self.dwarf else np.where(l == 0, wP, 0.0)
        lnP, lnG = k["lnP"][js] + self.lnlev(f), np.clip(k["lnG"][js], np.log(k["g_lo"][js]) + 1e-6, None)
        kw = dict(loss="soft_l1", f_scale=1.5) if robust else {}
        nm = self.numax

        def solve(res, x0, lo, hi, act):
            x0, lo, hi = np.array(x0, float), np.array(lo, float), np.array(hi, float)
            act = np.array(act, bool)
            x0 = np.clip(x0, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
            if not act.any():
                return x0, set()

            def r(v):
                x = x0.copy()
                x[act] = v
                return res(x)
            o = least_squares(r, x0[act], bounds=(lo[act], hi[act]), **kw)
            x = x0.copy()
            x[act] = o.x
            edge = (np.abs(x - lo) < 1e-3 * (hi - lo)) | (np.abs(x - hi) < 1e-3 * (hi - lo))
            return x, set(np.flatnonzero(edge & act).tolist())

        def resP(t):                                           # the modes about the law, and the visibilities about their priors
            mu = t[0] - 0.5 * ((f - t[1]) / t[2]) ** 2 + np.where(l == 1, t[3], 0.0) + np.where(l == 2, t[4], 0.0) + lz
            return np.append((lnP - mu) * np.sqrt(wP), [(t[3] - LNV_PRIOR[1][0]) / LNV_PRIOR[1][1], (t[4] - LNV_PRIOR[2][0]) / LNV_PRIOR[2][1]])
        xP, eP = solve(resP, sm["P"], [-40.0, nm * (1 - ENV_NU), ENV_SIG[0] * nm, LNV1[0], LNV2[0]],
                       [20.0, nm * (1 + ENV_NU), ENV_SIG[1] * nm, LNV1[1], LNV2[1]], [True, True, True, np.any(l == 1), np.any(l == 2)])
        sm["P"] = [float(v) for v in xP]
        nd = 0 if sm["dip"] is None else 3

        def resG(t):
            mu = t[0] + t[1] * np.log(f / nm) + np.where(isp, t[2], 0.0) + np.where(l == 2, t[3], 0.0) + lz
            if nd:
                mu = mu - t[4] / (1.0 + (2.0 * np.log(f / t[5]) / t[6]) ** 2)
            mu = np.clip(mu, np.log(k["g_lo"][js]), np.log(k["g_hi"][js]))
            return (lnG - mu) * np.sqrt(wG)
        use2 = (not self.dwarf) and bool(np.any((l == 2) & (wG > 0)))
        xG, eG = solve(resG, list(sm["G"]) + (list(sm["dip"]) if nd else []),
                       [-20.0, G_SLOPE[0], LNW[0], LNW[0]] + ([DIP[0][0], DIP[1][0] * nm, DIP[2][0]] if nd else []),
                       [5.0, G_SLOPE[1], LNW[1], LNW[1]] + ([DIP[0][1], DIP[1][1] * nm, DIP[2][1]] if nd else []),
                       [True, True, bool(np.any(isp & (wG > 0))), use2] + [True] * nd)
        sm["G"] = [float(v) for v in xG[:4]]
        if nd:
            sm["dip"] = [float(v) for v in xG[4:]]
        names = ["", "env_nu", "env_sig", "V1", "V2"], ["", "gam_slope", "W1", "W2", "", "dip_nu", "dip_width"]
        sm["flag"] = {names[0][i] for i in eP if names[0][i]} | {names[1][i] for i in eG if names[1][i]}

    def law_row(self, det):
        """The laws for the star table (LAW_COLS), with the scatter of the detected modes about them."""
        k, sm = self.k, self.sm
        p0, nue, sig, v1, v2 = sm["P"]
        g0, a, w1, w2 = sm["G"]
        d = sm["dip"] if sm["dip"] is not None else [np.nan] * 3
        has = lambda l: bool(np.any(k["l"] == l))
        isp = bool(np.any((k["l"] == 1) & np.array([i == "p" for i in self.ids], bool))) and not self.dwarf
        row = dict(env_P0=float(np.exp(p0)), env_amp=float(np.exp(0.5 * p0)) if self.lnb is not None else np.nan, env_nu=nue, env_sig=sig, V1_fit=float(np.exp(v1)) if has(1) else np.nan,
                   V2_fit=float(np.exp(v2)) if has(2) else np.nan, gam_numax=float(np.exp(g0)), gam_slope=a,
                   gam_W1=float(np.exp(w1)) if isp else np.nan, gam_W2=float(np.exp(w2)) if (has(2) and not self.dwarf) else np.nan,
                   dip_depth=d[0], dip_nu=d[1], dip_width=d[2], law_flag=";".join(sorted(sm["flag"])))
        js = np.arange(len(self))
        muP, muG, _, _ = self.law(js)
        for l in (0, 1, 2):
            q = (k["l"] == l) & det
            row[f"sd_P{l}"] = float(np.sqrt(np.mean((k["lnP"][q] - muP[q]) ** 2))) if q.sum() >= 3 else np.nan
            row[f"sd_G{l}"] = float(np.sqrt(np.mean((k["lnG"][q] - muG[q]) ** 2))) if q.sum() >= 3 else np.nan
        return {c: row[c] for c in LAW_COLS}
