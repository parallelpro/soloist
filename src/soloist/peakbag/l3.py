"""l=3 modes, looked for after the peakbagging of l=0, 1, 2: the spectrum collapsed over the orders."""
import numpy as np
import pandas as pd

from .constants import (GRID_COLS, BASE, BOX_L3, CORE_GAIN, CORE_N, CORE_SPAN, DWARF_DNU, G_MIN_BINS, H_FLOOR, H_MAX, H_MIN, H_SCAN, L02_WIN, L3_GAIN, L3_GAIN_RG, L3_PMAX, L3_RANGE, L3_RANGE_RG, L3_VIS, L3_VIS_START, L3_ZETA, LNK_DETECT, MODE_COLS, N_RESID_FLAG, N_RK, N_SEED_ALL, P1_GMAX, RESCAN_GAIN, ROT_COLS, ROT_MAX, SEED_GAIN, STAR_COLS, V1_TYPICAL)  # noqa: F401


def l3_scan(F, d02, m=None, rng=None):
    """The l=3 ridge against the present model (or the model m): one mode per order at ν0(n) + Δν/2 - a δν02 with
    the widths and (times one visibility) the powers of the radial modes, nothing else refitted: the spectrum
    collapsed over the orders, as a function of the offset. Returns [(gain in ln L, a, visibility, frequencies)]
    for the offsets a of rng (default L3_RANGE), and the radial modes (frequency, power, linewidth)."""
    rng = L3_RANGE if rng is None else rng
    nu, snr, res = F.nu, F.s, F.res
    is0 = F.k["l"] == 0
    o0 = np.argsort(F.k["f"][is0])
    rad = F.k["f"][is0][o0], np.exp(F.k["lnP"][is0][o0]), np.exp(F.k["lnG"][is0][o0])
    f0f, P0f, G0f = rad
    out = []
    if len(f0f) < 3:
        return out, rad
    f1p = 0.5 * (f0f[:-1] + f0f[1:])                           # ν0(n) + Δν/2
    i0, i1 = F.ie[0], F.ie[-1]
    s_w, m_w, nu_w = snr[i0:i1], (F.model() if m is None else m)[i0:i1], nu[i0:i1]
    nll0 = float(np.sum(np.log(m_w) + s_w / m_w))
    for a in np.arange(rng[0], rng[1] + 1e-9, 0.05):
        f3 = f1p - a * d02
        f3 = f3[(f3 > F.edges[0]) & (f3 < F.edges[-1])]
        if len(f3) < 3:
            continue
        Gp = np.interp(f3, f0f, G0f) + res
        unit = np.zeros_like(nu_w)                             # the ridge for visibility 1
        for v, gp, p0 in zip(f3, Gp, np.interp(f3, f0f, P0f)):
            j0, j1 = np.searchsorted(nu_w, [v - 25 * gp, v + 25 * gp])
            unit[j0:j1] += (2.0 * p0 / (np.pi * gp)) / (1.0 + 4.0 * (nu_w[j0:j1] - v) ** 2 / gp ** 2)
        best = None
        for v3 in L3_VIS:
            mm = m_w + v3 * unit
            gn = nll0 - float(np.sum(np.log(mm) + s_w / mm))
            if best is None or gn > best[0]:
                best = (gn, float(a), v3, f3)
        out.append(best)
    return out, rad


def l3_add(F, ridge, rad, g_lo):
    """The modes of an accepted l=3 ridge as seeds: linewidth within a factor 2 of the radial one, power at most
    L3_PMAX times the ridge's."""
    _, _, v3, f3 = ridge
    f0f, P0f, G0f = rad
    for v in f3:
        g3, p3 = float(np.interp(v, f0f, G0f)), float(np.interp(v, f0f, P0f))
        F.add(id_="l3", l=3, f0=v, box=BOX_L3 * F.dnu, lnP=np.log(v3 * p3), lnG=np.log(g3), g_lo=max(0.5 * g3, g_lo),
              g_hi=max(2.0 * g3, 2 * g_lo), zeta=0.0, p_hi=np.log(L3_PMAX * v3 * p3))
