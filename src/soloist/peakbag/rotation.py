"""Rotation and inclination of a star: the grid of rotgrid for stars with p-mode l=1 modes."""
import warnings

import numpy as np
import pandas as pd

from .constants import (GRID_COLS, BASE, BOX_L3, CORE_GAIN, CORE_N, CORE_SPAN, DWARF_DNU, G_MIN_BINS, H_FLOOR, H_MAX, H_MIN, H_SCAN, L02_WIN, L3_GAIN, L3_GAIN_RG, L3_PMAX, L3_RANGE, L3_RANGE_RG, L3_VIS, L3_VIS_START, L3_ZETA, LNK_DETECT, MODE_COLS, N_RESID_FLAG, N_RK, N_SEED_ALL, P1_GMAX, RESCAN_GAIN, ROT_COLS, ROT_MAX, SEED_GAIN, STAR_COLS, V1_TYPICAL)  # noqa: F401
from .significance import lnk


def rotation_grid(F, star=""):
    """Rotation and inclination of a star whose l=1 modes are p modes, by soloist.peakbag.rotgrid (validated against
    Hall+21 and by injection): the likelihood on a grid of (cos i, δν_s sin i)
    with the modes refitted at every point and the l=1, 2 linewidths tied to the radial ones. With a free linewidth
    per mode the splitting and the linewidth trade off, and a fit that alternates between modes and rotation ends
    on broad single peaks (δν_s sin i 0.3 of Hall+21's, i 33° too low). F: the fit with every mode a
    single Lorentzian. Sets the rotation of F to the most likely grid point, the modes to their fit there, and
    returns the posterior medians and ranges (GRID_COLS) and the grid itself (`grid`: what rotgrid.plot_rotation
    draws), or None when there are too few modes."""
    from . import rotgrid as pr
    k, K = F.k, len(F)
    m_full = F.model()
    is0 = k["l"] == 0
    h0 = 2.0 * np.exp(k["lnP"][is0]) / (np.pi * (np.exp(k["lnG"][is0]) + F.res))
    h_max = H_MAX * max(float(np.median(h0)), H_FLOOR)
    det = np.array([lnk(F, j, m_full, h_max)[0] >= LNK_DETECT for j in range(K)])
    modes = pd.DataFrame(dict(l=k["l"].astype(int), id="p", detected=det, fc=k["f"], gamma=np.exp(k["lnG"]), power=np.exp(k["lnP"]),
                              base=np.exp(F.base[k["grp"]]), flag="", j=np.arange(K)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pr.fit_rotation(dict(modes=modes, nu=F.nu, snr=F.s, edges=F.edges, res=F.res, dnu=F.dnu, model=m_full, star=star))
    if out.get("rot_grid") is None:
        return None
    new = out["modes"]
    for q in new[new["flag"].astype(str).str.contains("rot")].itertuples():
        j = int(q.j)
        k["f"][j] = float(np.clip(q.fc, k["f0"][j] - k["box"][j], k["f0"][j] + k["box"][j]))
        k["lnP"][j] = np.log(max(q.power, 1e-12))
        k["lnG"][j] = float(np.clip(np.log(max(q.gamma, 1e-12)), np.log(k["g_lo"][j]), np.log(k["g_hi"][j])))
    g = out["rot_grid"]
    F.c = float(np.cos(np.radians(g["incl_best"])) ** 2)
    F.core = F.env = float(g["split_best"])
    F.refresh()
    return dict({c: out[c] for c in GRID_COLS}, grid=g)
