"""Acoustic glitches (He II ionisation zone) of red giants from the second differences of their p-mode
frequencies: radial modes, the p-dominated quadrupole mode of each order and -- when ΔΠ1, q and ε_g are
known -- the pure-p dipole frequencies recovered from the l=1 mixed modes by frequency stretching.

    python -m soloist.pmode_glitch --modes-dir <ABBA ModeFiles> --gparams lig2024.csv --evo 0 --all \\
        --out pmode_glitch --plot-dir pmode_glitch_plot -j 8                  # every RGB star in the folder
    python -m soloist.pmode_glitch --modes-dir ... --gparams ... KIC1026326 -o fig.png     # one star
    python -m soloist.pmode_glitch --modes-dir peakbag_freqs --format peakbag --global-csv g.csv --all

Inputs
------
Mode frequencies, one file per star (--format):
    abba      Kallinger's ABBA library (<KIC>.modes.dat: l, freq, freq_err, amp, ..., ev; header fmax,
              dnu, evo); modes with evidence ev < EV_MIN are dropped.
    peakbag   a table of per-order mode fits (<star>/modes_freqs.csv: n, l, fc, e_fc, height, detected, dlnL);
              detected modes, or dlnL >= --min-dlnl. νmax, Δν from --global-csv (star, numax, dnu).
    csv       any <star>.csv with l, a frequency (fc | freq | nu) and its error (e_fc | fc_err | freq_err
              | e_nu) [, amp | height]; νmax, Δν from --global-csv.
Luminous giants whose dipole modes are p-like (ζ ≈ 0): --l1-as-p takes
the strongest l=1 mode per order as its p mode (κ_1 from the amplitude-weighted median phase), no stretching.
Mixed-mode parameters for l=1 (--gparams): Li, Deheuvels & Ballot (2024) (KIC; delta_Pi, q, epsilon_g,
Omega_g, f_shift, D ...; converted as in soloist.validate: ε_g = epsilon_g + 1/2, δν_rot = Omega_g/4π,
d01 = (f_shift - 2D)/Δν), or a soloist.gmodes gmodes_fits.csv (clean rows only). Stars without them get
the l=0,2 fit only.

Mode sets
---------
Pattern. The radial modes fix the orders and the smooth pattern ν_{n,0} = Δν (n + ε + α/2 (n - n_max)²)
(n_max = νmax/Δν - ε; weighted fit), and so the continuous order n*(ν) and the local Δν(ν) = 1/(dn*/dν)
of soloist.gmodes.radial_order (without its correction through the measured l=0 modes, which would take
out the glitch). Every degree is written ν_{n,l} = ν_{n*}(n + κ_l): κ_0 = 0, κ_2 = 1 - δν02/Δν, κ_1 = 1/2 + d01.

l=2. κ_2 from the (amplitude-weighted) median phase of the l=2 modes; per order the strongest mode within
L2_WIN orders of n + κ_2 (the p-dominated one when an l=2 mode is mixed).

l=1 (frequency stretching). A dipole mixed mode satisfies tan Θ_p tan Θ_g = q (soloist.gmodes conventions)
with Θ_p = π (ν - ν_p)/Δν near its p mode and Θ_g = π (ε_g - 1/((ν - m δν_rot) ΔΠ1)), so

    f(ν) = ν - Δν(ν)/π arctan( q / tan Θ_g )

equals the frequency ν_p of the pure p mode of its order for every member of the order: the stretched
frequency. The
m of each mode is the one (-1, 0, +1) that puts f nearest the l=1 ridge; d01 is refitted from the
p-dominated modes. The error of f is

    σ_f² = (df/dν σ_ν)² + Σ_p (∂f/∂p σ_p)²,   df/dν = 1 + Δν q θ' / [π (sin²Θ_g + q² cos²Θ_g)] ≈ 1/(1-ζ)

(p = ΔΠ1, q, ε_g, δν_rot with their catalogue errors), so g-dominated modes carry little weight. Per order
ν_p is the weighted mean of its modes after clipping at CLIP σ; orders whose best mode has df/dν >
L1_DFDNU_MAX are dropped. The within-order scatter (chi2r_l1) tests the stretching parameters.

Glitch model
------------
For every degree, consecutive orders give second differences δ²ν_n = ν_{n-1} - 2ν_n + ν_{n+1} with the
covariance D Σ D^T (neighbouring δ² are correlated). One frequency perturbation, the same for all l,

    δν_glitch(ν) = a cos( 2π (ν - νmax) / (G Δν) + φ )

is differenced at the actual mode frequencies (so l=0, 1, 2 sample it at different phases, which breaks the
G <-> G/(G-1) alias of a single degree), on top of a smooth part: one constant per degree (the curvature
2αΔν, δν02 and d01 trends) and one shared slope in (ν - νmax)/Δν. Given G the model is linear, so G is
scanned (1/G in X_RANGE, N_X steps, then a parabolic refinement) and the rest solved by generalised least
squares. The acoustic depth of the glitch is τ = 1/(2 G Δν) (τ/T0 = 1/G with T0 = 1/(2Δν)).
Vrard et al. (2015, A&A 579, A84) fit the local large separation, δΔν(n) = A Δν cos(2π (ν-νmax)/(GΔν) + φ_V):
A = 2 a sin(π/G)/Δν, φ_V = φ + π/2 (columns A_vrard, phi_vrard; their RGB stars: G ≈ 3.08 ± 0.65,
A = 0.06 Δν^-0.88, φ_V ≈ π).

Significance. Δχ² = χ²(no glitch) - χ²(glitch), maximised over G. fap = fraction of N_SIM simulations of
the no-glitch model with the same covariance whose maximal Δχ² is as large (exact for Gaussian errors; the
scan is the look-elsewhere effect). If the glitch fit has χ²/dof > 1 the errors are scaled up by it first
(fap uses the scaled Δχ²), so underestimated frequency errors do not make detections. detect = fap <
FAP_DETECT. Errors of a, φ from the linear covariance at the best G; G_lo, G_hi where Δχ² drops by 1.

Fits per star: all degrees (columns without prefix), l=0,2 only (l02_*) and l=1 only (l1_*) when l=1 is
used, so the glitch read in the radial/quadrupole modes can be compared with the stretched dipole modes.

Flags
    few_d2      fewer than MIN_D2 second differences, or fewer than MIN_DOF degrees of freedom left
    g_edge      best 1/G at an end of the scan (G = 2, or G = the span of the δ²)
    long_g      G > G_LONG: on ABBA RGB stars these are mostly a long sinusoid with a large amplitude
                standing in for a smooth trend of δ² (a period comparable to the span of the data)
    l1_scatter  stretched l=1 modes of an order disagree (chi2r_l1 > L1_CHI2R_MAX): ΔΠ1/q/ε_g/δν_rot off

Validation
    Synthetic (σ 0.015 μHz, 8-10 orders): no glitch -> fap < 0.01 in <= 0.7%; a 0.04 μHz, G 3 -> detected
    99-100%, G within 15% in 100%. Noise-free l=0,2 + stretched mixed l=1 (rotating core): G, a, φ to 1%, 3%, 0.03.
    Kallinger ABBA RGB, Li+24 parameters for l=1: 1936 detected of 2059 fitted (94%; 98% with l=1); G 2.5 at
    Δν 3-6 rising to 3.1 at 12-20 μHz; A 1.4-1.8x Vrard+15's relation; φ_V 1.2 -> 3.0 with Δν. Dréau+21 (83
    common): G 1.16x, A 0.79x, φ +0.27 rad. Stretched l=1 alone at the joint G: phase -0.10 rad off l=0,2,
    amplitude 0.78x (not understood). Luminous giants (--format peakbag --l1-as-p --min-dlnl 5): 186 detected of 208;
    Dréau+21 (120): G 1.06x, A 0.70x, φ +0.47 rad. Time: ~0.5 s per star per core (1000 null simulations).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .gmodes import radial_freq, radial_order

EV_MIN = 0.91          # ABBA evidence threshold ("strong evidence", Kallinger 2019)
E_NU_MIN = 1e-3        # μHz, floor on the frequency errors
L2_WIN = 0.12          # l=2 modes within this many orders of n + κ_2
L1_WIN = 0.10          # stretched l=1 modes within this many orders of n + κ_1
L1_DFDNU_MAX = 10.0    # an order's best l=1 mode must have df/dν below this (ζ < 0.9)
CLIP = 4.0             # stretched l=1 modes this many σ off their order mean are dropped
L1_CHI2R_MAX = 3.0
X_RANGE = (1 / 8, 0.5)   # 1/G scanned (cycles per radial order): G = 2-8, and G <= the span of the δ² (orders)
N_X = 600
N_SIM = 1000
FAP_DETECT = 0.01
MIN_D2 = 5
G_LONG = 4.5           # flag long_g above this G (Vrard+15 RGB: 3.08 ± 0.65)
POLY = 1               # smooth part of δ²: one constant per degree + shared polynomial in (ν-νmax)/Δν of this degree
MIN_DOF = 3
RESULT_SETS = ("all", "l02", "l1")


# ----------------------------------------------------------------- readers

def read_abba(path):
    """(header dict, modes DataFrame l, nu, e_nu, amp, ev) of an ABBA <KIC>.modes.dat file."""
    lines = Path(path).read_text().splitlines()
    head = dict(zip(lines[4].split(), map(float, lines[5].split())))
    m = pd.read_csv(path, sep=r"\s+", skiprows=8, header=None,
                    names=["l", "nu", "e_nu", "amp", "e_amp", "tau", "e_tau", "ev", "ev1"])
    m = m[m["ev"] >= EV_MIN]
    return dict(numax=head["fmax"], dnu=head["dnu"], evo=int(head["evo"])), m[["l", "nu", "e_nu", "amp", "ev"]]


def _col(df, names):
    for c in names:
        if c in df:
            return df[c]
    return None


def read_table(path, min_dlnl=None):
    """modes DataFrame (l, nu, e_nu, amp) of a modes_freqs.csv (--format peakbag) or a generic CSV.
    peakbag: the detected modes, or those with dlnL >= min_dlnl if given."""
    df = pd.read_csv(path)
    if min_dlnl is not None and "dlnL" in df:
        df = df[df["dlnL"] >= min_dlnl]
    elif "detected" in df:
        df = df[df["detected"].astype(bool)]
    amp = _col(df, ("amp", "height"))
    return pd.DataFrame(dict(l=df["l"].astype(int), nu=_col(df, ("fc", "freq", "nu")),
                             e_nu=_col(df, ("e_fc", "fc_err", "freq_err", "e_nu")),
                             amp=np.nan if amp is None else amp)).dropna(subset=["nu", "e_nu"])


def load_gparams(path):
    """Mixed-mode parameters per star (index star; dpi, e_dpi, q, e_q, eps_g, e_eps_g, rot, e_rot, d01),
    from Li et al. (2024) (lig2024.csv) or a soloist.gmodes gmodes_fits.csv (clean fits)."""
    first = Path(path).open().readline()
    df = pd.read_csv(path, sep=";" if ";" in first else ",")
    if "delta_Pi" in df:
        df = df.replace(9999.0, np.nan)
        g = pd.DataFrame(dict(star="KIC" + df["KIC"].astype(str), dpi=df["delta_Pi"], e_dpi=df["e_delta_Pi"],
                              q=df["q"], e_q=df["e_q"], eps_g=(df["epsilon_g"] + 0.5) % 1.0,
                              e_eps_g=df["e_epsilon_g"], rot=df["Omega_g"] / (4 * np.pi),
                              e_rot=df["e_Omega_g"] / (4 * np.pi),
                              d01=(df["f_shift"] - 2 * df["D"]) / df["delta_nu"]))
    else:
        df = df[df["flag"].fillna("").str.len() == 0] if "flag" in df else df
        g = df[["star", "dpi", "e_dpi", "q", "e_q", "eps_g", "e_eps_g", "rot", "e_rot", "d01"]].copy()
    g = g.dropna(subset=["dpi", "q", "eps_g"]).drop_duplicates("star").set_index("star")
    for c in ("e_dpi", "e_q", "e_eps_g", "e_rot", "rot", "d01"):
        g[c] = g[c].fillna(0.0)
    return g


# ----------------------------------------------------------------- mode sets

def fit_pattern(nu0, e0, numax, dnu):
    """Radial orders n of the modes nu0 and the smooth pattern rad = dict(dnu, eps, alpha, nmax). The starting
    Δν is the median spacing of neighbouring radial modes within 40% of the given one (a catalogue Δν can be
    off by > 10%, e.g. KIC10289378); the quadratic term needs >= 5 modes."""
    sp = np.diff(np.sort(nu0))
    sp = sp[(sp > 0.6 * dnu) & (sp < 1.4 * dnu)]
    if len(sp) >= 2:
        dnu = float(np.median(sp))
    eps = (np.angle(np.mean(np.exp(2j * np.pi * nu0 / dnu))) / (2 * np.pi)) % 1.0
    n = np.round(nu0 / dnu - eps)
    nmax = numax / dnu - eps
    for _ in range(3):
        deg = 2 if len(nu0) >= 5 else 1
        b = np.polyfit(n - nmax, nu0, deg, w=1.0 / e0)[::-1]
        b2 = b[2] if deg == 2 else 0.0
        dnu, alpha = b[1], 2 * b2 / b[1]
        eps = b[0] / dnu - nmax
        rad = dict(dnu=dnu, eps=eps, alpha=alpha, nmax=nmax)
        n = np.round(radial_order(nu0, rad)[0])
    return n.astype(int), rad


def _best_per_order(n, score):
    """Index of the highest score per order."""
    o = np.lexsort((-score, n))
    first = np.r_[True, n[o][1:] != n[o][:-1]]
    return o[first]


def pick_radial(m, numax, dnu):
    l0 = m[m["l"] == 0].sort_values("nu")
    if len(l0) < 4:
        raise ValueError(f"only {len(l0)} radial modes")
    nu, e = l0["nu"].to_numpy(), np.maximum(l0["e_nu"].to_numpy(), E_NU_MIN)
    n, rad = fit_pattern(nu, e, numax, dnu)
    keep = _best_per_order(n, -e)                   # duplicates of an order: the most precise
    n, nu, e = n[keep], nu[keep], e[keep]
    n, rad = fit_pattern(nu, e, numax, dnu)
    return dict(n=n, nu=nu, e=e), rad


def pick_nonradial(m, rad, l=2, phase=(0.7, 0.97), win=L2_WIN):
    """The strongest mode of degree l per order (the p-dominated one of a mixed l=2 pair, or the l=1 mode of
    a luminous giant whose dipole modes are p-like), and κ_l: the amplitude-weighted median of the phases
    n*(ν) mod 1 within `phase`. Modes further than `win` orders from n + κ_l are ignored."""
    ml = m[m["l"] == l]
    if len(ml) < 3:
        return None, np.nan
    nu, e = ml["nu"].to_numpy(), np.maximum(ml["e_nu"].to_numpy(), E_NU_MIN)
    amp = ml["amp"].to_numpy() if ml["amp"].notna().all() else 1.0 / e
    ph = radial_order(nu, rad)[0] % 1.0
    ok = (ph > phase[0]) & (ph < phase[1])
    if ok.sum() < 3:
        return None, np.nan
    o = np.argsort(ph[ok])
    c = np.cumsum(amp[ok][o])
    kappa = ph[ok][o][np.searchsorted(c, 0.5 * c[-1])]          # amplitude-weighted median
    nc = radial_order(nu, rad)[0] - kappa
    n = np.round(nc).astype(int)
    w = np.abs(nc - n) < win
    idx = np.flatnonzero(w)[_best_per_order(n[w], amp[w])]
    return dict(n=n[idx], nu=nu[idx], e=e[idx]), kappa


def pick_quadrupole(m, rad):
    return pick_nonradial(m, rad, 2, (0.7, 0.97), L2_WIN)


def pick_dipole_p(m, rad):
    """l=1 modes taken as pure p modes (--l1-as-p; luminous giants, ζ ≈ 0): (dict, d01)."""
    d, kappa = pick_nonradial(m, rad, 1, (0.3, 0.75), L1_WIN)
    return d, kappa - 0.5


def stretch(nu, m, gp, rad):
    """Stretched frequency f, df/dν and the parameter derivatives (∂f/∂ΔΠ1, ∂q, ∂ε_g, ∂δν_rot)."""
    dnu_loc = 1.0 / radial_order(nu, rad)[1]
    nug = nu - m * gp["rot"]
    th = np.pi * (gp["eps_g"] - 1e6 / (nug * gp["dpi"]))
    s, c = np.sin(th), np.cos(th)
    den = s ** 2 + gp["q"] ** 2 * c ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        f = nu - dnu_loc / np.pi * np.arctan(gp["q"] * c / s)
    K = dnu_loc / np.pi * gp["q"] / den                               # ∂f/∂Θ_g
    dth_dnu = np.pi * 1e6 / (nug ** 2 * gp["dpi"])
    dfdnu = 1.0 + K * dth_dnu
    der = np.array([K * np.pi * 1e6 / (nug * gp["dpi"] ** 2),            # ΔΠ1
                    -dnu_loc / np.pi * s * c / den,                       # q
                    K * np.pi,                                            # ε_g
                    -K * m * dth_dnu])                                    # δν_rot
    return f, dfdnu, der


def pure_dipole(m, gp, rad):
    """Pure-p dipole frequencies per order from the l=1 mixed modes (see module docstring).
    Returns (dict(n, nu, e, n_modes, dfdnu_min), per-mode table, d01, chi2r)."""
    l1 = m[m["l"] == 1]
    if len(l1) < 3:
        return None, None, np.nan, np.nan
    nu, e = l1["nu"].to_numpy(), np.maximum(l1["e_nu"].to_numpy(), E_NU_MIN)
    ms = (-1, 0, 1) if gp["rot"] > 0 else (0,)
    S = [stretch(nu, mm, gp, rad) for mm in ms]
    F = np.array([s[0] for s in S])
    dF = np.array([s[1] for s in S])
    sig_p = np.array([gp["e_dpi"], gp["e_q"], gp["e_eps_g"], gp["e_rot"]])
    sig = np.sqrt((dF * e) ** 2 + np.array([((s[2] * sig_p[:, None]) ** 2).sum(0) for s in S]))
    d01 = gp["d01"] if np.isfinite(gp["d01"]) and gp["d01"] != 0 else -0.03
    for _ in range(4):
        nc = radial_order(np.where(np.isfinite(F), F, nu), rad)[0] - 0.5 - d01
        off = nc - np.round(nc)
        k = np.argmin(np.where(np.isfinite(off), np.abs(off), np.inf), axis=0)
        j = np.arange(len(nu))
        o, w = off[k, j], 1.0 / sig[k, j] ** 2
        good = np.isfinite(o) & (np.abs(o) < L1_WIN)          # weights 1/σ_f² favour the p-like modes
        if good.sum() < 3:
            return None, None, np.nan, np.nan
        d01 += np.sum(w[good] * o[good]) / np.sum(w[good])
    n = np.round(nc[k, j]).astype(int)
    tab = pd.DataFrame(dict(nu=nu, e_nu=e, m=np.array(ms)[k], f=F[k, j], e_f=sig[k, j], dfdnu=dF[k, j],
                            n=n, off=off[k, j], used=False))
    tab = tab[np.isfinite(tab["off"]) & (np.abs(tab["off"]) < L1_WIN)]
    rows, chi2, dof = [], 0.0, 0
    for nn, g in tab.groupby("n"):
        g = g.copy()
        while True:
            w = 1.0 / g["e_f"] ** 2
            mu = np.sum(w * g["f"]) / np.sum(w)
            z = np.abs(g["f"] - mu) / g["e_f"]
            if len(g) > 2 and z.max() > CLIP:
                g = g.drop(z.idxmax())
            else:
                break
        if g["dfdnu"].min() > L1_DFDNU_MAX:
            continue
        tab.loc[g.index, "used"] = True
        chi2 += float(np.sum(w * (g["f"] - mu) ** 2))
        dof += len(g) - 1
        rows.append(dict(n=nn, nu=mu, e=1.0 / np.sqrt(np.sum(w)), n_modes=len(g), dfdnu_min=g["dfdnu"].min()))
    if len(rows) < 3:
        return None, tab, d01, np.nan
    r = pd.DataFrame(rows)
    return ({c: r[c].to_numpy() for c in r}, tab, d01, chi2 / dof if dof else np.nan)


# ----------------------------------------------------------------- glitch fit

def second_differences(d, l):
    """Blocks of second differences of one degree: dict(l, trip (k,3) frequencies, d2, cov)."""
    o = np.argsort(d["n"])
    n, nu, var = d["n"][o], d["nu"][o], d["e"][o] ** 2
    i = np.flatnonzero((n[1:-1] - n[:-2] == 1) & (n[2:] - n[1:-1] == 1)) + 1
    if len(i) == 0:
        return None
    D = np.zeros((len(i), len(n)))
    D[np.arange(len(i)), i - 1], D[np.arange(len(i)), i], D[np.arange(len(i)), i + 1] = 1.0, -2.0, 1.0
    return dict(l=l, trip=np.c_[nu[i - 1], nu[i], nu[i + 1]], n=n[i], d2=D @ nu, cov=(D * var) @ D.T)


def _stack(blocks):
    ls = [b["l"] for b in blocks]
    y = np.concatenate([b["d2"] for b in blocks])
    C = np.zeros((len(y), len(y)))
    k = 0
    for b in blocks:
        s = len(b["d2"])
        C[k:k + s, k:k + s] = b["cov"]
        k += s
    trip = np.concatenate([b["trip"] for b in blocks])
    lab = np.concatenate([[b["l"]] * len(b["d2"]) for b in blocks])
    return y, C, trip, lab, ls


def _basis(x, trip, numax, dnu):
    ph = 2 * np.pi * np.asarray(x)[..., None, None] * (trip - numax) / dnu       # (..., N, 3)
    w = np.array([1.0, -2.0, 1.0])
    return np.stack([np.cos(ph) @ w, np.sin(ph) @ w], axis=-1)                  # (..., N, 2)


def _fit_at(x, out, X0w, yw, trip, numax, dnu, wh, chi2_0, n_nl=0):
    """Linear fit at fixed 1/G = x: amplitude, phase and their errors (scaled by χ²/dof if > 1)."""
    A = np.column_stack([X0w, wh(_basis(x, trip, numax, dnu))])
    beta, *_ = np.linalg.lstsq(A, yw, rcond=None)
    res = yw - A @ beta
    chi2 = float(res @ res)
    dof = len(yw) - A.shape[1] - n_nl
    cov = np.linalg.inv(A.T @ A)
    ac, as_ = beta[-2:]
    amp = float(np.hypot(ac, as_))
    phi = float(np.arctan2(-as_, ac))
    # d amp = (ac dac + as das)/amp ; d phi = (as dac - ac das)/amp²  (φ = atan2(-as, ac))
    J = np.array([[ac / amp, as_ / amp], [as_ / amp ** 2, -ac / amp ** 2]])
    cA = J @ cov[-2:, -2:] @ J.T
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    out.update(amp=amp, e_amp=float(np.sqrt(cA[0, 0] * scale)), amp_rel=amp / dnu, phi=phi % (2 * np.pi),
               e_phi=float(np.sqrt(cA[1, 1] * scale)), chi2_0=chi2_0, chi2=chi2,
               chi2r=chi2 / dof if dof > 0 else np.nan, dchi2=chi2_0 - chi2, beta=beta, scale=scale, dof=dof,
               n_par0=X0w.shape[1])
    return out


def glitch_fit(blocks, numax, dnu, n_sim=N_SIM, x_range=X_RANGE, n_x=N_X, rng=None, x_fixed=None):
    """Fit the glitch to the stacked second differences (see module docstring). Returns a dict.
    x_fixed: 1/G held at this value (no scan, no fap): amplitude and phase of a subset at a given G."""
    y, C, trip, lab, ls = _stack(blocks)
    N = len(y)
    u = (trip[:, 1] - numax) / dnu
    slope = [] if (x_fixed is not None and N < 6) else [u ** k for k in range(1, POLY + 1)]   # short subsets: none
    X0 = np.column_stack([(lab == l).astype(float) for l in ls] + slope)
    n_par0 = X0.shape[1]
    n_nl = 0 if x_fixed is not None else 1
    out = dict(n_d2=N, dof=N - n_par0 - 2 - n_nl, flag=[])
    if N - n_par0 - 2 - n_nl < (1 if x_fixed is not None else MIN_DOF) or (x_fixed is None and N < MIN_D2):
        out["flag"].append("few_d2")
        return out
    L = np.linalg.cholesky(C)
    wh = lambda A: np.linalg.solve(L, A)
    yw, X0w = wh(y), wh(X0)
    Q0, _ = np.linalg.qr(X0w)
    r0 = yw - Q0 @ (Q0.T @ yw)
    chi2_0 = float(r0 @ r0)
    span = (trip[:, 1].max() - trip[:, 1].min()) / dnu + 2.0            # orders spanned by the modes used
    lo_x = max(x_range[0], 1.0 / span)
    if x_fixed is not None:
        return _fit_at(x_fixed, out, X0w, yw, trip, numax, dnu, wh, chi2_0)
    xs = np.linspace(lo_x, x_range[1], n_x)
    B = wh(_basis(xs, trip, numax, dnu).transpose(1, 0, 2).reshape(N, -1)).reshape(N, n_x, 2).transpose(1, 0, 2)
    Bp = B - np.einsum("nk,xkj->xnj", Q0, np.einsum("nk,xnj->xkj", Q0, B))    # ⟂ to the smooth part
    G = np.einsum("xni,xnj->xij", Bp, Bp)
    Gi = np.linalg.inv(G + 1e-12 * np.eye(2))

    def dchi2(r):                                                               # r (..., N) -> (..., n_x)
        b = np.einsum("xnk,...n->...xk", Bp, r)
        return np.einsum("...xi,xij,...xj->...x", b, Gi, b)

    prof = dchi2(r0)
    i = int(np.argmax(prof))
    x = xs[i]
    if 0 < i < n_x - 1:                                                         # parabolic refinement
        a, b_, c = prof[i - 1], prof[i], prof[i + 1]
        den = a - 2 * b_ + c
        if den < 0:
            x = xs[i] + 0.5 * (a - c) / den * (xs[1] - xs[0])
    else:
        out["flag"].append("g_edge")
    _fit_at(x, out, X0w, yw, trip, numax, dnu, wh, chi2_0, n_nl=1)
    scale, dchi2_obs = out["scale"], out["dchi2"]
    rng = np.random.default_rng(0) if rng is None else rng
    sims = rng.standard_normal((n_sim, N))
    sims = sims - (sims @ Q0) @ Q0.T
    mx = np.max(dchi2(sims), axis=1)
    fap = (np.sum(mx >= dchi2_obs / scale) + 1) / (n_sim + 1)
    top = prof >= prof[i] - 1.0                                                 # Δχ² within 1 of the peak
    lo = hi = i
    while lo > 0 and top[lo - 1]:
        lo -= 1
    while hi < n_x - 1 and top[hi + 1]:
        hi += 1
    xa = 1.0 - x
    alias = np.nan                                     # Δχ²(1 - 1/G) - Δχ²(1/G): > 0 the alias fits better
    if xa > x_range[1]:
        Ba = wh(_basis(xa, trip, numax, dnu))
        Bap = Ba - Q0 @ (Q0.T @ Ba)
        ba = Bap.T @ r0
        alias = float(ba @ np.linalg.solve(Bap.T @ Bap + 1e-12 * np.eye(2), ba)) - float(prof[i])
    G_ = 1.0 / x
    out.update(G=G_, x=x, G_lo=1.0 / xs[hi], G_hi=1.0 / xs[lo], tau=1e6 / (2 * G_ * dnu),
               A_vrard=2 * out["amp"] * np.sin(np.pi * x) / dnu, phi_vrard=(out["phi"] + np.pi / 2) % (2 * np.pi),
               fap=float(fap), detect=bool(fap < FAP_DETECT), dchi2_alias=alias, x_grid=xs, profile=prof, ls=ls,
               fap_level=float(np.quantile(mx, 1 - FAP_DETECT)) * scale)
    return out


def glitch_model(r, nu):
    """The fitted frequency perturbation δν_glitch(ν) [μHz]."""
    return r["amp"] * np.cos(2 * np.pi * (nu - r["numax"]) / (r["G"] * r["dnu"]) + r["phi"])


# ----------------------------------------------------------------- one star

def fit_star(modes, numax, dnu, gp=None, star="star", n_sim=N_SIM, sets=True, l1_as_p=False):
    """Glitch fits of one star. modes: DataFrame l, nu, e_nu [, amp]; gp: dict of mixed-mode parameters
    (dpi, e_dpi, q, e_q, eps_g, e_eps_g, rot, e_rot, d01) or None; l1_as_p: without gp, take the strongest
    l=1 mode per order as its p mode (luminous giants). Returns a result dict."""
    l0, rad = pick_radial(modes, numax, dnu)
    l2, kappa2 = pick_quadrupole(modes, rad)
    sets_ = dict(l0=l0, l2=l2)
    if gp is not None:
        l1, tab1, d01, chi2r1 = pure_dipole(modes, gp, rad)
    elif l1_as_p:
        (l1, d01), tab1, chi2r1 = pick_dipole_p(modes, rad), None, np.nan
    else:
        l1, tab1, d01, chi2r1 = None, None, np.nan, np.nan
    sets_["l1"] = l1
    blocks = {l: second_differences(d, l) for l, d in ((0, l0), (2, l2), (1, l1)) if d is not None}
    blocks = {l: b for l, b in blocks.items() if b is not None}
    r = dict(star=star, numax=numax, dnu=rad["dnu"], eps=rad["eps"], alpha=rad["alpha"], rad=rad,
             kappa2=kappa2, d01=d01, chi2r_l1=chi2r1, sets=sets_, tab1=tab1, blocks=blocks,
             n_l0=len(l0["n"]), n_l2=0 if l2 is None else len(l2["n"]), n_l1=0 if l1 is None else len(l1["n"]),
             fits={})
    use = {"all": [0, 2, 1], "l02": [0, 2], "l1": [1]}
    rng = np.random.default_rng(abs(hash(star)) % 2**32)
    for name, ls in use.items():
        bl = [blocks[l] for l in ls if l in blocks]
        if not bl or (name != "all" and not sets) or (name == "l02" and 1 not in blocks) \
                or (name == "l1" and 1 not in blocks):
            continue
        f = glitch_fit(bl, numax, rad["dnu"], n_sim=n_sim if name == "all" else n_sim // 2, rng=rng)
        f.update(numax=numax, dnu=rad["dnu"])
        r["fits"][name] = f
        if name != "all" and "x" in r["fits"].get("all", {}):           # the same G as the joint fit
            fg = glitch_fit(bl, numax, rad["dnu"], x_fixed=r["fits"]["all"]["x"])
            r["fits"][name + "_atG"] = fg
    if "l02" not in r["fits"] and "all" in r["fits"]:
        r["fits"]["l02"] = r["fits"]["all"]                    # no l=1: the l=0,2 fit is the fit
    flags = list(r["fits"].get("all", {}).get("flag", ["few_d2"]))
    if r["fits"].get("all", {}).get("G", 0) > G_LONG:
        flags.append("long_g")
    if np.isfinite(chi2r1) and chi2r1 > L1_CHI2R_MAX:
        flags.append("l1_scatter")
    r["flag"] = ";".join(flags)
    return r


FIT_COLS = ["G", "G_lo", "G_hi", "tau", "amp", "e_amp", "amp_rel", "phi", "e_phi", "A_vrard", "phi_vrard",
            "dchi2", "fap", "detect", "chi2r", "dof", "n_d2", "dchi2_alias"]
ATG_COLS = ["amp", "e_amp", "phi", "e_phi", "dchi2"]          # subsets at the G of the joint fit
RESULT_COLS = (["star", "evo", "numax", "dnu", "eps", "alpha", "kappa2", "d01", "n_l0", "n_l2", "n_l1",
                "l1_used", "chi2r_l1"] + FIT_COLS + [f"l02_{c}" for c in FIT_COLS] + [f"l1_{c}" for c in FIT_COLS]
               + [f"{s}_{c}_atG" for s in ("l02", "l1") for c in ATG_COLS] + ["flag"])


def summary_row(r, evo=None):
    row = {k: r.get(k) for k in ("star", "numax", "dnu", "eps", "alpha", "kappa2", "d01", "n_l0", "n_l2",
                                  "n_l1", "chi2r_l1", "flag")}
    row["evo"], row["l1_used"] = evo, 1 in r["blocks"]
    for name, pre in (("all", ""), ("l02", "l02_"), ("l1", "l1_")):
        f = r["fits"].get(name, {})
        for c in FIT_COLS:
            row[pre + c] = f.get(c, np.nan)
    for s in ("l02", "l1"):
        f = r["fits"].get(s + "_atG", {})
        for c in ATG_COLS:
            row[f"{s}_{c}_atG"] = f.get(c, np.nan)
    return row


# ----------------------------------------------------------------- simulation (tests, injections)

def simulate_modes(numax, dnu, eps=0.15, alpha=0.008, d01=-0.03, r02=0.12, gp=None, glitch=(0.0, 3.0, 0.0),
                   sigma=0.01, n_orders=8, rng=None):
    """Synthetic l=0, 2 (pure p) and l=1 mixed-mode frequencies with a glitch (a [μHz], G, φ).
    l=1 modes: roots of f(ν) = ν_p of their order (m=0 and, if gp['rot'] > 0, m=±1), kept when 1-ζ > 0.1;
    Gaussian errors sigma on every mode."""
    rng = np.random.default_rng(1) if rng is None else rng
    nmax = numax / dnu - eps
    rad = dict(dnu=dnu, eps=eps, alpha=alpha, nmax=nmax)
    a, G, phi = glitch
    g = lambda nu: a * np.cos(2 * np.pi * (nu - numax) / (G * dnu) + phi)
    n = np.arange(int(round(nmax - n_orders / 2)), int(round(nmax + n_orders / 2)))
    rows = []
    for l, k in ((0, 0.0), (2, 1 - r02)):
        nu = radial_freq(n + k, rad)
        rows += [dict(l=l, nu=v + g(v), true=v + g(v)) for v in nu]
    if gp is not None:
        nup = radial_freq(n + 0.5 + d01, rad)
        nup = nup + g(nup)
        grid = np.linspace(nup[0] - 0.5 * dnu, nup[-1] + 0.5 * dnu, 400_000)
        for mm in ((-1, 0, 1) if gp["rot"] > 0 else (0,)):
            f, dfdnu, _ = stretch(grid, mm, gp, rad)
            j = np.clip(np.searchsorted(nup[:-1] + 0.5 * np.diff(nup), f), 0, len(nup) - 1)
            h = f - nup[j]
            i = np.flatnonzero((h[:-1] < 0) & (h[1:] >= 0) & (np.diff(f) < 0.5 * dnu) & (j[:-1] == j[1:]))
            nu = grid[i] - h[i] * (grid[i + 1] - grid[i]) / (h[i + 1] - h[i])
            keep = 1.0 / dfdnu[i] > 0.1
            rows += [dict(l=1, nu=v, true=v) for v in nu[keep]]
    m = pd.DataFrame(rows)
    m["nu"] = m["nu"] + sigma * rng.standard_normal(len(m))
    m["e_nu"], m["amp"] = sigma, 1.0
    return m.sort_values("nu").reset_index(drop=True)


# ----------------------------------------------------------------- plot

L_STYLE = {0: ("C0", "o", r"$\ell=0$"), 2: ("C2", "s", r"$\ell=2$"), 1: ("C3", "^", r"$\ell=1$ (stretched)")}


def plot_star(r, path=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    rad, dnu = r["rad"], r["dnu"]
    # (a) stretched echelle
    a0 = ax[0]
    for l in (0, 2):
        d = r["sets"][f"l{l}"]
        if d is not None:
            a0.scatter(d["nu"] % dnu, d["nu"], color=L_STYLE[l][0], marker=L_STYLE[l][1], s=30, label=L_STYLE[l][2],
                       zorder=3)
    t = r["tab1"]
    if t is not None and len(t):
        sc = a0.scatter(t["f"] % dnu, t["nu"], c=np.log10(t["dfdnu"]), cmap="Reds_r", vmin=0, vmax=1.5, s=12,
                        marker="^", alpha=np.where(t["used"], 1.0, 0.3), label=r"$\ell=1$ mixed, $f$")
        a0.scatter(t["nu"] % dnu, t["nu"], color="0.7", s=6, marker="^", zorder=1)
        fig.colorbar(sc, ax=a0, label=r"$\log_{10}\, df/d\nu \approx -\log_{10}(1-\zeta)$", pad=0.01)
    d = r["sets"]["l1"]
    if d is not None:
        a0.scatter(d["nu"] % dnu, d["nu"], facecolor="none", edgecolor="k", marker="D", s=40,
                   label=r"$\nu_{p}$ ($\ell=1$, per order)", zorder=4)
    a0.set_xlim(0, dnu)
    a0.set_xlabel(r"$\nu$ (or $f$) mod $\Delta\nu$ [$\mu$Hz]")
    a0.set_ylabel(r"$\nu$ [$\mu$Hz]")
    a0.legend(fontsize=7, loc="upper left", frameon=False)
    # (b) second differences
    a1 = ax[1]
    f = r["fits"].get("all", {})
    k = 0
    for l, b in r["blocks"].items():
        col, mk, lab = L_STYLE[l]
        if l == 1 and r["tab1"] is None:
            lab = r"$\ell=1$ (p-like)"
        a1.errorbar(b["trip"][:, 1], b["d2"], yerr=np.sqrt(np.diag(b["cov"])), fmt=mk, color=col, ms=5,
                    label=lab, capsize=0)
        if "G" in f:
            nu = np.linspace(b["trip"].min(), b["trip"].max(), 300)
            dl = np.interp(nu, b["trip"][:, 1], b["trip"][:, 2] - b["trip"][:, 1])
            dm = np.interp(nu, b["trip"][:, 1], b["trip"][:, 1] - b["trip"][:, 0])
            gm = glitch_model(f, nu - dm) - 2 * glitch_model(f, nu) + glitch_model(f, nu + dl)
            j = f["ls"].index(l)
            smooth = f["beta"][j] + f["beta"][len(f["ls"])] * (nu - r["numax"]) / dnu
            a1.plot(nu, smooth + gm, color=col, lw=1)
        k += 1
    a1.set_xlabel(r"$\nu$ [$\mu$Hz]")
    a1.set_ylabel(r"$\delta^2\nu = \nu_{n-1} - 2\nu_n + \nu_{n+1}$ [$\mu$Hz]")
    a1.legend(fontsize=8, frameon=False)
    # (c) periodogram
    a2 = ax[2]
    for name, col in (("all", "k"), ("l02", "C0"), ("l1", "C3")):
        g = r["fits"].get(name, {})
        if "profile" in g and (name == "all" or g is not f):
            a2.plot(1 / g["x_grid"], g["profile"], color=col, lw=1.2 if name == "all" else 0.8,
                    label={"all": "all degrees", "l02": r"$\ell=0,2$", "l1": r"$\ell=1$"}[name])
    if "fap_level" in f:
        a2.axhline(f["fap_level"], color="0.5", ls="--", lw=0.8, label=f"FAP {FAP_DETECT:g}")
    a2.set_xscale("log")
    a2.set_xlabel(r"glitch period $G$ [radial orders]")
    a2.set_ylabel(r"$\Delta\chi^2$")
    if a2.get_legend_handles_labels()[0]:
        a2.legend(fontsize=8, frameon=False)
    ttl = f"{r['star']}  νmax {r['numax']:.1f}  Δν {dnu:.3f} μHz"
    if "G" in f:
        ttl += (f"   G {f['G']:.2f}  a {f['amp']*1e3:.0f}±{f['e_amp']*1e3:.0f} nHz  φ {f['phi']:.2f}  "
                f"Δχ² {f['dchi2']:.1f}  fap {f['fap']:.3g}")
    fig.suptitle(ttl + (f"   [{r['flag']}]" if r["flag"] else ""), fontsize=10)
    if path:
        fig.savefig(path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------- batch

def _one(job):
    import time
    t0 = time.time()
    try:
        if job["format"] == "abba":
            head, modes = read_abba(job["path"])
        else:
            head, modes = {}, read_table(job["path"], job.get("min_dlnl"))
        numax, dnu = job.get("numax") or head["numax"], job.get("dnu") or head["dnu"]
        r = fit_star(modes, numax, dnu, gp=job.get("gp"), star=job["star"], n_sim=job.get("n_sim", N_SIM),
                     l1_as_p=job.get("l1_as_p", False))
        if job.get("plot_path"):
            plot_star(r, job["plot_path"])
        row = summary_row(r, evo=head.get("evo"))
        msg = (f"{job['star']}: n0/n2/n1 {r['n_l0']}/{r['n_l2']}/{r['n_l1']}, G {row['G']:.2f}, "
               f"a {row['amp']*1e3:.0f} nHz, fap {row['fap']:.3g} {r['flag']}  [{time.time() - t0:.2f} s]")
        return row, msg
    except Exception as ex:                       # noqa: BLE001
        return None, f"{job['star']}: failed ({type(ex).__name__}: {ex})"


def main():
    from . import batch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--stars-file", default=None)
    p.add_argument("--modes-dir", required=True)
    p.add_argument("--format", choices=("abba", "peakbag", "csv"), default="abba")
    p.add_argument("--global-csv", default=None, help="star, numax, dnu (peakbag / csv formats)")
    p.add_argument("--gparams", default=None, help="Li+24 lig2024.csv or soloist gmodes_fits.csv (l=1 modes)")
    p.add_argument("--evo", type=int, default=None, help="ABBA evo code to keep (0 RGB, 1 RC, 2 2nd clump, 3 AGB)")
    p.add_argument("--require-l1", action="store_true", help="only stars with mixed-mode parameters")
    p.add_argument("--l1-as-p", action="store_true",
                   help="stars without mixed-mode parameters: strongest l=1 mode per order taken as the p mode")
    p.add_argument("--n-sim", type=int, default=N_SIM)
    p.add_argument("--min-dlnl", type=float, default=None,
                   help="peakbag format: modes with dlnL >= this instead of the detected ones")
    p.add_argument("--out", default="pmode_glitch")
    p.add_argument("--plot-dir", default=None)
    p.add_argument("-o", "--output", default=None, help="figure file (single star)")
    p.add_argument("-j", "--jobs", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    md = Path(args.modes_dir).expanduser()
    if args.format == "abba":
        files = {f"KIC{int(f.name.split('.')[0])}": f for f in md.glob("*.modes.dat")}
    elif args.format == "peakbag":
        files = {f.parent.name: f for f in md.glob("*/modes_freqs.csv")}
    else:
        files = {f.stem: f for f in md.glob("*.csv")}
    glob_ = pd.read_csv(args.global_csv).set_index("star") if args.global_csv else None
    gp = load_gparams(Path(args.gparams).expanduser()) if args.gparams else None
    names = [batch.star_name(s) for s in args.stars]
    if args.stars_file:
        names += [batch.star_name(s) for s in Path(args.stars_file).read_text().split() if s.strip()]
    sel = sorted(files) if args.all else [s for s in names if s in files]
    if args.evo is not None and args.format == "abba":
        summ = md.parent / "summary.dat"
        if summ.exists():
            s = pd.read_csv(summ, sep=";")
            ok = set("KIC" + s.loc[s["evo"] == args.evo, "KIC"].astype(str))
        else:
            ok = {k for k in sel if read_abba(files[k])[0]["evo"] == args.evo}
        sel = [k for k in sel if k in ok]
    if args.require_l1 and gp is not None:
        sel = [k for k in sel if k in gp.index]
    if args.limit:
        sel = sel[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_dir:
        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in sel:
        j = dict(star=s, path=str(files[s]), format=args.format, n_sim=args.n_sim, l1_as_p=args.l1_as_p,
                 min_dlnl=args.min_dlnl,
                 gp=gp.loc[s].to_dict() if gp is not None and s in gp.index else None,
                 plot_path=(str(Path(args.plot_dir) / f"{s}.png") if args.plot_dir
                            else (args.output if len(sel) == 1 else None)))
        if glob_ is not None and s in glob_.index:
            j.update(numax=float(glob_.loc[s, "numax"]), dnu=float(glob_.loc[s, "dnu"]))
        jobs.append(j)
    print(f"{len(jobs)} stars to fit", flush=True)
    csv_path = out / "pmode_glitch_fits.csv"
    rows, failed, dt = batch.run(_one, jobs, args.jobs,
                                 save=lambda rows: batch.merge_csv(csv_path, rows, RESULT_COLS, sort="numax"),
                                 every=100)
    batch.report(len(jobs), rows, failed, dt, args.jobs, csv_path)


if __name__ == "__main__":
    main()
