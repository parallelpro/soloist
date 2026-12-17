"""Simulated spectra with known modes, for tests and injection tests.

    giant()      red giant: l=0, 2, 3 on the pattern, mixed l=1 modes of soloist.gmodes.predict_modes with rotation
    dwarf()      main-sequence star: l=0, 1, 2 multiplets with one splitting and one inclination
    subgiant()   p modes coupled to a few g modes (soloist.crossings.simulate)
"""
import numpy as np
import pandas as pd


def giant(seed=0, numax=93.65, dnu=8.631, eps=1.2, d02=1.14, dpi=80.0, q=0.14, rot=0.0, incl=0.0, eps_g=0.75,
             gamma0=0.13, h0=40.0, res=0.00868, v3=0.06):
    """A red-giant spectrum with known modes.

    l=0, 2, 3 on the asymptotic pattern, heights following a Gaussian envelope (h0 = S/B height of the radial
    mode at νmax), widths gamma0 (l=0; rising by 30% per 3 Δν), 1.2 gamma0 (l=2), l=3 with v3 times the radial power
    (v3 = 0: none); l=1 mixed modes at the
    frequencies of soloist.gmodes.predict_modes(ΔΠ1 = dpi, q, δν_rot = rot, ...) with Γ = gamma0 (1 - ζ), power
    ∝ (1 - ζ) and the visibilities of the inclination (dpi = 0: one p-like dipole mode per order instead).
    The limit spectrum is computed on a 5 times finer grid, convolved with the sinc² window of a series of
    length 1 / res and multiplied by χ² (2 dof) noise. Returns (nu, S/B, injected modes: DataFrame l, m, fc,
    gamma, power, height [as seen in the spectrum], predicted l=1 list or None)."""
    from .gmodes import alpha_mosser, predict_modes
    rng = np.random.default_rng(seed)
    nu = res * np.arange(1, int((numax + 7 * dnu) / res))
    rad = dict(dnu=dnu, eps=eps, alpha=alpha_mosser(dnu), nmax=numax / dnu - eps, f0=None, r0=None)
    sig = 0.66 * numax ** 0.88 / 2.355
    power0 = lambda f: 0.5 * np.pi * h0 * np.exp(-0.5 * ((f - numax) / sig) ** 2) * gamma0
    n = np.arange(max(int(rad["nmax"]) - 6, 1), int(rad["nmax"]) + 7)
    f0 = dnu * (n + eps + 0.5 * rad["alpha"] * (n - rad["nmax"]) ** 2)
    rows = []
    for f in f0:
        g = gamma0 * (1.0 + 0.3 * (f - numax) / (3.0 * dnu))
        rows += [dict(l=0, m=0, fc=f, gamma=g, power=power0(f)),
                 dict(l=2, m=0, fc=f - d02, gamma=1.2 * g, power=0.6 * power0(f - d02)),
                 dict(l=3, m=0, fc=f + 0.21 * dnu, gamma=g, power=v3 * power0(f))][:3 if v3 > 0 else 2]
    pred = None
    if dpi:
        pred = predict_modes([dpi, eps_g, q, 0.0, rot], rad, max(numax - 5.0 * dnu, 2 * res), numax + 5.0 * dnu)
        ci = np.cos(np.radians(incl)) ** 2
        vis = np.where(pred.m == 0, ci, 0.5 * (1 - ci)) if rot > 0 else np.where(pred.m == 0, 1.0, 0.0)
        rows += [dict(l=1, m=r.m, fc=r.nu, gamma=gamma0 * (1 - r.zeta), power=1.5 * power0(r.nu) * (1 - r.zeta) * v)
                 for r, v in zip(pred.itertuples(), vis) if v > 0]
    else:
        rows += [dict(l=1, m=0, fc=f + 0.5 * dnu, gamma=1.5 * gamma0, power=1.2 * power0(f + 0.5 * dnu)) for f in f0]
    truth = pd.DataFrame(rows)
    truth = truth[truth.fc > 4 * res].reset_index(drop=True)
    truth["height"] = (2.0 / np.pi) * truth.power / (truth.gamma + res)
    over = 5
    fine = res / over * np.arange(1, len(nu) * over + over)
    lim = np.ones_like(fine)
    for r in truth.itertuples():
        lim += (2.0 / np.pi) * r.power / r.gamma / (1.0 + 4.0 * ((fine - r.fc) / r.gamma) ** 2)
    ker = np.sinc(np.arange(-8 * over, 8 * over + 1) / over) ** 2
    lim = np.convolve(lim, ker / ker.sum(), mode="same")
    return nu, lim[over - 1::over][:len(nu)] * rng.exponential(1.0, len(nu)), truth, pred


def dwarf(seed=0, numax=2000.0, dnu=100.0, eps=1.4, d02=7.0, d01=3.0, incl=60.0, split=1.0, gamma=1.5,
             height=20.0, res=0.0108, n_orders=6, env=None):
    """S/B spectrum of a main-sequence star: l=0, 1, 2 multiplets in a Gaussian envelope, χ² (2 dof) noise.
    ν_n0 = (n + eps) Δν, ν_n1 = ν_n0 + Δν / 2 - d01, ν_n2 = ν_n0 - d02; Γ = gamma at νmax, rising as (ν / νmax)⁴
    (floor 0.4 gamma); height = S/B of the radial mode at νmax; visibilities 1, 1.5, 0.5.
    Returns nu, snr, truth (DataFrame: l, n, nu, gamma, power)."""
    rng = np.random.default_rng(seed)
    env = 0.66 * numax ** 0.88 / 2.355 if env is None else env
    n0 = int(round(numax / dnu - eps))
    nu = np.arange(numax - (n_orders + 1.5) * dnu, numax + (n_orders + 1.5) * dnu, res)
    m = np.ones(len(nu))
    c = np.cos(np.radians(incl)) ** 2
    rows = []
    for n in range(n0 - n_orders, n0 + n_orders + 1):
        f0 = (n + eps) * dnu
        for l, f, v in ((0, f0, 1.0), (1, f0 + 0.5 * dnu - d01, 1.5), (2, f0 - d02, 0.5)):
            G = gamma * max((f / numax) ** 4, 0.4)
            H = height * v * np.exp(-0.5 * ((f - numax) / env) ** 2)
            Pw = 0.5 * np.pi * H * G
            for mm in range(-l, l + 1):
                x = (nu - f - mm * split) * 2.0 / G
                m += float(_share(l, mm, c)) * H / (1.0 + x * x)
            rows.append(dict(l=l, n=n, nu=f, gamma=G, power=Pw))
    return nu, m * rng.exponential(1.0, len(nu)), pd.DataFrame(rows)


def _share(l, m, c):
    from .peakbag.rotgrid import vis
    return vis(l, m, c)


def subgiant(*args, **kw):
    """soloist.crossings.simulate: p modes coupled to g modes at given frequencies."""
    from .crossings import simulate
    return simulate(*args, **kw)
