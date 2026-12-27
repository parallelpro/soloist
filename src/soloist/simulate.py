"""Simulated spectra with known modes.

Workflow: not part of a run. The tests and the injection tests fit these spectra and compare the result with the modes
that were put in.

    giant()      red giant: l = 0, 2 and 3 on a regular pattern, mixed l = 1 modes with rotation
    subgiant()   subgiant: acoustic l = 1 modes coupled to a few gravity modes
"""
import numpy as np
import pandas as pd

PRED_GRID_MAX = 2_000_000  # cap on the frequency grid of predict_modes (memory: numax ≲ 2 μHz)
PRED_FMIN_FRAC = 0.05      # ... whose lowest frequency is then at least this fraction of the highest


def alpha_mosser(dnu):
    """Curvature of the radial ridge of a giant with this Δν (Mosser et al. 2013)."""
    return 0.015 * dnu ** -0.32


def _smooth_order(nu, rad):
    """radial_order without the corrections by measured modes."""
    y = nu / rad["dnu"] - rad["eps"] - rad["nmax"]
    root = np.sqrt(np.clip(1.0 + 2.0 * rad["alpha"] * y, 0.05, None))
    return rad["nmax"] + 2.0 * y / (1.0 + root), 1.0 / (rad["dnu"] * root)


def radial_order(nu, rad):
    """Radial order n as a continuous function of frequency, and its derivative dn/dν.

    rad has the pattern of the radial modes: dnu, eps, alpha (curvature) and nmax (order at νmax), so that
    ν(n) = Δν (n + ε + α/2 (n - nmax)²). It may also have the frequencies f0 of measured radial modes and their distances r0
    from the pattern. The order is then corrected by r0, interpolated between the modes, and is an integer at each of them.
    """
    n, dn = _smooth_order(nu, rad)
    if rad.get("f0") is not None and len(rad["f0"]):
        n = n - np.interp(nu, rad["f0"], rad["r0"]) * dn
    return n, dn


def _g(ns, q, d01):
    """arctan(q / tan Θp) / π, up to an integer. Θp is the phase of the acoustic modes."""
    th = np.pi * (ns - 0.5 - d01)
    return np.arctan2(q * np.cos(th), np.sin(th)) / np.pi


def tau_phase(nu, ns, theta):
    """Stretched period τ / ΔΠ1 - ε_g in cycles. It is an integer at every mixed mode with m = 0."""
    dpi, eps_g, q, d01 = theta[:4]
    return 1e6 / nu / dpi + _g(ns, q, d01) - eps_g


def predict_modes(theta, rad, fmin, fmax, oversample=40):
    """Frequencies of the mixed l = 1 modes with m = -1, 0 and 1 between fmin and fmax, from the asymptotic relation.

    theta is (ΔΠ1 in s, ε_g, q, δν01 / Δν, rotational splitting in μHz), rad the radial pattern as in radial_order.
    Returns a table with l, m, n_p, n_g, nu in μHz and zeta.
    """
    dpi, eps_g, q, d01, rot = theta[:5]
    step = min(dpi * fmin ** 2 * 1e-6 / oversample,        # << mixed-mode spacing
               0.002 * rad["dnu"])
    if fmin > 0 and (fmax - fmin) / step <= PRED_GRID_MAX:
        nu = np.arange(fmin, fmax, step)
    else:
        # the window reaches (almost) 0 μHz (numax ≲ 2 μHz): a uniform grid at the spacing of
        # the lowest frequency would need ~1e9-1e11 points (tens of GB). Use a grid uniform in
        # period (step ΔΠ1/oversample, coarsened to PRED_GRID_MAX points) plus 0.002 Δν steps.
        fmin = max(fmin, PRED_FMIN_FRAC * fmax)
        p_step = max(dpi / oversample, 1e6 * (1.0 / fmin - 1.0 / fmax) / PRED_GRID_MAX)
        nu = np.unique(np.r_[1e6 / np.arange(1e6 / fmax, 1e6 / fmin, p_step)[::-1],
                             np.arange(fmin, fmax, 0.002 * rad["dnu"])])
    ns, dns = radial_order(nu, rad)
    th = np.pi * (ns - 0.5 - d01)
    zeta = 1.0 / (1.0 + dpi * nu ** 2 * 1e-6 * dns * q / (np.sin(th) ** 2 + q ** 2 * np.cos(th) ** 2))
    base = tau_phase(nu, ns, theta)
    rows = []
    for m in (-1, 0, 1):
        phi = base + m * rot * 1e6 / nu ** 2 / dpi            # decreasing, +1 jumps at p modes
        beyond = nu ** 2 * (1 / (nu - m * rot) - 1 / nu) - m * rot  # a g mode at ν - m δν has the period 1 / (ν - m δν)
        phi = phi + beyond * 1e6 / nu ** 2 / dpi
        k = np.floor(phi)
        i = np.flatnonzero((k[1:] < k[:-1]) & (phi[1:] < phi[:-1]))
        f = nu[i] + (nu[i + 1] - nu[i]) * (phi[i] - k[i]) / (phi[i] - phi[i + 1])
        n_g = np.round(1e6 / f / dpi - eps_g).astype(int)   # nearest pure g mode
        n_p = np.round(np.interp(f, nu, ns) - 0.5 - d01).astype(int)
        for fi, ng, npp, z in zip(f, n_g, n_p, np.interp(f, nu, zeta)):
            rows.append(dict(l=1, m=m, n_p=int(npp), n_g=-int(ng), nu=float(fi), zeta=float(z)))
    return pd.DataFrame(rows).sort_values("nu").reset_index(drop=True)


def giant(seed=0, numax=93.65, dnu=8.631, eps=1.2, d02=1.14, dpi=80.0, q=0.14, rot=0.0, incl=0.0, eps_g=0.75,
             gamma0=0.13, h0=40.0, res=0.00868, v3=0.06):
    """Simulate the spectrum of a red giant.

    Radial pattern   numax, dnu, eps, d02 (δν02 in μHz)
    Mixed modes      dpi (ΔΠ1 in s; 0 gives one acoustic dipole mode per order), q, eps_g, rot (splitting in μHz), incl (deg)
    Power            h0: S/B height of the radial mode at νmax, below a Gaussian envelope. v3: power of l = 3 over that of l = 0
    Widths           gamma0 for l = 0, growing by 30% over 3 Δν; 1.2 gamma0 for l = 2; gamma0 (1 - ζ) for mixed modes
    Data             res: frequency resolution in μHz. seed: random numbers of the noise

    The spectrum is computed on a grid five times finer, convolved with the sinc² window of the observing time, and
    multiplied by χ² noise with 2 degrees of freedom.

    Returns (frequencies, S/B, table of the injected modes, table of all predicted l = 1 modes or None). `height` in the
    table of modes is the height at this resolution.
    """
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


def coupled(nu_pi, nu_g, delta):
    """Frequencies and ζ of the mixed modes that result from coupling acoustic modes to gravity modes.

    nu_pi (..., K) are the uncoupled acoustic frequencies, nu_g (..., J) those of the gravity modes, and delta (..., J) the
    coupling strengths in μHz. The mixed modes are the square roots of the eigenvalues of

        | diag(ν_π²)   C          |        C_kj = δ_j ν_γ,j
        | C^T          diag(ν_γ²) |

    δ_j is the smallest distance between the two branches of an avoided crossing (Deheuvels & Michel 2010; Benomar et al.
    2012). Returns the frequencies (..., K + J) in ascending order, and ζ, the share of the gravity modes in each mode.
    """
    nu_pi, nu_g, delta = np.atleast_1d(nu_pi), np.atleast_1d(nu_g), np.atleast_1d(delta)
    K, J = nu_pi.shape[-1], nu_g.shape[-1]
    shape = np.broadcast_shapes(nu_pi.shape[:-1], nu_g.shape[:-1])
    A = np.zeros(shape + (K + J, K + J))
    i = np.arange(K)
    A[..., i, i] = nu_pi ** 2
    for j in range(J):
        A[..., K + j, K + j] = nu_g[..., j] ** 2
        c = np.broadcast_to(delta[..., j] * nu_g[..., j], shape)[..., None]
        A[..., :K, K + j] = c
        A[..., K + j, :K] = c
    w, v = np.linalg.eigh(A)
    return np.sqrt(np.clip(w, 0.0, None)), np.sum(v[..., K:, :] ** 2, axis=-2)


def subgiant(seed=0, numax=1000.0, dnu=55.0, eps=1.3, d02=4.5, d01=2.0, nu_g=(), coup=(), gamma=1.2, height=25.0,
             res=0.03, n_orders=5):
    """Simulate the S/B spectrum of a subgiant.

    l = 0 and 2 lie on the regular pattern. The l = 1 modes of this pattern are coupled to gravity modes at nu_g with the
    strengths coup, both in μHz (see coupled), and have the width gamma (1 - ζ). The visibilities are 1, 1.5 and 0.5 for
    l = 0, 1 and 2, the envelope is Gaussian and the noise χ² with 2 degrees of freedom.
    Returns (frequencies, S/B, table of the modes with l, nu and zeta).
    """
    rng = np.random.default_rng(seed)
    env = 0.66 * numax ** 0.88 / 2.355
    n0 = int(round(numax / dnu - eps))
    nu = np.arange(numax - (n_orders + 1.5) * dnu, numax + (n_orders + 1.5) * dnu, res)
    n = np.arange(n0 - n_orders - 3, n0 + n_orders + 4)
    f0 = (n + eps) * dnu
    f1, zeta = coupled(f0 + 0.5 * dnu - d01, np.asarray(nu_g, float), np.asarray(coup, float)) if len(nu_g) \
        else (f0 + 0.5 * dnu - d01, np.zeros(len(n)))
    m = np.ones(len(nu))
    rows = []
    for l, fs, v, z in ((0, f0, 1.0, np.zeros(len(n))), (2, f0 - d02, 0.5, np.zeros(len(n))), (1, f1, 1.5, zeta)):
        for f, zz in zip(fs, z):
            G = gamma * (1.0 - zz)
            H = height * v * np.exp(-0.5 * ((f - numax) / env) ** 2) * G / (G + res)
            m += H / (1.0 + 4.0 * ((nu - f) / (G + res)) ** 2)
            rows.append(dict(l=l, nu=f, zeta=zz))
    return nu, m * rng.exponential(1.0, len(nu)), pd.DataFrame(rows)
