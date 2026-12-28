"""Find period spacings by folding the light between the l = 0 and l = 2 ridges.

Workflow: Level 0. combs.py uses it in the clump, and starts.py for subgiants with many gravity modes.

The bright pixels are folded in stretched periods, with many trial spacings, couplings and dipole offsets. Where a spacing puts the
light on one upright ridge, its circular moments show a strong concentration. No peaks are detected and no profiles fitted.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

SHORTEST, LONGEST = 55.0, 1600.0  # trial spacings in seconds
POINTS = 192  # that sample the light
THIN = 0.48  # weight of the second moment, which rewards thin ridges


def pixels(f, y, v, ridge):
    """Points that sample the light in the dipole band evenly: periods, acoustic phases and weights.

    A broad feature counts by its area.
    """
    d, sep = ridge["dnu"], ridge["d02"] / ridge["dnu"]
    z = f / d - (round(v / d - ridge["eps"]) + ridge["eps"])
    phase = (2 * z / (1 + np.sqrt(np.maximum(0.06, 1 + 2 * ridge["curvature"] * z)))) % 1.0
    df = np.median(np.diff(f))
    sigma = max(0.8, 0.003 * d / df if d > 25 else 0.55)
    excess = (gaussian_filter1d(y, sigma) - 1) * np.sqrt(2 * np.sqrt(np.pi) * sigma)
    # Less contrast where modes are dense, so that a few broad features do not wash out the ridge.
    level, power = (3.0, 0.55) if d <= 25 else (2.5, 1.15)
    light = np.clip(excess - level, 0, 100) ** power * ((phase > 0.16) & (phase < min(0.80, 0.94 - sep)))
    total = np.cumsum(light)
    if total[-1] <= 0 or total[-1] < 4 * light.max():
        return (np.empty(0),) * 3
    k = np.searchsorted(total, (np.arange(POINTS) + 0.5) * (total[-1] / POINTS))
    k, weight = np.unique(k, return_counts=True)
    return 1e6 / f[k], phase[k], weight.astype(float)


def spacings(f, y, v, ridge, limit):
    """The spacings with the strongest concentration on a ridge, the best first, as dictionaries of dpi, eps_g, q and d01."""
    period, phase, weight = pixels(f, y, v, ridge)
    if len(period) < 4:
        return []
    q, d01 = (a.ravel() for a in np.meshgrid([0.085, 0.13, 0.18, 0.245, 0.33, 0.45], np.arange(-0.075, 0.076, 0.01875)))
    # Shift of the gravity phase by the coupling at the distance of a point from the dipole ridge.
    angle = np.pi * (phase - 0.5 - d01[:, None])
    shift = np.arctan2(q[:, None] * np.cos(angle), np.sin(angle)) / np.pi
    # Bound the phase slip across the visible part of the comb.
    span = np.ptp(period)
    low = max(SHORTEST, 0.72 * span / 11) if ridge["dnu"] > 25 else SHORTEST
    high = min(float(period.max()), LONGEST)
    if low >= high:
        return []
    n = int(np.clip(np.ceil(span * (1 / low - 1 / high) / 0.095), 96, 2400))
    rate = np.linspace(1 / high, 1 / low, n)
    turn = np.exp(2j * np.pi * np.outer(rate, period)).astype("complex64")
    comb = np.exp(2j * np.pi * shift.T).astype("complex64")
    weight = weight.astype("f")[:, None]
    first = turn @ (comb * weight)
    second = (turn * turn) @ ((comb * comb) * weight)
    norm = np.abs(first)
    score = norm + THIN * (second * (np.conj(first) / np.maximum(norm, 1e-6)) ** 2).real
    column = score.argmax(axis=1)
    best = score[np.arange(n), column]
    peaks = np.flatnonzero(best == maximum_filter1d(best, 5))
    out = []
    for i in peaks[np.argsort(-best[peaks])]:
        dpi, j = 1 / rate[i], column[i]
        if any(abs(np.log(dpi / a["dpi"])) < 0.015 for a in out):
            continue
        out.append({"dpi": float(dpi), "eps_g": float(np.angle(first[i, j]) / (2 * np.pi) % 1),
                    "q": float(q[j]), "d01": float(d01[j])})
        if len(out) == limit:
            break
    return out
