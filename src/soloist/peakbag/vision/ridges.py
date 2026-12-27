"""Find the radial ridges that a spectrum can have, the most likely one first.

Workflow: Level 0. starts.py calls `search` first, everything else builds on the ridge.

The image search (echelle.find) proposes up to 14 ridges. One trained forest ranks them by the look of their folded images, another
reads the small separation δν02 (forests.py). The best different ones are then moved onto the light of their l = 0 and l = 2 modes.
In the end the likelihood of the fits decides between them, not this ranking.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .echelle import find, half_width, same_ridge
from .forests import forests
from .period import pixels

MOST = 4  # ridges of one star
PASSES = 11  # updates of a ridge at most


def search(f, y, v):
    """Ridges as dictionaries of dnu, eps, curvature, d02 and the dipole offset d01. Empty if no ridge is visible.

    f and y are the bins of the window around νmax (fitting.window).
    """
    found, features = find(f, y, v)
    if found[0]["amplitude"] <= 0:
        return []
    trees = forests()
    chosen = []
    for i in np.argsort(-trees["rank"].predict(features)):
        if not any(same_ridge(found[i], found[j], v) for j in chosen):
            chosen.append(i)
        if len(chosen) == MOST:
            break
    out = []
    for i, d02 in zip(chosen, trees["d02"].predict(features[chosen]), strict=True):
        start = {k: float(found[i][k]) for k in ("dnu", "eps", "curvature")} | {"d02": float(found[i]["dnu"] * d02)}
        p = refine(f, y, v, start)
        p["d01"] = dipoles(f, y, v, p, float(found[i]["d01"]))
        if not any(same_ridge(p, q, v) for q in out):
            out.append(p)
    return out


def refine(f, y, v, start):
    """Repeat the update of a ridge until its curvature settles. It stays the same ridge.

    The image search tries only four curvatures, and one update covers a small part of the way from there. Against the radial modes of
    99 detailed fits of dwarfs and subgiants, one update leaves a median curvature of 0.0046 above νmax = 1500 μHz, where the modes have
    0.0026. With more than PASSES updates the blended l = 0 and 2 ridges of hot stars drift.

    Tried and not adopted: holding the curvature near its usual value. Below νmax = 60 μHz, 119 instead of 139 of 853 starts are then
    off by more than 2% in Δν, but the fits that follow are no better. In 260 other giants 16 gain more than 5 in score and 13 lose as
    much, and the scatter of Δν against Yu et al. (2018) is the same.
    """
    p = start
    for _ in range(PASSES):
        new = _update(f, y, v, p)
        if not new or p is not start and not same_ridge(start, new, v):
            break
        settled = p is not start and abs(new["curvature"] - p["curvature"]) < 2e-5
        p = new
        if settled:
            break
    return p


def dipoles(f, y, v, ridge, d01):
    """Move the dipole offset onto the light around it. Without enough light it stays."""
    _, phase, weight = pixels(f, y, v, ridge)
    new = d01
    for width in (0.036, 0.022, 0.013):
        light = weight * np.exp(-0.5 * ((phase - 0.5 - new) / width) ** 2)
        if light.sum() < 1:
            return d01
        new = float(np.clip(np.average(phase - 0.5, weights=light), d01 - 0.04, d01 + 0.04))
    return new


def _update(f, y, v, p):
    """Move a ridge onto the maxima of the smoothed light around it. None without enough light.

    In every order, Gaussian patches that become narrower follow the l = 0 and l = 2 modes. Three common coefficients move all orders at
    once, and a fourth moves the quadrupole ridge.
    """
    d, alpha, sep = p["dnu"], p["curvature"], p["d02"] / p["dnu"]
    n0 = round(v / d - p["eps"])
    a = d * (n0 + p["eps"])
    n = np.arange(np.floor((f[0] - a) / d) - 2, np.ceil((f[-1] - a) / d) + 3)
    l2 = np.repeat([0.0, 1.0], len(n))
    t = np.tile(n, 2) - l2 * sep
    z = t + 0.5 * alpha * t * t
    design = np.column_stack([np.ones_like(t), t, 0.5 * t * t, -l2 * (1 + alpha * t)])
    delta = np.linspace(-0.065, 0.065, 53)
    coords = a + d * (z[:, None] + delta)
    step = max(0.75, 0.003 * d / np.median(np.diff(f)))
    smooth = gaussian_filter1d(np.clip(y, 0, max(10, np.quantile(y, 0.9999))), step)
    signal = np.maximum(np.interp(coords, f, smooth, left=0, right=0) - 1, 0)
    flux = np.sqrt(signal)
    weights = np.exp(-1.5 * ((a + d * z - v) / half_width(v)) ** 2) * (1 - 0.45 * l2)
    weights *= (coords[:, 0] >= f[0]) & (coords[:, -1] <= f[-1])
    if np.sum((l2 == 0) & (signal.max(1) > 0) & (weights > 0)) < 3:
        return {}
    move = np.zeros(4)
    bounds = np.array([0.026, 0.010, 0.006, 0.015])
    for width in (0.019, 0.016, 0.012, 0.009, 0.007):
        shift = design @ move
        radius = min(width, 0.28 * sep)
        kernel = np.exp(-0.5 * ((delta - shift[:, None]) / max(0.005, radius)) ** 2)
        light = kernel * flux
        w = light.sum(1) * weights
        if not w.sum():
            return {}
        regularizer = np.diag((width / bounds) ** 2) * w.sum() * 0.025
        move = np.linalg.solve(
            design.T @ (w[:, None] * design) + regularizer,
            design.T @ (weights * (light @ delta)),
        )
        move = np.clip(move, -bounds, bounds)
    dnu = d * (1 + move[1])
    a += d * move[0]
    c = 0.5 * d * (alpha + move[2])
    # The curvature refers to the radial order nearest νmax, which can change.
    change = round((v - a) / dnu)
    a += change * (dnu + c * change)
    dnu += 2 * c * change
    if 4 * abs(c) * max(abs(f[0] - a), abs(f[-1] - a)) >= 0.95 * dnu**2:
        return {}
    return {
        "dnu": float(dnu),
        "eps": float(a / dnu - n0 - change),
        "curvature": float(2 * c / dnu),
        "d02": float(dnu * np.clip(sep + move[3], 0.03, 0.21)),
    }
