"""Find the radial ridge in echelle images of the spectrum.

Workflow: the first step of Level 0. ridges.py calls `find`, ranks the ridges with a trained forest and refines them.

The first pass adds up the brightness along curved ridges in many echelle images, each with another Δν. The second pass looks at
narrow and broad patches around the best ones. No modes are listed, and no profiles, amplitudes or widths are fitted. Frequencies
are in μHz and phases in cycles.
"""

from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter, maximum_filter1d

from ...envelope.locate import dnu_scaling

N = 128
K = 14
PHASE = np.arange(-N // 2, N // 2) / N
CURVATURES = -0.005, 0.005, 0.015, 0.025
RADIAL = 32  # column of the radial ridge in a rectified image
RECTIFIED = np.arange(-RADIAL, N - RADIAL) / N


def half_width(v):
    """Half-width in μHz of the interval around νmax that is searched and fitted."""
    if not np.isfinite(v) or v <= 0:
        raise ValueError("expected positive numax")
    d = dnu_scaling(v)
    return float(min(0.65 * v, np.clip(0.825 * v**0.88, 4.5 * d, 8 * d)))


def usual_eps(dnu):
    """The usual ε of a star with this Δν (μHz)."""
    return np.where(dnu > 25, 1.28, 0.61 + 0.625 * np.log10(dnu))


def mean(x, mask):
    """Mean over axis 1 of the values that the mask keeps."""
    return np.where(mask, x, 0).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)


def spread(x, mask):
    """Standard deviation over axis 1 of the values that the mask keeps."""
    return np.sqrt(mean((x - mean(x, mask)[:, None]) ** 2, mask))


def distance(a, b, v):
    """Distance of two radial ridges at νmax, in orders, and of their spacings, in ln Δν."""
    dp = v * (1 / a["dnu"] - 1 / b["dnu"]) - a["eps"] + b["eps"]
    return abs(dp - round(dp)), abs(np.log(a["dnu"] / b["dnu"]))


def same_ridge(a, b, v):
    """Whether two patterns are one ridge, so that fits from both would end at the same place."""
    phase, spacing = distance(a, b, v)
    return phase < 0.085 and spacing < 0.023


def sample(a, z):
    """Values of a at the fractional indices z, by linear interpolation. Zero outside."""
    i = np.floor(z).astype(int)
    j = np.clip(i, 0, len(a) - 2)
    return np.where((i >= 0) & (i < len(a) - 1), a[j] + (a[j + 1] - a[j]) * (z - i), 0)


class Image(NamedTuple):
    """Brightness on a regular frequency axis around v, smoothed for narrow and for broad lines."""

    v: float
    width: float
    first: float
    last: float
    step: float
    fine: np.ndarray
    broad: np.ndarray

    def read(self, brightness, freq):
        """Brightness at these frequencies."""
        return sample(brightness, (freq - self.first) / self.step)

    def weights(self, freq):
        """Weights of the orders (axis 1). For every phase they add up to one over the orders inside the spectrum."""
        z = (freq - self.v) / self.width
        inside = (freq >= self.first) & (freq <= self.last)
        w = np.where(inside, np.exp(-1.5 * z**2), 0.0)
        return w / np.maximum(w.sum(axis=1, keepdims=True), 1.0e-12)


def image(f, y, v):
    """The Image of a spectrum that is already cut to the window."""
    width = half_width(v)
    step = dnu_scaling(v) / 256
    edges = np.arange(f[0] - step * 0.5, f[-1] + step * 1.51, step)
    ind = np.searchsorted(edges, f) - 1
    npix = len(edges) - 1
    bins = np.bincount(ind, minlength=npix)
    total = np.bincount(
        ind, weights=np.clip(y, 0, max(10, np.quantile(y, 0.999))), minlength=npix
    )
    stack = []
    for sigma in (1.35, 3.8):
        count = gaussian_filter1d(bins.astype(float), sigma)
        val = gaussian_filter1d(total, sigma)
        z = (val - count) / np.sqrt(
            np.maximum(count / (2 * np.sqrt(np.pi) * sigma), 0.05)
        )
        stack.append(np.log1p(np.maximum(0, z)))
    return Image(v, width, f[0], f[-1], step, *stack)


def _spacings(v):
    """The trial values of Δν."""
    ds = dnu_scaling(v) * np.exp(np.arange(-0.38, 0.33, 0.0036))
    return ds[ds < v * 0.49]


def _orders(im):
    """Enough orders to reach the edge of the image, also for the smallest Δν and the strongest curvature."""
    # Round outwards to allow for the radial anchor and the asymmetric phase bins.
    span = im.width / _spacings(im.v).min()
    extent = span * 2 / (1 + np.sqrt(1 - 2 * max(CURVATURES) * span))
    radius = int(np.ceil(extent + 1.25))
    return np.arange(-radius, radius + 1)


def _ridges(im):
    """The K best different ridges: a generalized Hough transform over spacing, curvature and phase."""
    v, d0 = im.v, dnu_scaling(im.v)
    ds = _spacings(v)
    x = _orders(im)[:, None] + PHASE
    intensity = 0.35 * im.fine + 0.65 * im.broad
    votes = []
    for alpha in CURVATURES:
        freq = v + ds[:, None, None] * (x + 0.5 * alpha * x * x)
        votes.append((im.read(intensity, freq) * im.weights(freq)).sum(1))
    h = np.stack(votes)
    # Additional, weaker votes for parallel ridges in the right orientation.
    left = maximum_filter1d(np.roll(h, 14, axis=2), 15, axis=2, mode="wrap")
    odd = maximum_filter1d(np.roll(h, 64, axis=2), 21, axis=2, mode="wrap")
    vote = h + 0.48 * np.minimum(left, h) + 0.18 * odd
    score = (
        vote
        * (0.68 + 0.32 * np.exp(-0.5 * (np.log(ds / d0) / 0.14) ** 2))[None, :, None]
    )
    top = maximum_filter(score, size=(3, 7, 7), mode=("nearest", "nearest", "wrap"))
    sel = np.nonzero((score == top) & (score > 0))
    peaks = score[sel]
    ridges = []
    for z in np.argsort(-peaks):
        l, i, j = (int(u[z]) for u in sel)
        d, alpha, t = ds[i], CURVATURES[l], PHASE[j]
        ep = v / d + t + 0.5 * alpha * t * t
        ep += round(float(usual_eps(d) - ep))
        ridge = {"dnu": d, "eps": ep, "curvature": alpha}
        if any(
            dp < 0.052 and dd < 0.013
            for dp, dd in (distance(ridge, r, v) for r in ridges)
        ):
            continue
        ridges.append(ridge | {"vote": peaks[z] / peaks.max(), "amplitude": h[l, i, j]})
        if len(ridges) == K:
            break
    return ridges or [
        {"dnu": d0, "eps": 1.28, "curvature": 0.0, "vote": 0.0, "amplitude": 0.0}
    ]


class Rectified(NamedTuple):
    """The image folded along each ridge, which then stands upright at column RADIAL. Axes: ridge, order, phase."""

    freq: np.ndarray
    weight: np.ndarray
    maps: tuple  # fine, broad
    profiles: tuple  # their weighted sums over the orders


def _rectify(im, ridges):
    """Fold the image along each ridge."""
    d, eps, curv = (
        np.array([r[k] for r in ridges])[:, None, None]
        for k in ("dnu", "eps", "curvature")
    )
    radial = d * (np.rint(im.v / d - eps) + eps)
    u = _orders(im)[:, None] + RECTIFIED
    freq = radial + d * (u + 0.5 * curv * u * u)
    w = im.weights(freq)
    maps = im.read(im.fine, freq), im.read(im.broad, freq)
    return Rectified(freq, w, maps, tuple((m * w).sum(1) for m in maps))


def _columns(profile, lo, hi):
    """The brightest column of every ridge between two phases."""
    jj = np.flatnonzero((RECTIFIED >= lo) & (RECTIFIED <= hi))
    return jj[profile[:, jj].argmax(axis=1)]


def _shape(profile, bg, size):
    """The profile over phase in 32 bins, with its level, height and scatter."""
    bins = ((profile - bg[:, None]) / size[:, None]).reshape(len(profile), 32, 4)
    return bins.mean(2), np.column_stack([bg, profile.max(1), np.std(profile, axis=1)])


def _patch(im, rect, img, profile, bg, size, center, half):
    """Features of a patch along a ridge at the column center: brightness, support by the orders, displaced orders, local orientation."""
    orders = _orders(im)
    ind = np.arange(len(img))
    j = center[:, None] + np.arange(-half, half + 1)
    mask = (rect.weight > 0)[ind[:, None], :, j].transpose(0, 2, 1)
    patch = np.where(mask, img[ind[:, None], :, j].transpose(0, 2, 1), 0.0)
    strength = patch.max(2)
    offset = patch.argmax(2) - half
    supported = mask[:, :, half]
    complete = mask.all(2)
    pairs = complete[:, 1:] & complete[:, :-1]
    weight = rect.weight[ind, :, center]
    central = np.abs(rect.freq[ind, :, center] - im.v) <= im.width / 2
    aligned = patch[:, :, half]
    signal = (aligned * weight).sum(1)
    trace = (strength * weight).sum(1)
    return np.column_stack(
        [
            (signal - bg) / size,
            signal,
            trace,
            signal / (trace + 0.05),
            profile[ind[:, None], j].min(1),
            spread(offset, complete),
            np.max(np.where(complete & central, abs(offset), 0), axis=1),
            np.sum(aligned > bg[:, None] + size[:, None] * 0.4, axis=1),
            spread(aligned, supported),
            mean(aligned, supported),
            mean(abs(np.diff(offset, axis=1)), pairs),
            ((offset * strength) * weight).sum(1) / (trace + 0.05),
            ((offset * strength) * weight * orders).sum(1) / (trace + 0.05),
        ]
    )


def _region(img, valid, lo, hi):
    """Brightness between two phases."""
    columns = (RECTIFIED >= lo) & (RECTIFIED < hi)
    mask = valid[:, :, columns]
    region = np.where(mask, img[:, :, columns], 0.0)
    count = np.maximum(1, mask.sum((1, 2)))
    strong = region.max(2)
    visible = mask.any(2)
    return np.column_stack(
        [
            region.sum((1, 2)) / count,
            mean(strong, visible),
            spread(strong, visible),
            (region > 1.5).sum((1, 2)) / count,
            (region > 3).sum((1, 2)) / count,
        ]
    )


def find(f, y, v):
    """The best ridges around v, their offsets of l = 1 and 2, and the features by which the forest ranks them."""
    im = image(f, y, v)
    ridges = _ridges(im)
    rect = _rectify(im, ridges)
    quadrupole = _columns(rect.profiles[1], -0.20, -0.04)
    dipole = _columns(rect.profiles[1], 0.36, 0.64)
    for r, j, k in zip(ridges, quadrupole, dipole, strict=True):
        r["d02"] = -RECTIFIED[j] * r["dnu"]
        r["d01"] = RECTIFIED[k] - 0.5
    d, eps, curv, votes, amplitudes = (
        np.array([r[k] for r in ridges])
        for k in ("dnu", "eps", "curvature", "vote", "amplitude")
    )
    off = eps - usual_eps(d)
    feats = [
        np.column_stack(
            [
                d / dnu_scaling(v),
                np.full_like(d, np.log(v)),
                np.log(d),
                off,
                abs(off),
                curv,
                votes,
                amplitudes,
                -RECTIFIED[quadrupole],
                RECTIFIED[dipole] - 0.5,
            ]
        )
    ]
    radial = np.full(len(d), RADIAL)
    for img, profile in zip(rect.maps, rect.profiles, strict=True):
        bg = np.median(profile, axis=1)
        size = np.maximum(profile.max(1) - bg, 0.01)
        feats += _shape(profile, bg, size)
        for center, half in ((radial, 4), (quadrupole, 4), (dipole, 11)):
            feats.append(_patch(im, rect, img, profile, bg, size, center, half))
        for lo, hi in ((-0.21, -0.038), (-0.038, 0.038), (0.17, 0.74), (0.35, 0.65)):
            feats.append(_region(img, rect.weight > 0, lo, hi))
    return ridges, np.column_stack(feats).astype("f")
