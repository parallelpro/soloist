"""The few gravity modes of a subgiant, each close to a regular series of periods.

Workflow: used in the mode fits of stars with few gravity modes. relation.py calls it for the gravity phase.
"""

import numpy as np


def smooth_order(g, orders, knots):
    """Smooth function of g that takes the values `orders` at the positions `knots`. Returns it with its derivative.

    Modes dominated by gravity sit on the knots, and their inertia uses the slope, so a slope with steps would put steps in the
    likelihood. Quintic pieces join with the harmonic mean of the neighbouring slopes, and the function always rises. Outside the
    knots the slope is one.
    """
    knots = np.asarray(knots, float)
    width = np.diff(knots, axis=-1)
    one = np.ones_like(knots[..., :1])
    rate = np.concatenate([one, one, 2 / (width[..., :-1] + width[..., 1:]), one, one], axis=-1)
    h = np.concatenate([one, width, one], axis=-1)
    m, n = rate[..., :-1] * h, rate[..., 1:] * h
    n[..., :1] = m[..., -1:] = 1.0
    start = np.concatenate([knots[..., :1], knots], axis=-1)
    base = np.concatenate([orders[:1], orders]).astype(float)
    # Segment of every g. The two outer ones are straight lines of unit slope.
    at = np.zeros(np.broadcast_shapes(g.shape, one.shape), np.intp)
    for i in range(knots.shape[-1]):
        at += g >= knots[..., i : i + 1]
    row = np.arange(int(np.prod(knots.shape[:-1]))).reshape(one.shape) * h.shape[-1] + at
    t = (g - start.take(row)) / h.take(row)
    c3, c4, c5 = 10 - 6 * m - 4 * n, 8 * m + 7 * n - 15, 6 - 3 * m - 3 * n
    m, c3, c4, c5 = (c.take(row) for c in (m, c3, c4, c5))
    t2 = t * t
    u = base[at] + t * (m + t2 * (c3 + t * (c4 + t * c5)))
    return u, (m + t2 * (3 * c3 + t * (4 * c4 + t * 5 * c5))) / h.take(row)


# Departure of a gravity mode from the regular series, in gravity orders. The
# pure gravity modes of 268 stellar models (0.8-2.0 solar masses, 3 to 9 of them
# in the fitted range, large separation above 25 μHz) scatter by 0.06.
DEPARTURE = 0.06
# Phase of the series when its first mode has order 1. No gravity mode lies
# above that one in frequency, so the first period is 2.8 spacings. The
# coupling relation fitted to the mixed modes of 422 of those models has a
# phase of 1.78 with a scatter of 0.14, whatever the number of modes in range.
FIRST = 1.80
FIRST_WIDTH = 0.15


def absolute_phase(eps):
    """The gravity phase with its whole cycles fixed, so that orders count from the first gravity mode."""
    return eps - np.rint(eps - FIRST)


class GravityPeriods:
    """Every gravity mode with its own small displacement from the regular series.

    A mode at k + δ_k on the regular scale gets the order k, with a smooth slope in between (smooth_order). Displacements stay below
    0.3 orders, so neighbours never change places. Their prior has the width DEPARTURE around the regular series, so the period
    spacing keeps its meaning wherever the fit starts.

    The input coordinate already includes the fitted spacing and phase. The seed can give starting positions as g_periods, in
    seconds.
    """

    def __init__(self, row, lo, hi, dpi, eps, params, *, max_orders):
        first = max(1, int(np.ceil(1e6 / (hi * dpi) - eps)))
        last = int(np.floor(1e6 / (lo * dpi) - eps))
        seeds = {}
        if row.get("g_periods") is not None:
            periods = np.asarray(row["g_periods"], float)
            if periods.ndim != 1 or not np.all(np.isfinite(periods) & (periods > 0)):
                raise ValueError("g_periods must be a list of positive periods in seconds")
            for order in periods / dpi - eps:
                k = round(order)
                if k < 1 or k in seeds or abs(order - k) >= 0.5:
                    raise ValueError("ambiguous g_periods assignment")
                seeds[k] = order - k
            # Level 0 can cover fewer orders than the full spectrum.
            if seeds:
                first, last = min(seeds), max(seeds)
                if last - first >= max_orders:
                    raise ValueError(f"g_periods must span at most {max_orders} gravity orders")
        if 1 <= last - first + 1 <= max_orders:
            self.orders = np.arange(max(1, first - 1), last + 2)
        else:
            self.orders = np.empty(0, int)
        n = np.maximum(np.rint(self.orders + eps - 1.65), 1.0)
        self.bound = np.minimum(0.30, 1.5 / n)
        shifts = np.array([seeds.get(k, 0.0) for k in self.orders])
        self.centre = np.arctanh(np.clip(shifts / self.bound, -0.999, 0.999))
        self.width = np.full(len(self.orders), DEPARTURE)
        self.bias = self.centre * self.bound / self.width
        self.indices = [params.add(f"g_period_{k}") for k in self.orders]

    def offsets(self, x):
        """The displacements in gravity orders, from coordinates with unit Gaussian priors."""
        return self.bound * np.tanh(self.centre + x[..., self.indices] * self.width / self.bound)

    def warp(self, g, degree, x):
        """The order at g, and its derivative by g."""
        u, slope = smooth_order(g, self.orders, self.orders + self.offsets(x))
        return np.where(degree == 1, u, g), np.where(degree == 1, slope, 1.0)
