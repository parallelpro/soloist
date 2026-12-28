"""The few gravity modes of a subgiant, each close to a regular series of periods.

Workflow: used in the mode fits of stars with few gravity modes. relation.py calls it for the gravity phase.
"""

import numpy as np


class SmoothOrder:
    """Smooth function that takes the values `orders` at the positions `knots`.

    Modes dominated by gravity sit on the knots, and their inertia uses the slope, so a slope with steps would put steps in the
    likelihood. Quintic pieces join with the harmonic mean of the neighbouring slopes, and the function always rises. Outside the
    knots the slope is one.
    """

    def __init__(self, orders, knots):
        self.size = len(knots)
        width = np.diff(knots)
        # For each piece: the slopes at its two ends, its width and its start. The two outer ones are straight lines of unit slope.
        self.rate = np.concatenate([[1.0, 1.0], 2 / (width[:-1] + width[1:]), [1.0, 1.0]])
        self.h = np.concatenate([[1.0], width, [1.0]])
        self.start, self.base = np.concatenate([knots[:1], knots]), np.concatenate([orders[:1], orders]).astype(float)
        self.m, self.n = self.rate[:-1] * self.h, self.rate[1:] * self.h
        self.n[0] = self.m[-1] = 1.0
        self.c3 = 10 - 6 * self.m - 4 * self.n
        self.c4 = 8 * self.m + 7 * self.n - 15
        self.c5 = 6 - 3 * self.m - 3 * self.n

    def __call__(self, g):
        """Value, slope and second derivative at g."""
        at, t = self._locate(g)
        m, c3, c4, c5, h = (c[at] for c in (self.m, self.c3, self.c4, self.c5, self.h))
        t2 = t * t
        u = self.base[at] + t * (m + t2 * (c3 + t * (c4 + t * c5)))
        return u, (m + t2 * (3 * c3 + t * (4 * c4 + t * 5 * c5))) / h, t * (6 * c3 + t * (12 * c4 + t * 20 * c5)) / h**2

    def _locate(self, g):
        """The piece of every g and the place in it, from 0 to 1."""
        at = np.searchsorted(self.start[1:], g, side="right")
        return at, (g - self.start[at]) / self.h[at]

    def by_knots(self, g):
        """Derivatives of value and slope at g by the position of every knot, one row per knot."""
        at, t = self._locate(g)
        _, slope, curve = self(g)
        h = self.h[at]
        knot = np.arange(self.size)[:, None]
        inner = (at > 0) & (at < self.size)
        start = 1.0 * (knot == np.maximum(at - 1, 0))
        wider = inner * (1.0 * (knot == at) - (knot == at - 1))

        def end(j):
            """Derivative of m or n: of the slope at knot j, times the width."""
            rate, free = self.rate[j + 1], inner & (j > 0) & (j < self.size - 1)
            return rate * wider - free * 0.5 * rate**2 * h * (1.0 * (knot == j + 1) - (knot == j - 1))

        m, n = end(at - 1), end(at)
        move = -(start + t * wider)  # of t, times the width
        t2 = t * t
        value = slope * move + m * t * (1 + t2 * (-6 + t * (8 - 3 * t))) + n * t * t2 * (-4 + t * (7 - 3 * t))
        steeper = m * (1 + t2 * (-18 + t * (32 - 15 * t))) + n * t2 * (-12 + t * (28 - 15 * t))
        return value, curve * move + (steeper - slope * wider) / h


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

    A mode at k + δ_k on the regular scale gets the order k, with a smooth slope in between (SmoothOrder). Displacements stay below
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

    def warp(self, g, degree, x, jac=False):
        """The order at g, its slope and second derivative. With jac also the derivatives of order and slope by the coordinates."""
        order, dipole = SmoothOrder(self.orders, self.orders + self.offsets(x)), degree == 1
        u, slope, curve = (np.where(dipole, a, b) for a, b in zip(order(g), (g, 1.0, 0.0), strict=True))
        moves = {}
        if jac:
            # One unit of a coordinate moves its knot by the derivative of offsets().
            reach = self.width / np.cosh(self.centre + x[self.indices] * self.width / self.bound) ** 2
            value, rate = (dipole * reach[:, None] * a for a in order.by_knots(g))
            moves = {f"g_period_{k}": (value[i], rate[i]) for i, k in enumerate(self.orders)}
        return u, slope, curve, moves
