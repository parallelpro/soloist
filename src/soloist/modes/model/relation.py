"""The relation between the frequencies of the modes and the shared parameters of a star.

Workflow: used in every mode fit. roots.py solves this relation for the frequencies.

Mixed modes of degree l lie where the acoustic phase p(ν) and the gravity phase g(ν), both in cycles, satisfy

    p - atan(q tan π(g - 1/2)) / π = n,    n an integer.

The integer n labels the modes. The phases follow from

    p(ν):  ν = a + d p + c p², the curved radial ridge, less the offset of the degree,
    g(ν):  P / ΔΠ_l - ε_g with P = 1/ν and ΔΠ_l = ΔΠ₁ / sqrt(l(l+1)/2).

Without gravity modes, p = n is left. The share of the gravity phase in the slope of the left side is ζ, the part of the mode
inertia in the core.

The quadrupoles couple through the same zone as the dipoles, but more weakly, and their gravity modes have their own phase. Both
are fitted relative to the dipoles, where stellar models leave little freedom (QUADRUPOLES).

Frequencies are in μHz and periods in seconds.
"""

from typing import NamedTuple

import numpy as np

from .physics import PI, exponential_coupling, number, phase_shift
from .resonances import GravityPeriods, absolute_phase

USUAL_Q = 0.0, 0.15, 0.06, 0.015  # coupling by degree before the fit
# Coupling of mixed quadrupoles over that of the dipoles, and phase ε_g of their gravity modes less that of the dipoles, before the fit.
QUADRUPOLES = 0.08, -0.14
# Step of the amplitudes of a glitch: at νmax in Δν, or in orders for the gravity modes.
AMPLITUDE = {"helium": 0.009, "convection": 0.009, "buoyancy": 0.03}


class Term(NamedTuple):
    """One ingredient of the relation: a phase or the coupling."""

    value: np.ndarray
    slope: np.ndarray  # by the frequency, in the form that enters the inertia: without glitches, and positive for the gravity phase
    rise: np.ndarray  # derivative of the value by the frequency
    bend: np.ndarray  # derivative of the slope by the frequency
    partials: dict  # derivatives of value and slope by every coordinate


class Phase(NamedTuple):
    """Both sides of the relation at given frequencies."""

    total: np.ndarray  # integer at a mode
    zeta: np.ndarray
    rise: np.ndarray  # derivative of the total by the frequency
    acoustic: Term
    gravity: Term
    coupling: Term
    turns: np.ndarray = 0.0  # gravity phase from where the coupling begins


class Relation:
    """The relation around a seed: every parameter is that of the seed plus a change given by its coordinate.

    row is the seed, with numax, dnu and what else is known. lo and hi are the ends of the fitted interval. The parameters are
    declared in params, in this order.
    """

    def __init__(self, row, spec, lo, hi, params):
        self.spec, self.params = spec, params
        self.d = d = float(row["dnu"])
        self.v = v = float(row["numax"])
        eps = number(row, "eps", 1.0)
        self.n0 = np.rint(v / d - eps)
        self.a, self.c = d * (self.n0 + eps), number(row, "curvature", 0.015 * d**-0.32) * d / 2
        if d <= 0 or 4 * abs(self.c) * max(abs(hi - self.a), abs(lo - self.a)) >= 0.95 * d**2:
            raise ValueError("non-monotone radial ridge in fitting interval")
        self.dpi = number(row, "dpi")
        self.eg = number(row, "eps_g", 0.75)
        d02 = number(row, "d02", 0.12 * d)
        self.offset = np.array([0.0, 0.5 + number(row, "d01", -0.02), -d02 / d, 0.5 - number(row, "d03", 2.2 * d02) / d])
        self.slope, self.d01_curv = number(row, "d01_slope"), number(row, "d01_curv")
        self.q = np.array([0.0, number(row, "q", USUAL_Q[1]), *USUAL_Q[2:]])
        self.qs = number(row, "q_slope")
        self.degrees = [l for l in range(4) if getattr(spec, f"l{l}") != "off"]
        self.nonradial = [l for l in self.degrees if l]
        self.mixed = np.array([l > 0 and getattr(spec, f"l{l}") == "mixed" for l in range(4)])
        self.any_mixed = bool(self.mixed.any())
        self._check()
        if self.mixed[2]:
            self.q[2] = QUADRUPOLES[0] * self.q[1]
        # Orders of a few gravity modes count from the first one, so their phase is absolute.
        self.absolute = not spec.dense and self.any_mixed
        if self.absolute:
            self.eg = absolute_phase(self.eg)
        self.glitches = [(k, getattr(spec, k)) for k in ("helium", "convection") if getattr(spec, k)]
        self._declare()
        self.shared = slice(0, len(params))
        self.resonances = None
        if self.absolute and self.mixed[1]:
            # A wide window can contain several isolated crossings even
            # when the central gravity-mode density is low.
            density = 1e6 * d / (self.dpi * v**2)
            periods = GravityPeriods(row, lo, hi, self.dpi, self.eg, params, max_orders=10 if density < 1 else 3)
            if periods.indices:
                self.resonances = periods
        self.size = len(params)

    def _check(self):
        """Refuse models that cannot describe the star of the seed."""
        spec, dense = self.spec, self.spec.dense and self.mixed[1]
        if self.any_mixed and not (self.dpi > 0 and self.q[self.mixed].min() > 0):
            raise ValueError("mixed modes need a period spacing and coupling")
        if self.mixed[2] and not self.mixed[1]:
            raise ValueError("mixed quadrupoles need mixed dipoles")
        if (spec.magnetic or spec.buoyancy) and not dense:
            raise ValueError("core fields and buoyancy glitches need a dense series of mixed dipoles")
        if spec.misaligned and (spec.magnetic or not dense or self.mixed[2:].any()):
            raise ValueError("misalignment needs a dense series of mixed dipoles without a core field")

    def _declare(self):
        """Declare the coordinates of the relation, with their steps."""
        add = self.params.add
        add("ridge", 0.022)  # of a, in Δν
        add("spacing", 0.004)  # of d, in Δν
        add("curvature", 0.0008)  # of c, in Δν
        for l in self.nonradial:
            add(f"offset{l}", 0.018)  # of the ridge, in orders
            add(f"slope{l}", 0.004)  # of that offset, in orders per order
            if l == 1:
                add("curv1", 0.0004)  # in orders per order²
            if self.mixed[l]:
                add(f"coupling{l}", 0.22)  # in ln q
                add(f"q_slope{l}")  # of ln q, over a change of ν by νmax
        for label, _ in self.glitches:
            for wave in ("_sin", "_cos"):
                add(label + wave, AMPLITUDE[label])
        if self.any_mixed:
            add("g_phase", 0.05)  # of ε_g at νmax, in orders
            add("g_spacing", 0.002)  # in ln ΔΠ₁
            if self.mixed[2]:
                add("g_phase2", 0.05)  # of ε_g of the quadrupoles less that of the dipoles, in orders
            if self.spec.buoyancy:
                for wave in ("_sin", "_cos"):
                    add("buoyancy" + wave, AMPLITUDE["buoyancy"])

    def amplitude(self, label):
        """Shift of the modes for one unit of the amplitudes of a glitch, in μHz at νmax or in gravity orders."""
        return AMPLITUDE[label] * (1.0 if label == "buoyancy" else self.d)

    def _by_degree(self, name, l, x):
        """Change of a parameter that every degree has for itself."""
        return sum((l == j) * self.params.change(f"{name}{j}", x) for j in self.nonradial if f"{name}{j}" in self.params)

    def _each(self, name, l):
        """The coordinates of such a parameter, each with its step for the modes of its degree."""
        return [(f"{name}{j}", (l == j) * self.params.step[f"{name}{j}"]) for j in self.nonradial if f"{name}{j}" in self.params]

    def central(self, x):
        """Δν and ε of the radial ridge at its central mode, of the whole order n0, and the curvature c, all at the coordinates x. The ridge is
        ν = a + d t + c t², t orders from that mode."""
        a, d, c = self._ridge(x)
        return d, a / d - self.n0, c

    def at_numax(self, x):
        """The same at νmax, where Δν and ε are reported: νmax moves smoothly from star to star, the nearest radial mode in steps of one order.
        Also the derivatives of Δν and ε by the coordinates, {name: (of Δν, of ε)}."""
        a, d, c = self._ridge(x)
        away = self.v - a
        dnu = np.sqrt(d**2 + 4 * c * away)
        t = 2 * away / (d + dnu)
        partials = {}
        for name, by_dnu, by_ridge in (("ridge", -2 * c, 1.0), ("spacing", d, t), ("curvature", 2 * away, t**2)):
            unit = self.params.step[name] * self.d / dnu
            partials[name] = unit * by_dnu, unit * (by_ridge - self.v / dnu**2 * by_dnu)
        return dnu, self.v / dnu - self.n0 - t, c, partials

    def _ridge(self, x):
        """The coefficients a, d and c of the radial ridge."""
        change = self.params.change
        return tuple(float(np.squeeze(v)) for v in (self.a + change("ridge", x, self.d), self.d * (1 + change("spacing", x)),
                                                    self.c + change("curvature", x, self.d)))

    def _waves(self, label, t, x):
        """The oscillation of a glitch as a function of the angle t in steps, its derivative, and those by its two coordinates."""
        sn, cs = np.sin(t), np.cos(t)
        a, b = (x[..., self.params.index[label + wave], None] for wave in ("_sin", "_cos"))
        return a * sn + b * cs, a * cs - b * sn, ((label + "_sin", sn), (label + "_cos", cs))

    def acoustic(self, nu, l, x, jac=False):
        """Acoustic phase in orders from the central radial mode. With jac also its derivatives by the coordinates."""
        change = self.params.change
        d = self.d * (1 + change("spacing", x))
        c = self.c + change("curvature", x, self.d)
        h, rise, waves = nu - self.a - change("ridge", x, self.d), 1.0, []
        for label, depth in self.glitches:
            size, angle = self.amplitude(label) * damping(label, nu / self.v), 4 * PI * depth * nu * 1.0e-6
            wave, turn, basis = self._waves(label, angle, x)
            h = h - size * wave
            rise = rise - size * (turn * angle / nu + wave * fading(label, nu / self.v) / nu)
            waves += [(name, -size * shape) for name, shape in basis]
        inside = d * d + 4 * c * h
        free = inside > 0.05 * self.d**2
        root = np.sqrt(np.where(free, inside, 0.05 * self.d**2))
        away = (nu - self.v) / self.d
        trend = (l == 1) * self.slope + self._by_degree("slope", l, x)
        ridge = 2 * h / (d + root)
        p = ridge - self.offset[l] - self._by_degree("offset", l, x) - trend * away
        bend = 0.0
        if "curv1" in self.params:
            quadratic = (l == 1) * (self.d01_curv + change("curv1", x))
            p = p - quadratic * away**2
            trend = trend + 2 * quadratic * away
            bend = 2 * quadratic / self.d**2
        # Derivatives of the ridge and of 1 / root by h.
        along, turning = np.where(free, 1 / root, 2 / (d + root)), np.where(free, -2 * c / root**3, 0.0)
        partials = {}
        if jac:
            step = self.params.step
            wide = np.where(free, -ridge / root, -ridge / (d + root)), np.where(free, -d / root**3, 0.0)
            curved = np.where(free, -(ridge**2) / root, 0.0), np.where(free, -2 * h / root**3, 0.0)
            partials = {"ridge": (-step["ridge"] * self.d * along, -step["ridge"] * self.d * turning),
                        "spacing": tuple(step["spacing"] * self.d * a for a in wide),
                        "curvature": tuple(step["curvature"] * self.d * a for a in curved)}
            partials |= {name: (-unit, 0.0) for name, unit in self._each("offset", l)}
            partials |= {name: (-unit * away, -unit / self.d) for name, unit in self._each("slope", l)}
            if "curv1" in self.params:
                unit = (l == 1) * step["curv1"]
                partials["curv1"] = -unit * away**2, -2 * unit * away / self.d
            partials |= {name: (along * shape, turning * shape) for name, shape in waves}
        return Term(p, 1 / root - trend / self.d, along * rise - trend / self.d, turning * rise - bend, partials)

    def _series(self, nu, l, x):
        """Phase of the regular series of gravity modes in orders, the period and that at νmax in units of the spacing, and the change
        of ln ΔΠ₁."""
        change = self.params.change
        scale = np.sqrt(l * (l + 1) / 2.0)
        periods, middle = 1.0e6 / nu * scale / self.dpi, 1.0e6 / self.v * scale / self.dpi
        # Centre spacing and phase at numax to avoid a near-perfect degeneracy.
        rate = change("g_spacing", x)
        own = (l == 2) * (QUADRUPOLES[1] + change("g_phase2", x)) if self.mixed[2] else 0.0
        g = periods - self.eg - own - change("g_phase", x) + (periods - middle) * np.expm1(-rate)
        return g, periods, middle, rate

    def gravity(self, nu, l, x, jac=False):
        """Gravity phase in orders. Its slope is that without a buoyancy glitch, with the opposite sign."""
        g, periods, middle, rate = self._series(nu, l, x)
        faster = np.exp(-rate)
        regular = periods / nu * faster  # the slope of the regular series
        step = self.params.step
        partials = {}
        if jac:
            partials = {"g_phase": (-step["g_phase"], 0.0),
                        "g_spacing": (-step["g_spacing"] * (periods - middle) * faster, -step["g_spacing"] * regular)}
            if self.mixed[2]:
                partials["g_phase2"] = -step["g_phase2"] * (l == 2), 0.0
        slope, rise, bend = regular, -regular, -2 * regular / nu
        if self.resonances is not None:
            g, rate, curve, moves = self.resonances.warp(g, l, x, jac)
            partials = {name: (rate * a, regular * curve * a + rate * b) for name, (a, b) in partials.items()}
            partials |= {name: (a, regular * b) for name, (a, b) in moves.items()}
            slope, rise, bend = rate * regular, -rate * regular, rate * bend - curve * regular**2
        if self.spec.buoyancy:
            size, angle = self.amplitude("buoyancy"), 2 * PI * self.spec.buoyancy * periods
            wave, turn, basis = self._waves("buoyancy", angle, x)
            g, rise = g + size * wave, rise - size * turn * angle / nu
            if jac:
                partials |= {name: (size * shape, 0.0) for name, shape in basis}
        return Term(g, slope, rise, bend, partials)

    def coupling(self, nu, l, x, jac=False):
        """Coupling strength."""
        qs = self.qs * (l == 1) + self._by_degree("q_slope", l, x)
        logq = np.log(np.maximum(self.q[l], 1e-12)) + self._by_degree("coupling", l, x) + qs * (nu / self.v - 1)
        if self.mixed[2]:
            logq = logq + (l == 2) * self.params.change("coupling1", x)  # coupling2 is that of the ratio
        q, once, twice = exponential_coupling(logq)
        partials = {}
        if jac:
            partials = {name: (unit * once, unit * twice * qs / self.v) for name, unit in self._each("coupling", l)}
            if self.mixed[2]:
                unit = ((l == 1) | (l == 2)) * self.params.step["coupling1"]
                partials["coupling1"] = unit * once, unit * twice * qs / self.v
            away = nu / self.v - 1
            partials |= {name: (unit * away * once, unit * (away * twice * qs + once) / self.v)
                         for name, unit in self._each("q_slope", l)}
        rise = once * qs / self.v
        return Term(q, rise, rise, twice * (qs / self.v) ** 2, partials)

    def stretched(self, nu, x):
        """Stretched period τ/ΔΠ₁ - ε_g of the dipoles, used for the stretched echelle.

        This is the relation solved for the phase of a regular series of gravity modes. It is an integer for every mode with m = 0 that
        follows the shared pattern. What sets a mode apart from the regular series shows as a distance from an integer.
        """
        p = self.acoustic(nu, 1, x).value
        q = self.coupling(nu, 1, x).value
        return self._series(nu, 1, x)[0] - 0.5 - phase_shift(p, 1 / q)

    def phase(self, nu, l, x, moved=None, jac=False):
        """The relation at the frequencies nu of modes of degree l. With jac, its terms hold their derivatives by the coordinates.

        moved gives the frequency shifts of the acoustic and gravity modes for one azimuthal order. The coupled modes then follow from
        the relation itself, also where a splitting is larger than the distance of the modes.
        """
        outside, core = (nu, nu) if moved is None else (nu - moved[0], nu - moved[1])
        p = self.acoustic(outside, l, x, jac)
        if not self.any_mixed:
            return Phase(p.value, np.zeros_like(p.value), p.rise, p, NOTHING, NOTHING)
        g, q = self.gravity(core, l, x, jac), self.coupling(outside, l, x, jac)
        y = np.where(self.mixed[l], np.maximum(0, g.value - 0.5), 0.0)
        # Differentiate the unwrapped phase in cycles, holding the optional
        # glitch terms fixed. Only shifts of the gravity phase enter the numerator.
        sn, cs = np.sin(PI * y), np.cos(PI * y)
        size = cs**2 + (q.value * sn) ** 2
        outer = p.slope * size - q.slope * sn * cs / PI
        inner = q.value * g.slope
        zeta = np.where(y > 0, inner / np.maximum(1e-30, inner + np.maximum(outer, 0.0)), 0.0)
        rise = p.rise - np.where(y > 0, q.value * g.rise + sn * cs * q.rise / PI, 0.0) / size
        return Phase(p.value - phase_shift(y, q.value), zeta, rise, p, g, q, y)

    def response(self, here):
        """How the total phase and the inertia answer to small changes of the terms of a Phase.

        Returns three arrays with a row for each term: the derivatives of the total by the values, and those of the inertia by the
        values and by the slopes.
        """
        (p, g, q), y = (here.acoustic, here.gravity, here.coupling), here.turns
        coupled = 1.0 * (y > 0)
        sn, cs = np.sin(PI * y), np.cos(PI * y)
        size, both = cs**2 + (q.value * sn) ** 2, sn * cs / PI
        inner = q.value * g.slope
        outer = p.slope * size - q.slope * both
        free = coupled * (outer > 0)
        whole = np.where(free > 0, (inner + outer) ** 2, 1.0)
        up, down = free * outer / whole, free * inner / whole
        total, by_value, by_slope = np.zeros((3, 3, len(here.total)))
        total[0], total[1], total[2] = 1.0, -coupled * q.value / size, -coupled * both / size
        by_value[1] = -down * (2 * PI**2 * both * (q.value**2 - 1) * p.slope - q.slope * (cs**2 - sn**2))
        by_value[2] = up * g.slope - down * 2 * p.slope * q.value * sn**2
        by_slope[0], by_slope[1], by_slope[2] = -down * size, up * q.value, down * both
        return total, by_value, by_slope


NOTHING = Term(0.0, 0.0, 0.0, 0.0, {})


def damping(label, r):
    """Amplitude of an acoustic glitch at the frequency r (ν/νmax), relative to that at νmax."""
    return r * np.exp(0.5 * (1 - r * r)) if label == "helium" else np.minimum(4.0, r**-2)


def fading(label, r):
    """d ln(damping) / d ln r."""
    return 1 - r * r if label == "helium" else np.where(r < 0.5, 0.0, -2.0)
