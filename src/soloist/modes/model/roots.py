"""Solve the relation for the frequencies of all modes, each with a fixed label.

Workflow: used in every mode fit. relation.py defines the relation, components.py uses the frequencies and inertias.
"""

import numpy as np

from .physics import phase_shift


class Roots:
    """All modes between lo and hi, labelled by their degree and by the integer that the phase takes there.

    The labels never change during a fit. solve() follows the modes as the parameters move. solve_components() does it for every
    azimuthal component of a dense comb by itself. Both start from their last solution.
    """

    def __init__(self, relation, lo, hi):
        self.relation = relation
        self.components = None
        self.forget()
        origin = np.zeros(relation.size)
        orders, degrees = [], []
        for l in relation.degrees:
            first, last = relation.phase(np.array([lo, hi]), np.array([l, l]), origin).total
            if last - first > 5000:
                raise ValueError("too many resonances. Narrow the fit interval")
            n = np.arange(np.ceil(first), np.floor(last) + 1, dtype=int)
            degrees.extend([l] * len(n))
            orders.extend(n)
        l, order = np.array(degrees, int), np.array(orders, int)
        if not len(order):
            raise ValueError("no modes in fitting interval")
        left, right = np.full(len(order), float(lo)), np.full(len(order), float(hi))
        for _ in range(48):
            mid = (left + right) / 2
            lower = relation.phase(mid, l, origin).total < order
            left, right = np.where(lower, mid, left), np.where(lower, right, mid)
        sort = np.argsort(mid)
        self.l, self.order, self.nu = l[sort], order[sort], mid[sort]
        found = relation.phase(self.nu, self.l, origin)
        if np.max(abs(found.total - self.order)) > 1e-6:
            raise ValueError("unresolved phase winding")
        self.zeta = found.zeta
        self.n_p = np.rint(found.acoustic.value + relation.n0).astype(int)
        self.n_g = np.where(self.zeta > 0, -np.rint(found.gravity.value).astype(int), 0)

    def restrict(self, keep):
        """Keep only some of the modes."""
        for name in ("l", "order", "nu", "zeta", "n_p", "n_g"):
            setattr(self, name, getattr(self, name)[keep])

    def expand(self, index, m):
        """From here on, solve every azimuthal component by itself. index gives the mode and m the azimuthal order of each."""
        self.components = index, self.l[index], self.order[index]

    def forget(self):
        """Start the next solution from the labels, not from the last one."""
        self._last = self._last_components = None

    def solve(self, x, jac=False):
        """Frequencies and inertias of the modes at the coordinates x. With jac also their derivatives by the shared coordinates."""
        l, order = self.l, self.order
        found = self._newton(*self._last, l, order, x) if self.relation.any_mixed and self._last else None
        nu, here = found or self._search(l, order, x)
        self._last = nu, here.zeta
        return (nu, here.zeta, *self._derivatives(nu, l, x)) if jac else (nu, here.zeta)

    def solve_components(self, x, moved, jac=0):
        """The same for every component. moved(x) returns the shifts of the acoustic and gravity modes.

        The derivatives are those by the first jac coordinates, the only ones that matter here.
        """
        _, l, order = self.components
        shift = moved(x)
        found = self._newton(*self._last_components, l, order, x, shift) if self._last_components else None
        nu, here = found or self._bracket(l, order, x, shift)
        self._last_components = nu, here.zeta
        if not jac:
            return nu, here.zeta
        step = 1.0e-6
        near = moved(x + np.eye(len(x))[:jac] * step)
        return nu, here.zeta, *self._derivatives(nu, l, x, shift, [(a - b) / step for a, b in zip(near, shift, strict=True)])

    def _derivatives(self, nu, l, x, shift=None, rates=None):
        """Derivatives of the frequencies and inertias of modes at nu, one row per coordinate.

        A coordinate acts on the terms of the relation, and may shift the acoustic and gravity modes themselves, by the given rates.
        """
        relation = self.relation
        here = relation.phase(nu, l, x, shift, jac=True)
        weights = relation.response(here)
        terms = here.acoustic, here.gravity, here.coupling
        rows = relation.size if rates is None else len(rates[0])
        df, dz = np.zeros((2, rows, len(nu)))
        for term, total, by_value, by_slope in zip(terms, *weights, strict=True):
            for name, (value, slope) in term.partials.items():
                i = relation.params.index[name]
                df[i] += total * value
                dz[i] += by_value * value + by_slope * slope
        # The same along the frequency.
        total, by_value, by_slope = weights
        rise, bend = (np.array([np.broadcast_to(a, len(nu)) for a in part]) for part in zip(*((t.rise, t.bend) for t in terms), strict=True))
        along, tilt = total * rise, by_value * rise + by_slope * bend
        if rates is not None:
            for rate, side in zip(rates, ([0, 2], [1]), strict=True):
                df -= rate * along[side].sum(axis=0)
                dz -= rate * tilt[side].sum(axis=0)
        dn = -df / along.sum(axis=0)
        return dn, dz + dn * tilt.sum(axis=0)

    def _newton(self, nu, z, l, order, x, shift=None):
        """Newton iteration for the roots near nu. None if it does not settle.

        At a gravity mode with weak coupling the phase is almost a step. There the same relation is solved for the gravity phase, which
        is smooth.
        """
        d, inner = self.relation.d, z > 0.5
        for _ in range(12):
            here = self.relation.phase(nu, l, x, shift)
            rest, slope = here.total - order, here.rise
            if inner.any():
                p, q, y = here.acoustic, here.coupling, here.turns
                sn, cs = np.sin(np.pi * p.value), np.cos(np.pi * p.value)
                use = inner & (y > 0)
                rest = np.where(use, phase_shift(p.value - order, 1 / q.value) - y, rest)
                other = (q.value * p.rise - q.rise * sn * cs / np.pi) / ((q.value * cs) ** 2 + sn**2) - here.gravity.rise
                slope = np.where(use, other, slope)
            if not np.all(slope > 0):
                return None
            step = rest / slope
            # Tighter than the bracketed search. Noise in the roots stalls the line search.
            if np.max(abs(step)) < 1.0e-11 * d:
                return nu, here
            if np.max(abs(step)) > 0.2 * d:
                return None
            nu = nu - step
        return None

    def _search(self, l, order, x):
        """Damped Newton iteration from the labels, then bisection for roots that are slow or overshoot."""
        d, dpi = self.relation.d, self.relation.dpi
        nu = self.nu.copy()
        for _ in range(10):
            here = self.relation.phase(nu, l, x)
            step = (here.total - order) / np.maximum(0.2 / d, here.rise)
            if np.max(abs(step)) < 1.0e-9 * d:
                return nu, here
            cap = np.where(
                here.zeta > 0,
                np.minimum(d * 0.12, 0.4 * nu**2 * dpi * 1.0e-6 / np.sqrt(np.maximum(1, l * (l + 1) / 2))),
                0.12 * d,
            )
            nu -= np.clip(step, -cap, cap)
        # Never silently switch the mode index.
        nu = bisect(lambda at: self.relation.phase(at, l, x).total < order,
                    np.maximum(self.nu - 0.6 * d, 0.01 * self.nu), self.nu + 0.6 * d, 32)
        return nu, self.relation.phase(nu, l, x)

    def _bracket(self, l, order, x, shift):
        """Bisection on an interval that holds the root of every component."""
        reach = 0.6 * self.relation.d + np.max(np.abs(shift))
        nu = self.nu[self.components[0]]
        nu = bisect(lambda at: self.relation.phase(at, l, x, shift).total < order, np.maximum(nu - reach, 0.01 * nu), nu + reach, 44)
        here = self.relation.phase(nu, l, x, shift)
        return self._newton(nu, here.zeta, l, order, x, shift) or (nu, here)


def bisect(below, lo, hi, steps):
    """Halve the intervals between lo and hi, keeping the point where `below` turns false."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        left = below(mid)
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return mid
