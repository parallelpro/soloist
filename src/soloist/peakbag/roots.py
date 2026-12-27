"""Solve the relation for the frequencies of all modes, each with a fixed label.

Workflow: used in every mode fit. relation.py defines the relation, model.py uses the frequencies and inertias.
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
        self.n_p = np.rint(found.acoustic + relation.n0).astype(int)
        self.n_g = np.where(self.zeta > 0, -np.rint(found.gravity).astype(int), 0)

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
        """Frequencies and inertias of the modes at the coordinates x. With jac also their derivatives."""
        relation, d = self.relation, self.relation.d
        h = d * 1e-7

        def phase(nu, at=x):
            return relation.phase(nu, self.l, at)

        found = self._newton(*self._last, self.l, self.order, x, h) if relation.any_mixed and self._last else None
        if found is None:
            found = self._search(phase, h)
        nu, z, f, slope = found
        self._last = nu, z
        if not jac:
            return nu, z
        dx = 1.0e-5
        near = x[: relation.size] + np.eye(relation.size) * dx
        dn = -(phase(nu, near).total - f) / slope
        return nu, z, dn / dx, (phase(nu + dn, near).zeta - z) / dx

    def solve_components(self, x, moved, jac=0):
        """The same for every component. moved(x) returns the shifts of the acoustic and gravity modes.

        The derivatives are those by the first jac coordinates, the only ones that matter here.
        """
        _, l, order = self.components
        relation, h, shift = self.relation, self.relation.d * 1e-7, moved(x)
        found = self._newton(*self._last_components, l, order, x, h, shift) if self._last_components else None
        if found is None:
            found = self._bracket(l, order, x, h, shift)
        nu, z, f, slope = found
        self._last_components = nu, z
        if not jac:
            return nu, z
        dx = 1.0e-6  # a component can cross a whole avoided crossing within one local error
        near = x + np.eye(len(x))[:jac] * dx
        there = moved(near)
        dn = -(relation.phase(nu, l, near, there).total - f) / slope
        return nu, z, dn / dx, (relation.phase(nu + dn, l, near, there).zeta - z) / dx

    def _newton(self, nu, z, l, order, x, h, moved=None):
        """Newton iteration for the roots near nu. None if it does not settle.

        At a gravity mode with weak coupling the phase is almost a step. There the same relation is solved for the gravity phase, which
        is smooth.
        """
        n, d = len(nu), self.relation.d
        inner = np.tile(z > 0.5, 2)
        l, order = np.tile(l, 2), np.tile(order, 2)
        if moved is not None:
            moved = [np.tile(np.broadcast_to(a, n), 2) for a in moved]
        for _ in range(12):
            here = self.relation.phase(np.concatenate([nu, nu + h]), l, x, moved)
            f, y = here.total, here.turns
            rest = np.where(inner & (y > 0), phase_shift(here.acoustic - order, 1 / here.q) - y, f - order)
            slope = (rest[n:] - rest[:n]) / h
            if not np.all(slope > 0):
                return None
            step = rest[:n] / slope
            # Tighter than the bracketed search. Noise in the roots stalls the line search.
            if np.max(abs(step)) < 1.0e-11 * d:
                return nu, here.zeta[:n], f[:n], (f[n:] - f[:n]) / h
            if np.max(abs(step)) > 0.2 * d:
                return None
            nu = nu - step
        return None

    def _search(self, phase, h):
        """Damped Newton iteration from the labels, then bisection for roots that are slow or overshoot."""
        d, dpi = self.relation.d, self.relation.dpi
        nu = self.nu.copy()
        for _ in range(10):
            f, z, *_ = phase(nu)
            slope = (phase(nu + h).total - f) / h
            step = (f - self.order) / np.maximum(0.2 / d, slope)
            if np.max(abs(step)) < 1.0e-9 * d:
                return nu, z, f, slope
            cap = np.where(
                z > 0,
                np.minimum(d * 0.12, 0.4 * nu**2 * dpi * 1.0e-6 / np.sqrt(np.maximum(1, self.l * (self.l + 1) / 2))),
                0.12 * d,
            )
            nu -= np.clip(step, -cap, cap)
        # Never silently switch the mode index.
        nu = bisect(lambda at: phase(at).total < self.order, np.maximum(self.nu - 0.6 * d, 0.01 * self.nu), self.nu + 0.6 * d, 32)
        f, z, *_ = phase(nu)
        return nu, z, f, (phase(nu + h).total - f) / h

    def _bracket(self, l, order, x, h, shift):
        """Bisection on an interval that holds the root of every component."""
        def phase(nu):
            return self.relation.phase(nu, l, x, shift)

        reach = 0.6 * self.relation.d + np.max(np.abs(shift))
        nu = self.nu[self.components[0]]
        nu = bisect(lambda at: phase(at).total < order, np.maximum(nu - reach, 0.01 * nu), nu + reach, 44)
        f, z, *_ = phase(nu)
        found = self._newton(nu, z, l, order, x, h, shift)
        return found or (nu, z, f, (phase(nu + h).total - f) / h)


def bisect(below, lo, hi, steps):
    """Halve the intervals between lo and hi, keeping the point where `below` turns false."""
    for _ in range(steps):
        mid = (lo + hi) / 2
        left = below(mid)
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return mid
