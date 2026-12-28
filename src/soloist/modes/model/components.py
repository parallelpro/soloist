"""The model of the modes: from the shared parameters of a star to the frequency, power and width of every component.

Workflow: used in every mode fit. relation.py and roots.py give the frequencies of the modes. This module adds rotation, a
core field, powers, linewidths and the scatter of single modes. spectrum.py turns the components into a spectrum and its
likelihood.
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtr

from .coordinates import Coordinates
from .physics import ledoux, visibility
from .relation import Relation
from .roots import Roots

# Scatter of the modes about the shared laws before the fit.
RIDGE_SCATTER = 0.012  # of acoustic modes, in Δν
PERIOD_SCATTER = 1.0  # of gravity modes, in seconds
POWER_SCATTER, WIDTH_SCATTER = 0.45, 0.35  # in ln
ROTATION = "cos_incl", "log_split_p", "log_split_g", "cos_incl_p", "azimuth_p"  # coordinates of splittings and inclination


class StellarModel:
    """All modes of a star, with fixed labels, shared laws, and the residuals of every mode around them.

    row is the seed, spec the ModelSpec. The options:

        local_effects   "all" for residuals in frequency, power and width. "frequency" keeps powers and widths on their laws
        reference_dnu   sets the scales of the priors, the same for all fits of a star
        only            candidate_id of the modes to fit, all by default. The others keep their labels in the list, but
                        nothing of them is in the spectrum
    """

    def __init__(self, spectrum, row, spec, *, local_effects="all", reference_dnu, only=None):
        self.spec = spec
        self.row = row
        self.params = params = Coordinates()
        self.freq, self.snr = spectrum
        self.res = np.median(np.diff(self.freq))
        self.d = d = float(reference_dnu)
        self.v = v = float(row["numax"])
        self.relation = Relation(row, spec, self.freq[0], self.freq[-1], params)
        self.roots = p = Roots(self.relation, self.freq[0], self.freq[-1])
        # Median and logarithmic width of the priors of the splittings. A given split_p has its own.
        self.prior_g = min(0.4, 0.025 * d), 0.6
        self.prior_p = (spec.split_p[0], spec.split_p[1] / spec.split_p[0]) if spec.split_p else (min(0.45, 0.007 * d), 0.85)
        self.base_width = width = np.clip(0.015 * d, self.res, 0.09 * d)
        self.env = 0.66 * v**0.88 / 2.355
        self.list = pd.DataFrame(dict(l=p.l, n_p=p.n_p, n_g=p.n_g, nu=p.nu, zeta=p.zeta, order=p.order))
        self.list["candidate_id"] = [f"l{l}_{k}" for l, k in zip(p.l, p.order, strict=True)]
        keep = np.ones(len(p.l), bool) if only is None else self.list.candidate_id.isin(only).to_numpy()
        # Bound the memory of dense Fisher matrices. Keep all predicted labels on disk.
        if only is None and len(p.l) > 400:
            keep[np.argsort(p.zeta)[400:]] = False
            if np.any(1 - p.zeta[~keep] > 0.04):
                raise ValueError("too many visible modes. Narrow the fit interval")
        p.restrict(keep)
        self.list["fitted"] = keep
        self.l, self.n = p.l, len(p.l)
        self.ids = self.list.candidate_id[keep].to_numpy()
        # Group by the fitted phase relation. A mixed root remains in its
        # group even when its current inertia is nearly acoustic.
        self.scatters = self._scatters(self.relation.mixed[self.l])
        # Radial modes and blended degrees have one component, the others all 2l + 1.
        self.blended = [l for l in self.relation.nonradial if getattr(spec, f"l{l}") == "blended"]
        self.single = np.isin(p.l, [0, *self.blended])
        self._declare()
        top = np.where(self.single, 0, p.l)
        self.i = np.repeat(np.arange(self.n), 2 * top + 1)
        self.m = np.concatenate([np.arange(-j, j + 1) for j in top])
        self.cl = p.l[self.i]
        # Rotation shifts the acoustic and the gravity modes, and in a dense
        # series each azimuthal order couples them anew. Otherwise components
        # are placed by the inertia of the central one, which holds while a
        # splitting is below the mode spacing.
        self.combs = spec.rotation == "combs"
        if self.combs:
            p.expand(self.i, self.m)
        # What roots.py solves for, components or modes: the mode of each, the central one of each mode, and the one of each component.
        everything = slice(None)
        self.mode, self.middle, self.solved = (self.i, self.m == 0, everything) if self.combs else (everything, everything, self.i)
        self.scaling = np.maximum(0.003 * d, 1.5 * self.res)
        self.usual_power = np.log(0.5 * np.pi * width * 10.0 * np.array([1.0, 1.5, 0.55, 0.075]))  # by degree
        self.power0 = self.usual_power[p.l]
        self.width0 = np.log(width)
        self.global_count = len(params)
        # Local derivative blocks are ordered by frequency, log power and log width.
        self.local_count = {"frequency": 1, "all": 3}[local_effects]
        self.residuals = params.block("residual", self.local_count * self.n)
        self.bg0 = len(params)
        # The background can move by one factor per radial order, in steps of 0.1 in ln.
        labels, self.section = np.unique(np.rint((self.freq - v) / d), return_inverse=True)
        self.B = 0.10 * np.eye(len(labels))[self.section]
        self.bg = params.block("background", self.B.shape[1])
        self.ndim = len(params)

    def _scatters(self, mixed):
        """Which modes share a scatter around the laws: {observable: {parameter: modes}}.

        The powers and widths of all mixed modes share one, so that the many dipoles hold the few quadrupoles. The frequencies of mixed
        quadrupoles have their own.
        """
        groups = {key: {key + "_scatter": ~mixed} for key in ("frequency", "amplitude", "linewidth")}
        if mixed.any():
            for key, group in groups.items():
                group["mixed_" + key + "_scatter"] = mixed
        quadrupoles = mixed & (self.l == 2)
        if quadrupoles.any():
            groups["frequency"] |= {"mixed_frequency_scatter": mixed & ~quadrupoles, "quadrupole_frequency_scatter": quadrupoles}
        return groups

    def _declare(self):
        """Declare the coordinates of powers, widths and rotation, with their steps."""
        add, spec = self.params.add, self.spec
        add("log_power", 0.9)
        add("log_width", 0.6)
        add("envelope_center", 0.2)  # in units of the envelope width
        add("envelope_width", 0.23)  # in ln
        add("width_slope", 1.5)  # exponent of the frequency
        for l in np.unique(self.l[self.l > 0]):
            add(f"visibility{l}", 0.35)  # in ln
        for l in self.blended:
            add(f"broadening{l}", 0.6)  # in ln, over the width of a radial mode
        # In ln. Acoustic powers and widths also scatter because the laws of the frequency are simple, mixed modes only about the inertia.
        for key, acoustic, mixed in (("frequency", 0.4, 0.4), ("amplitude", 0.35, 0.2), ("linewidth", 0.35, 0.2)):
            for name in self.scatters[key]:
                add(name, acoustic if name.startswith(key) else mixed)
        if spec.rotation != "none":
            add("cos_incl", 1.2)  # in logit
            add("log_split_p", self.prior_p[1])
        if spec.rotation in ("two_zone", "combs"):
            add("log_split_g", self.prior_g[1])
        if spec.magnetic:
            add("magnetic_shift", 0.8)  # in ln
            add("field_geometry", 1.4)  # in logit
        if spec.misaligned:
            add("cos_incl_p")  # quantiles of a uniform distribution, see axes
            add("azimuth_p")

    def coordinate(self, name, value):
        """The coordinate at which a splitting, a field or the inclination has this value. The inverse of rates and field."""
        median = {"log_split_g": self.prior_g[0], "log_split_p": self.prior_p[0], "magnetic_shift": self.scaling}
        if name in median:
            start = np.log(value / median[name])
        else:
            start = {"cos_incl": logit, "field_geometry": lambda a: np.log((a + 0.5) / (1.0 - a))}[name](value)
        return start / self.params.step[name]

    def rates(self, x):
        """cos(i) of the core, split_g and split_p, for the modes that split.

        split_g is the splitting of a pure dipole gravity mode, half the rotation rate of the core. split_p is that of a pure acoustic
        mode, the rotation rate of the outer layers.
        """

        change = self.params.change
        ci = expit(logit(np.cos(np.pi / 3)) + change("cos_incl", x))
        split_p = self.prior_p[0] * np.exp(change("log_split_p", x))
        if self.spec.rotation == "uniform":
            return ci, split_p, split_p
        return ci, self.prior_g[0] * np.exp(change("log_split_g", x)), split_p

    def rotation(self, x, z):
        """Splitting and cos(i) of every mode with inertia z, and split_g and split_p.

        A mode with one component is a multiplet seen from the pole: all of its power is in m = 0.
        """
        ci, split_g, split_p = self.rates(x)
        if self.spec.rotation == "uniform":
            split = split_p + np.zeros_like(z)
        elif self.spec.misaligned:
            split, ci = self.tilt(x, z)[:2]
        else:
            split = split_g * z * ledoux(self.l) + split_p * (1 - z)
        return np.where(self.single, 0.0, split), np.where(self.single, 1.0, ci), split_g, split_p

    def axes(self, x):
        """cos(i) and azimuth of the axis of the outer layers, and the cosine of its angle to the core axis.

        A standard normal prior on the coordinates makes the axis uniform over the sphere. The core points towards the observer. The
        azimuth covers half a turn, because its sign has no effect.
        """
        ci = self.rates(x)[0]
        ce = 2 * ndtr(self.params.change("cos_incl_p", x)) - 1
        azimuth = np.pi * ndtr(self.params.change("azimuth_p", x))
        return ce, azimuth, ci * ce + np.sqrt((1 - ci**2) * np.maximum(0.0, 1 - ce**2)) * np.cos(azimuth)

    def tilt(self, x, z):
        """Splitting and cos(i) of multiplets with inertia z, and both rotation rates projected on their axis.

        To first order a multiplet rotates around the sum of the two rotation vectors, weighted by its inertia in the core and in the
        outer layers.
        """
        ci, split_g, split_p = self.rates(x)
        ce, _, cosb = self.axes(x)
        a, b = z * split_g, (1 - z) * split_p
        split = np.sqrt((a - b) ** 2 + 2 * a * b * (1 + cosb) + (1e-6 * split_p) ** 2)
        return split, np.clip((a * ci + b * ce) / split, -1, 1), split_g * (a + b * cosb) / split, split_p * (b + a * cosb) / split

    def moved(self, x, z=None):
        """Shifts of the acoustic and gravity modes of every component, before they couple.

        z holds the inertias of the central components. Only misaligned rotation needs them: every multiplet then has its own axis.
        """
        if self.spec.misaligned:
            split_g, split_p = (a[..., self.i] for a in self.tilt(x, z)[2:])
        else:
            _, split_g, split_p = self.rates(x)
        acoustic, gravity = self.m * split_p, self.m * split_g * ledoux(self.cl)
        if self.spec.magnetic:
            strength, a = self.field(x)
            weight = np.where(self.m == 0, 1 - a, 1 + 0.5 * a)
            gravity = gravity + strength * weight * (self.v / self.roots.nu[self.i]) ** 3 * (self.cl == 1)
        return acoustic, gravity

    def field(self, x):
        """Magnetic shift at νmax and the geometry a, for the azimuthal orders of a dipole."""
        shift = self.scaling * np.exp(self.params.change("magnetic_shift", x))
        return shift, 1.5 * expit(self.params.change("field_geometry", x)) - 0.5

    def state(self, x, jac=False):
        """Frequency, ln power and ln width of every component at the coordinates x.

        With jac also what the tables need, by mode, and the derivatives. The first rows of these are those by the shared coordinates.
        Then come those by the residuals in frequency, power and width of the mode that a component belongs to.
        """
        nu, z, *slopes = self._solve(x, jac)
        residual = np.zeros((3, self.n))
        residual[: self.local_count] = x[self.residuals].reshape(self.local_count, self.n)
        scatter, strong, broad = (self._scatter(key, x) for key in self.scatters)
        wander = self._wander(nu, z)
        sigma = wander[0] * scatter[self.mode]
        power, width = self._laws(x, nu[self.middle])
        split, ci, split_g, split_p = self.rotation(x, z[self.middle])
        shares = visibility(self.cl, self.m, ci[self.i])
        inertia = np.log(np.maximum(1.0e-6, 1 - z))[self.solved]
        f = (nu + sigma * residual[0, self.mode])[self.solved]
        if not self.combs:
            f = f + split[self.i] * self.m
        state = np.array([f, (power + POWER_SCATTER * strong * residual[1])[self.i] + inertia + np.log(np.maximum(shares, 1.0e-24)),
                          (width + WIDTH_SCATTER * broad * residual[2])[self.i] + inertia])
        if not jac:
            return state
        aux = self._describe(state, nu, z, sigma, ci, split_g, split_p, inertia)
        return state, aux, self._derivatives(x, nu, z, *slopes, residual, wander, (scatter, strong, broad), ci, shares)

    def _solve(self, x, jac):
        """Frequencies and inertias on the pattern, of components or modes. With jac also their derivatives by the shared coordinates."""
        if not self.combs:
            return self.roots.solve(x, jac)
        moved = self.moved
        if self.spec.misaligned:
            # The axis of a multiplet follows the inertia of its central component.
            _, z, *slopes = self.roots.solve(x, jac)

            def moved(there):
                return self.moved(there, z + (there - x)[..., : len(slopes[1])] @ slopes[1] if slopes else z)

        return self.roots.solve_components(x, moved, self.global_count if jac else 0)

    def _wander(self, nu, z):
        """Scatter of the frequencies around the pattern before the fit, in μHz, and its derivatives by frequency and inertia."""
        ridge, period = RIDGE_SCATTER * self.d, 1.0e-6 * PERIOD_SCATTER
        size = np.hypot(ridge * (1 - z), z * nu**2 * period)
        return (size, 2 * (period * z) ** 2 * nu**3 / size, (period**2 * z * nu**4 - ridge**2 * (1 - z)) / size)

    def _scatter(self, key, x):
        """Scatter of an observable for every mode, relative to that before the fit."""
        change = np.zeros(self.n)
        for name, group in self.scatters[key].items():
            change += group * self.params.change(name, x)
        return np.exp(change)

    def _laws(self, x, nu, jac=False):
        """ln power and ln width of modes at the frequencies nu, without inertia and scatter.

        With jac their derivatives: those by the frequency, and those by the coordinates.
        """
        change, step = self.params.change, self.params.step
        narrow = np.exp(-change("envelope_width", x))
        r = ((nu - self.v) / self.env - change("envelope_center", x)) * narrow
        exponent, tilt = 3 + change("width_slope", x), np.log(nu / self.v)
        kinds = [(f"visibility{l}", 0, l) for l in (1, 2, 3) if f"visibility{l}" in self.params]
        kinds += [(f"broadening{l}", 1, l) for l in self.blended]
        if not jac:
            laws = [self.power0 + change("log_power", x) - 0.5 * r**2,
                    self.width0 + change("log_width", x) + np.maximum(-1.25, exponent * tilt)]
            for name, which, l in kinds:
                laws[which] = laws[which] + (self.l == l) * change(name, x)
            return laws
        free = exponent * tilt > -1.25
        partials = {
            "log_power": (step["log_power"], 0.0),
            "log_width": (0.0, step["log_width"]),
            "envelope_center": (step["envelope_center"] * r * narrow, 0.0),
            "envelope_width": (step["envelope_width"] * r**2, 0.0),
            "width_slope": (0.0, step["width_slope"] * free * tilt),
        }
        for name, which, l in kinds:
            unit = step[name] * (self.l == l)
            partials[name] = (0.0, unit) if which else (unit, 0.0)
        return (-r * narrow / self.env, free * exponent / nu), partials

    def _describe(self, state, nu, z, sigma, ci, split_g, split_p, inertia):
        """What the tables need, by mode. Splitting and asymmetry are those of the components with |m| = 1."""
        f, i, middle = state[0], self.i, self.m == 0
        low, high = (np.flatnonzero(self.m == j) for j in (-1, 1))
        split, asym = np.zeros((2, self.n))
        split[i[low]] = 0.5 * (f[high] - f[low])
        asym[i[low]] = f[high] + f[low] - 2 * f[middle][i[low]]
        whole = np.bincount(i, np.exp(state[1]), minlength=self.n)
        return dict(
            fc=f[middle],
            pattern=nu[self.middle],
            zeta=z[self.middle],
            sigma=sigma[self.middle],
            split=split,
            cosi=ci,
            split_g=split_g,
            split_p=split_p,
            asym=asym,
            power=whole,
            gamma=np.exp(state[2][middle]),
            shares=np.exp(state[1]) / whole[i],
            inertia=inertia,
        )

    def _derivatives(self, x, nu, z, dn, dz, residual, wander, scatters, ci, shares):
        """Derivatives of state(): dn and dz are those of the frequencies and inertias on the pattern."""
        i, index, step = self.i, self.params.index, self.params.step
        n, rows = self.global_count, len(dn)
        out = np.zeros((n + self.local_count, 3, len(i)))
        size, by_nu, by_z = wander
        off = scatters[0][self.mode] * residual[0, self.mode]
        out[:rows, 0] = (dn * (1 + off * by_nu) + dz * (off * by_z))[:, self.solved]
        # Along the pattern: the laws at the central component, and the inertia of each.
        along, partials = self._laws(x, nu[self.middle], True)
        lost = (dz * np.where(1 - z > 1.0e-6, -1 / np.maximum(1.0e-6, 1 - z), 0.0))[:, self.solved]
        for k, slope in enumerate(along, 1):
            out[:rows, k] = (dn[:, self.middle] * slope)[:, i] + lost
        for name, pair in partials.items():
            for k, value in enumerate(pair, 1):
                out[index[name], k] += np.broadcast_to(value, self.n)[i]
        # The residuals, and the scatters that scale them.
        spread = (size * scatters[0][self.mode])[self.solved], POWER_SCATTER * scatters[1][i], WIDTH_SCATTER * scatters[2][i]
        for k, (groups, unit) in enumerate(zip(self.scatters.values(), spread, strict=True)):
            for name, group in groups.items():
                out[index[name], k] += step[name] * group[i] * unit * residual[k, i]
            if k < self.local_count:
                out[n + k, k] = unit
        # Rotation: differences by its few coordinates and, in the last row, by the inertia.
        h, centre = 1.0e-6, z[self.middle]
        turning = [index[name] for name in ROTATION if name in self.params]
        near = np.tile(x, (len(turning) + 1, 1))
        near[np.arange(len(turning)), turning] += h
        inertias = np.tile(centre, (len(near), 1))
        inertias[-1] += h
        here, there = self.rotation(x, centre), self.rotation(near, inertias)
        split, cosi = ((np.broadcast_to(b, inertias.shape) - a) / h for a, b in zip(here[:2], there[:2], strict=True))
        more, less = (visibility(self.cl, self.m, ci[i] + e) for e in (h, -h))
        brighter = np.where(shares > 1.0e-24, (more - less) / (2 * h * np.maximum(shares, 1.0e-24)), 0.0)
        out[turning, 1] += cosi[:-1][:, i] * brighter
        if self.spec.misaligned:
            out[:rows, 1] += dz[:, self.middle][:, i] * cosi[-1][i] * brighter
        if not self.combs:
            out[turning, 0] += split[:-1][:, i] * self.m
            out[:rows, 0] += (dz * split[-1])[:, i] * self.m
        return out
