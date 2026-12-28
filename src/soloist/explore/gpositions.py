"""Find the individual gravity modes in stars with few of them.

Workflow: Level 0 of a subgiant. starts.py calls `positions` for every candidate ridge. The results are starts for full fits.

An early subgiant shows a handful of gravity modes. They follow one series of periods, ΔΠ₁ (n + ε), that begins with the first
gravity mode at n = 1, and each departs a little from it. The search uses the phase and the scatter that stellar models have (FIRST
and DEPARTURE in modes/model/resonances.py), like the full fit. Without them, few modes would allow many spacings. For a given radial ridge it
returns the best few sets of positions, each with a period spacing, a coupling strength and a dipole offset.

The spectrum is used once, to make a map of the evidence for a dipole peak at every frequency. No peaks are detected and there is no
threshold. A set of positions is scored by reading this map at all dipole frequencies that it predicts. So a mode predicted where
there is no power counts against the set, and no peak counts for two modes.

Frequencies are in μHz, periods in seconds, phases in cycles. The scores only rank the starts, they do not enter the likelihood or
its priors. A gain over the pattern without gravity modes is no evidence of mixed modes: broad or very strong acoustic peaks give
one too.

Validation, on 38 Kepler subgiants with a published mode list: the first start predicts 423 of 472 dipole modes within 0.02 Δν, and
the best of the returned starts 431. The best regular pattern predicts 324. For single modes this can be chance.
"""

import numpy as np

from ..modes.model.resonances import DEPARTURE, FIRST, FIRST_WIDTH, absolute_phase

FRACTIONS = np.array([1.0, 0.6, 0.35, 0.2, 0.1])  # 1 - ζ of the tabulated peaks
HEIGHTS = np.array([0.35, 1.0, 2.2])  # relative to the smooth envelope
MAX_ORDERS = 10
SERIES = 4  # gravity modes in the window from which a strictly regular start is tried too
NAMES = ("dpi", "eps_g", "q", "q_slope", "d01", "d01_slope")
LIMITS = {"q": (0.02, 0.8), "d01": (-0.12, 0.10), "q_slope": (-6, 6), "d01_slope": (-0.03, 0.03)}
CELL, BISECT, NEWTON = 0.3, 3, 4  # root search: cells in Δν, halvings, then Newton steps
DENSITY = 0.97  # gravity modes per radial order above which a series is used


class Evidence:
    """The map: ln likelihood ratio of one more dipole peak, at any frequency and 1 - ζ. p is the radial ridge."""

    def __init__(self, f, y, v, p):
        if not 0 < p["dnu"] or not f[0] < v < f[-1]:
            raise ValueError("expected a positive large separation and numax inside the window")
        self.ridge = p  # dnu, eps, curvature and d02
        self.v, self.d = v, float(p["dnu"])
        d = self.d
        self.n0 = np.rint(v / d - p["eps"])
        self.a = d * (self.n0 + p["eps"])
        self.c = 0.5 * d * p["curvature"]
        self.d02 = p["d02"]
        self.lo, self.hi = f[0], f[-1]
        res = np.median(np.diff(f))
        k = max(1, int(round(0.002 * d / res)))
        n = len(f) // k * k
        self.f = f[:n].reshape(-1, k).mean(1)
        self.y = y[:n].reshape(-1, k).mean(1)
        self.k, self.step = k, k * res
        self.env = 0.66 * v**0.88 / 2.355
        self._even()
        self._map()

    def order(self, nu):
        """Acoustic radial order at nu, counted from the one closest to νmax, and its slope."""
        h = nu - self.a
        root = np.sqrt(np.maximum(0.05 * self.d**2, self.d**2 + 4 * self.c * h))
        return 2 * h / (self.d + root), 1 / root

    def _law(self, nu):
        """Height and width of an acoustic mode at nu."""
        height = self.height * np.exp(-0.5 * ((nu - self.v) / self.env) ** 2)
        width = self.width * np.maximum(np.exp(-1.25), (nu / self.v) ** 3)
        return height, width

    def _line(self, x, height, width):
        """A Lorentzian at the distance x from its centre, broadened by the bins."""
        w = width + self.step
        return height * width / w / (1 + (2 * x / w) ** 2)

    def loss(self, mu):
        """-ln L of every bin for the mean spectrum mu."""
        return self.k * (np.log(mu) + self.y / mu)

    def _even(self):
        """Describe the l = 0 and 2 modes: smooth ridges, then a small move of every pair. The map is made on top of them."""
        d = self.d
        n = np.arange(np.floor(self.order(self.lo)[0]), np.ceil(self.order(self.hi)[0]) + 1)
        nu0 = self.a + d * n + self.c * n**2
        keep = (nu0 > self.lo) & (nu0 - self.d02 < self.hi)
        self.n, self.nu0 = n[keep], nu0[keep]
        near = np.min(np.abs(self.f[:, None] - np.r_[self.nu0, self.nu0 - self.d02]), axis=1) < 0.06 * d
        best = np.inf
        for width in d * np.geomspace(0.003, 0.09, 9):
            self.width, self.height = width, 1.0
            shape = np.zeros(len(self.f))
            for nu, vis in [(x, 1.0) for x in self.nu0] + [(x - self.d02, 0.55) for x in self.nu0]:
                h, w = self._law(nu)
                shape += self._line(self.f - nu, vis * h, w)
            for height in np.geomspace(0.3, 300, 19):
                val = self.loss(1 + height * shape)[near].sum()
                if val < best:
                    best, keep = val, (width, height)
        self.width, self.height = keep
        mu = np.ones(len(self.f))
        scales = np.array([0.15, 0.5, 1.0, 1.8, 3.0])
        self.radial = self.nu0.copy()
        for i, nu in enumerate(self.nu0):
            b = slice(*np.searchsorted(self.f, [nu - self.d02 - 0.09 * d, nu + 0.09 * d]))
            if b.stop - b.start < 4:
                continue
            x, y = self.f[b], self.y[b]
            h, w = self._law(nu)
            top = None
            for shift in np.linspace(-0.012, 0.012, 9) * d:
                one = self._line(x - nu - shift, h, w)
                two = self._line(x - nu - shift + self.d02, 0.55 * h, w)
                m = 1 + scales[:, None, None] * one + scales[None, :, None] * two
                val = (self.k * (np.log(m) + y / m)).sum(-1)
                val = val + 0.5 * (shift / (0.005 * d)) ** 2
                val = val + 0.5 * (np.log(scales)[:, None] ** 2 + np.log(scales) ** 2)
                j = np.unravel_index(val.argmin(), val.shape)
                if top is None or val[j] < top[0]:
                    top = val[j], shift, scales[j[0]], scales[j[1]]
            _, shift, s0, s2 = top
            self.radial[i] = nu + shift
            mu += self._line(self.f - nu - shift, s0 * h, w)
            mu += self._line(self.f - nu - shift + self.d02, 0.55 * s2 * h, w)
        self.mu = mu

    def _map(self):
        """Make the map, averaged over a few heights of the peak."""
        n = len(self.f)
        height, width = self._law(self.f)
        table = np.zeros((len(HEIGHTS), len(FRACTIONS), n))
        for i, frac in enumerate(FRACTIONS):
            w = width * frac
            reach = int(min(3 * (w.max() + self.step), 0.12 * self.d) / self.step) + 1
            for m in range(-reach, reach + 1):
                j = np.arange(max(0, -m), min(n, n - m))
                base, y = self.mu[j + m], self.y[j + m]
                line = self._line(m * self.step, 1.5 * height[j], w[j])
                for s, scale in enumerate(HEIGHTS):
                    new = base + scale * line
                    table[s, i, j] += self.k * (np.log(base / new) + y * (1 / base - 1 / new))
        top = table.max(axis=0)
        self.raw = top + np.log(np.exp(table - top).mean(axis=0))
        self.tables = {}

    def blurred(self, sigma):
        """The best evidence near every frequency, less a price for the distance in units of sigma (in Δν)."""
        if sigma not in self.tables:
            out, where = [], []
            for frac, e in zip(FRACTIONS, self.raw, strict=True):
                s = max(sigma * self.d * (0.25 + 0.75 * frac), 0.7 * self.step)
                best, at = e.copy(), np.arange(len(e))
                for m in range(1, int(3 * s / self.step) + 1):
                    cost = 0.5 * (m * self.step / s) ** 2
                    for sign in (-1, 1):
                        trial = np.full(len(e), -np.inf)
                        if sign > 0:
                            trial[:-m] = e[m:] - cost
                        else:
                            trial[m:] = e[:-m] - cost
                        use = trial > best
                        best[use] = trial[use]
                        at[use] = (np.arange(len(e)) + sign * m)[use]
                out.append(best)
                where.append(at)
            self.tables[sigma] = np.array(out), np.array(where)
        return self.tables[sigma]


class Warp:
    """Gravity order through displaced positions, one set per row.

    This is the map of resonances.SmoothOrder, for many patterns at once. The neighbours just outside the displaced modes keep their
    regular position. first is the order of the first displaced mode and count their number. Rows are filled with zeros to one length.
    """

    def __init__(self, first, offsets, count):
        rows, n = offsets.shape
        k = np.arange(n + 2)
        knots = first[:, None] + k - 1.0
        base = np.concatenate([knots[:, :1], knots], axis=1)
        knots[:, 1:-1] += offsets
        width = np.diff(knots, axis=1)
        rate = np.ones((rows, n + 4))
        rate[:, 2:-2] = np.where(k[1:-1] <= count[:, None], 2 / (width[:, :-1] + width[:, 1:]), 1.0)
        h = np.ones((rows, n + 3))
        h[:, 1:-1] = width
        a, b = rate[:, :-1] * h, rate[:, 1:] * h
        start = np.concatenate([knots[:, :1], knots], axis=1)
        self.first, self.last, self.size = first, count + 1.0, n + 3
        self.table = [t.ravel() for t in (start, base, h, a, 10 - 6 * a - 4 * b, 8 * a + 7 * b - 15, 6 - 3 * a - 3 * b)]

    def __call__(self, g, r, slope):
        # A mode moves by less than half an order, so one comparison finds the segment.
        i = r * self.size + np.clip(np.rint(g - self.first[r] + 1), 0, self.last[r]).astype(np.intp)
        i += g >= self.table[0][i + 1]
        start, base, h, a, c3, c4, c5 = (t[i] for t in self.table)
        t = (g - start) / h
        t2 = t * t
        u = base + t * (a + t2 * (c3 + t * (c4 + t * c5)))
        return u, (a + t2 * (3 * c3 + t * (4 * c4 + t * 5 * c5))) / h if slope else None


class Search:
    """Scores many trial patterns at once.

    A set of patterns x holds one array per parameter, with one value per pattern. Displaced modes add first, count and the
    two-dimensional offsets.
    """

    def __init__(self, evidence):
        self.e = e = evidence
        # The phase rises with frequency, so a coarse grid counts the modes in each cell.
        self.grid = np.linspace(e.lo, e.hi, int(np.ceil((e.hi - e.lo) / (CELL * e.d))) + 1)

    def phase(self, nu, x, r, warp, slope=False):
        """Joint phase of the coupling relation at frequencies nu of the patterns r. With slope also its derivative."""
        e = self.e
        p, dp = e.order(nu)
        eps = x["eps_g"][r]
        g = 1e6 / nu / x["dpi"][r] - eps
        dg = -(g + eps) / nu
        if warp is not None:
            g, rate = warp(g, r, slope)
            dg = dg * rate if slope else dg
        d01, q_slope = x["d01_slope"][r], x["q_slope"][r]
        q = np.clip(x["q"][r] * np.exp(q_slope * (nu / e.v - 1)), 0.005, 0.95)
        y = np.maximum(g - 0.5, 0)
        k = np.floor(y + 0.5)
        c = np.tan(np.pi * (y - k))
        out = p - 0.5 - x["d01"][r] - d01 * (nu - e.v) / e.d - k - np.arctan(q * c) / np.pi
        if not slope:
            return out, None
        turn = ((g > 0.5) * (1 + c * c) * dg + c * q_slope / e.v / np.pi) * q / (1 + (q * c) ** 2)
        return out, dp - d01 / e.d - turn

    def roots(self, x):
        """All dipole modes in the window: their pattern, frequency and 1 - ζ."""
        rows, n = len(x["dpi"]), len(self.grid)
        warp = Warp(x["first"], x["offsets"], x["count"]) if "offsets" in x else None
        cell = np.floor(self.phase(np.tile(self.grid, rows), x, np.repeat(np.arange(rows), n), warp)[0]).reshape(rows, n)
        r, j = np.nonzero(np.diff(cell, axis=1) > 0)
        count = (cell[r, j + 1] - cell[r, j]).astype(int)
        # A cell with several modes is repeated, with one target each.
        nth = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        r, j = np.repeat(r, count), np.repeat(j, count)
        target = cell[r, j] + 1 + nth
        lo, hi = self.grid[j], self.grid[j + 1]
        new = lo                                               # set by the first Newton step
        for i in range(BISECT + NEWTON):
            nu = 0.5 * (lo + hi) if i <= BISECT else np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
            value, slope = self.phase(nu, x, r, warp, i >= BISECT)
            below = value < target
            lo, hi = np.where(below, nu, lo), np.where(below, hi, nu)
            if slope is not None:
                new = nu - (value - target) / np.maximum(slope, 1e-12)
        nu = np.clip(new, lo, hi)
        slope = self.phase(nu, x, r, warp, True)[1]
        return r, nu, np.clip(self.e.order(nu)[1] / np.maximum(slope, 1e-12), 0.0, 1.0), rows

    def score(self, x, sigma):
        """The evidence of every pattern, less the price of its displacements."""
        r, nu, frac, rows = self.roots(x)
        table, where = self.e.blurred(sigma)
        j = np.clip(np.rint((nu - self.e.f[0]) / self.e.step).astype(int), 0, table.shape[1] - 1)
        z = np.interp(-frac, -FRACTIONS, np.arange(len(FRACTIONS)))
        i = np.minimum(z.astype(int), len(FRACTIONS) - 2)
        z = z - i
        val = (1 - z) * table[i, j] + z * table[i + 1, j]
        # Gravity-dominated modes fade out below the smallest tabulated 1 - ζ.
        val = np.where(frac < FRACTIONS[-1], val * frac / FRACTIONS[-1], val)
        total = np.bincount(r, val, minlength=rows)
        # Two neighbours within one acoustic linewidth are paid once. Otherwise a
        # dense comb collects the noise spikes inside a single broad peak.
        at = where[np.where(z > 0.5, i + 1, i), j]
        reach = np.maximum(0.012 * self.e.d, self.e._law(nu[1:])[1])
        same = (r[1:] == r[:-1]) & (np.abs(at[1:] - at[:-1]) * self.e.step < reach)
        double = np.where(same, np.maximum(np.minimum(val[1:], val[:-1]), 0), 0)
        total -= np.bincount(r[1:], double, minlength=rows)
        # Mild preferences only, in the spirit of the priors of the full fit.
        total = total - 0.5 * (((x["d01"] + 0.02) / 0.04) ** 2 + (x["d01_slope"] / 0.01) ** 2)
        total = total - 0.5 * ((np.log(x["q"] / 0.18) / 0.9) ** 2 + (x["q_slope"] / 3) ** 2)
        total = total - 0.5 * ((x["eps_g"] - FIRST) / FIRST_WIDTH) ** 2
        if "offsets" in x:
            total = total - 0.5 * ((x["offsets"] / DEPARTURE) ** 2).sum(axis=1)
        return total


def _rows(dpi, eps_g, q, d01, **other):
    """A set of patterns from arrays of parameters. Both slopes are zero unless given."""
    x = {k: np.atleast_1d(np.asarray(v, float)) for k, v in dict(dpi=dpi, eps_g=eps_g, q=q, d01=d01, **other).items()}
    return {"q_slope": np.zeros(len(x["dpi"])), "d01_slope": np.zeros(len(x["dpi"])), **x}


def _pick(x, i):
    """Some patterns of a set."""
    return {k: a[i] for k, a in x.items()}


def _join(rows):
    """Several sets as one."""
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}


def orders_in(lo, hi, dpi, eps):
    """First and last gravity order inside the window, counted as in the full model."""
    return (max(1, int(np.ceil(1e6 / (hi * dpi) - eps))), int(np.floor(1e6 / (lo * dpi) - eps)))


def _bound(orders, eps):
    """Largest displacement that a mode of this order may have."""
    n = np.maximum(np.rint(orders + eps - 1.65), 1.0)
    return np.minimum(0.30, 1.5 / n)


class Distinct:
    """The series kept so far. Two that stay in step across the window count as one start."""

    def __init__(self, e):
        self.nu, self.phases = np.array([e.lo, e.v, e.hi]), []

    def add(self, dpi, eps):
        """Keep the series if it is a new one. Returns whether it is."""
        g = 1e6 / self.nu / dpi - eps
        if any(np.all(abs((g - o + 0.5) % 1 - 0.5) < 0.15) for o in self.phases):
            return False
        self.phases.append(g)
        return True


def _regular(search, chunk=400):
    """Coarse scan of regular series. They are only the scaffold for the positions."""
    e = search.e
    span = 1e6 / e.lo - 1e6 / e.hi
    low = max(55.0, 1e6 * e.d / (e.v**2 * DENSITY), span / MAX_ORDERS)
    high = max(1.05 * low, min(1600.0, 1e6 / e.lo / (0.5 + FIRST)))
    n = int(np.clip(np.ceil((1 / low - 1 / high) * span / 0.12), 6, 90))
    rate, eps, q, d01 = (a.ravel() for a in np.meshgrid(
        np.linspace(1 / high, 1 / low, n), np.arange(14) / 14, [0.07, 0.15, 0.3], [-0.055, -0.02, 0.015], indexing="ij"))
    # The phase refers to the middle of the window, so that it does not swing with the spacing.
    eps = absolute_phase(eps + rate * 1e6 / e.v)
    dpi = 1 / rate
    ok = np.floor(1e6 / (e.lo * dpi) - eps) >= np.maximum(1, np.ceil(1e6 / (e.hi * dpi) - eps))
    dpi, eps, q, d01 = (a[ok] for a in (dpi, eps, q, d01))
    return dpi, eps, q, d01, _rate(search, dpi, eps, q, d01, chunk)


def _rate(search, dpi, eps, q, d01, chunk=400):
    """Scores of many regular series at the coarse tolerance."""
    val = []
    for i in range(0, len(dpi), chunk):
        b = slice(i, i + chunk)
        val.append(search.score(_rows(dpi[b], eps[b], q[b], d01[b]), 0.012))
    return np.concatenate(val) if val else np.empty(0)


def _nearby(search, x, slips=1.5, keep=3):
    """The series itself, and the best ones whose phase slips by up to a few cycles over the window.

    Neighbouring spacings are separate maxima. Moving one parameter at a time cannot get from one to the next.
    """
    e = search.e
    span = 1e6 / e.lo - 1e6 / e.hi
    rate = 1 / x["dpi"][0] + np.arange(-slips, slips + 0.01, 0.125) / span
    rate, eps, q, d01 = (a.ravel() for a in np.meshgrid(
        rate[(rate > 1 / 1600) & (rate < 1 / 55)], np.arange(12) / 12, [0.12, 0.25], [-0.04, 0.0], indexing="ij"))
    dpi, eps = 1 / rate, absolute_phase(eps - rate * 1e6 / e.v)
    val = _rate(search, dpi, eps, q, d01)
    out, distinct = [x], Distinct(e)
    for i in np.argsort(-val):
        if len(out) > keep:
            break
        if distinct.add(dpi[i], eps[i]):
            out.append(dict(x, dpi=dpi[[i]], eps_g=eps[[i]], q=q[[i]], d01=d01[[i]]))
    return _join(out)


def _polish(search, x, sigmas=(0.009, 0.006, 0.006)):
    """Improve every pattern: one gravity mode at a time, then the smooth terms, until nothing helps. Returns the patterns and scores.

    All rows go through the same moves together, only to save time.
    """
    x = {k: a.copy() for k, a in x.items()}
    e = search.e
    best = np.full(len(x["dpi"]), -np.inf)

    def attempt(rows, sigma, **trials):
        """Try values for these rows (one line per row), and keep the best one wherever it is an improvement."""
        n = next(iter(trials.values())).shape[1]
        many = {k: np.repeat(a[rows], n, axis=0) for k, a in x.items()}
        for name, value in trials.items():
            if name.startswith("offset"):
                many["offsets"][:, int(name[6:])] = value.ravel()
            else:
                many[name] = value.ravel()
        val = search.score(many, sigma).reshape(-1, n)
        i = val.argmax(axis=1)
        top = val[np.arange(len(rows)), i]
        better = top > best[rows] + 1e-6
        at = (np.arange(len(rows)) * n + i)[better]
        for k in x:
            x[k][rows[better]] = many[k][at]
        best[rows[better]] = top[better]

    for sigma in sigmas:
        best[:] = search.score(x, sigma)
        rows = np.arange(len(best))
        for _ in range(4):
            start = best.copy()
            for k in range(x["offsets"].shape[1] if "offsets" in x else 0):
                r = rows[x["count"][rows] > k]
                if len(r):
                    b = _bound(x["first"][r] + k, x["scaffold"][r])[:, None]
                    near = np.clip(x["offsets"][r, k][:, None] + np.linspace(-0.08, 0.08, 9) * b, -0.95 * b, 0.95 * b)
                    attempt(r, sigma, **{f"offset{k}": np.concatenate([np.linspace(-0.95, 0.95, 25) * b, near], axis=1)})
            if "offsets" not in x:
                # Spacing of a regular series, holding the gravity phase at numax.
                now = 1 / x["dpi"][rows][:, None]
                slip = np.linspace(-0.4, 0.4, 33) * (sigma / sigmas[0])
                rate = np.clip(now + slip / (1e6 / e.lo - 1e6 / e.hi), 1 / 1600, 1 / 55)
                attempt(rows, sigma, dpi=1 / rate, eps_g=x["eps_g"][rows][:, None] + (rate - now) * 1e6 / e.v)
            for name, size in (("q", None), ("d01", 0.02), ("q_slope", 1.5), ("d01_slope", 0.006), ("eps_g", 0.12)):
                now, move = x[name][rows][:, None], np.linspace(-1, 1, 13)
                trial = now * np.exp(0.6 * move) if name == "q" else now + size * move
                attempt(rows, sigma, **{name: np.clip(trial, *LIMITS[name]) if name in LIMITS else trial})
            rows = rows[best[rows] - start[rows] >= 0.1]
            if not len(rows):
                break
    return x, best


def positions(evidence, *, limit=3, scaffolds=14, series=()):
    """The best sets of gravity-mode positions on one radial ridge, the best first.

    Each is a dictionary with the parameters of a start (including g_periods in seconds), the frequencies of the gravity modes, the
    predicted dipole frequencies, and gain: the ln likelihood ratio over the best dipole ridge without gravity modes. The list is
    empty if no gravity mode of a sparse pattern can lie in the window.

    With SERIES or more gravity modes in the window, up to `limit` strictly regular series are added. They are marked regular and have
    no g_periods. They are other starts of the same model, in which the modes can depart again. series holds the parameters of regular
    patterns (dpi, eps_g, q, d01) that compete with these. They help in stars with about one gravity mode per radial order or more.
    """
    e, s = evidence, Search(evidence)
    acoustic = _acoustic(s)
    dpi, eps, q, d01, val = _regular(s)
    found, used = [], []
    for i in np.argsort(-val):
        first, last = orders_in(e.lo, e.hi, dpi[i], eps[i])
        n = last - first + 1
        if not 1 <= n <= MAX_ORDERS:
            continue
        nu_g = 1e6 / (dpi[i] * (np.arange(first, last + 1) + eps[i]))
        if any(len(nu_g) == len(o) and np.all(abs(nu_g - o) < 0.35 * e.d) for o in used):
            continue
        used.append(nu_g)
        x = _rows(dpi[i], eps[i], q[i], d01[i], first=first, count=n, scaffold=eps[i])
        found.append(dict(x, offsets=np.zeros((1, MAX_ORDERS))))
        if len(used) == scaffolds:
            break
    found = _finish(s, found, acoustic)
    regular = _series(s, (dpi, eps, q, d01, val), acoustic)
    for q in series:
        x = {k: np.array([float(q.get(k, 0.0))]) for k in NAMES}
        x["eps_g"] = absolute_phase(x["eps_g"])
        tried, val = _polish(s, _nearby(s, x))
        regular.append(_describe(s, _pick(tried, [val.argmax()]), val.max(), acoustic))
    for a in regular:
        a["regular"] = True
    out = _best(found, limit, 0.02 * e.d) + _best(regular, limit, 0.02 * e.d)
    return sorted(out, key=lambda a: -a["score"])


def _finish(s, rows, acoustic, **kw):
    """Polish starts together, and describe each."""
    if not rows:
        return []
    x, val = _polish(s, _join(rows), **kw)
    return [_describe(s, _pick(x, [i]), val[i], acoustic) for i in range(len(val))]


def _series(s, scan, acoustic, scaffolds=24):
    """Strictly regular series from a wide choice of spacings, at a loose tolerance first."""
    e = s.e
    dpi, eps, q, d01, val = scan
    out, distinct = [], Distinct(e)
    for i in np.argsort(-val):
        first, last = orders_in(e.lo, e.hi, dpi[i], eps[i])
        if SERIES <= last - first + 1 <= MAX_ORDERS and distinct.add(dpi[i], eps[i]):
            out.append(_rows(dpi[i], eps[i], q[i], d01[i]))
        if len(out) == scaffolds:
            break
    out = _finish(s, out, acoustic, sigmas=(0.012, 0.009, 0.006, 0.006))
    # Different scaffolds can end in one series. Keep each once.
    distinct = Distinct(e)
    return [a for a in sorted(out, key=lambda a: -a["score"]) if distinct.add(a["parameters"]["dpi"], a["parameters"]["eps_g"])]


def _best(found, limit, tolerance):
    """The highest scores among starts that predict different visible dipole modes."""
    out = []
    for a in sorted(found, key=lambda a: -a["score"]):
        a_nu = np.array(a["nu"])[np.array(a["inertia"]) < 0.9]
        if not any(_same(a_nu, np.array(b["nu"])[np.array(b["inertia"]) < 0.9], tolerance) for b in out):
            out.append(a)
        if len(out) == limit:
            break
    return out


def ridge_score(e):
    """ln likelihood ratio of the l = 0 and 2 ridges together with the best acoustic dipoles."""
    return float(np.sum(e.loss(np.ones(len(e.f))) - e.loss(e.mu))) + _acoustic(Search(e))


def _acoustic(s):
    """The pattern without gravity modes: its period spacing is beyond any mode in the window."""
    off, slope = (a.ravel() for a in np.meshgrid(np.linspace(-0.09, 0.07, 41), np.linspace(-0.015, 0.015, 7)))
    flat = _rows(np.full(len(off), 1e9), np.full(len(off), FIRST), np.full(len(off), 0.18), off, d01_slope=slope)
    return float(s.score(flat, 0.006).max())


def _describe(s, x, best, acoustic):
    e = s.e
    new = {**{k: float(e.ridge[k]) for k in ("dnu", "eps", "curvature", "d02")}, **{k: float(x[k][0]) for k in NAMES}}
    dpi, eps = new["dpi"], new["eps_g"]
    if "offsets" in x:
        n = int(x["count"][0])
        periods = dpi * (x["first"][0] + np.arange(n) + x["offsets"][0, :n] + eps)
        new["g_periods"] = [float(a) for a in periods]
    else:
        first, last = orders_in(e.lo, e.hi, dpi, eps)
        periods = dpi * (np.arange(first, last + 1) + eps)
    inside = (1e6 / periods > e.lo) & (1e6 / periods < e.hi)
    _, nu, frac, _ = s.roots(x)
    return dict(parameters=new, nu_g=[float(a) for a in 1e6 / periods[inside]], nu=[float(a) for a in nu], regular=False,
                inertia=[float(1 - a) for a in frac], score=float(best), gain=float(best - acoustic), acoustic=acoustic)


def _same(a, b, tolerance):
    """Whether two starts predict the same visible dipole modes, and so count as one."""
    return len(a) == len(b) and bool(np.all(abs(a - b) < tolerance))
