"""Find the comb of dense mixed dipoles in the bright bins of a spectrum.

Workflow: Level 0 of a giant. combs.py calls `search` for every range of period spacings.

In cycles, the condition for a mixed dipole mode at the period P is

    P / ΔΠ1 + g(ν; q, δν01) - ε_g = integer,

where g depends on the acoustic ridge, the coupling and the dipole offset, but not on ΔΠ1. A core splitting moves the outer
components by ±(δν / ΔΠ1) P² in the same phase. So the power on a comb is a Fourier sum over the bins, in which 1/ΔΠ1 and δν / ΔΠ1 are
plain frequencies. One matrix product per harmonic covers all spacings, splittings, couplings and offsets.

Three steps lead from a spectrum to a few starts:

grid      Every bin brighter than BRIGHT counts with the ln of its likelihood ratio, on a mode of unknown height against noise. The
          sum along the comb is maximised over the phase, for one, two and three lines per mode.
polish    The best points of the grid climb on the density of the same bins around the comb, which narrows in three stages. Points
          that arrive at the same comb are merged after each stage, so that others survive.
rank      The likelihood of all bins between the l = 0 and l = 2 ridges decides, with one height for all modes under the envelope.
"""

import numpy as np
from scipy.special import i0e

TAU = 2 * np.pi
REACH = 4.0  # half-width of the searched interval in Δν
RIDGES = 0.05, 0.07  # masked above l = 0 and below l = 2, in Δν
OCTUPOLE = 0.19, 0.25  # masked around l = 3, in Δν above l = 0
BRIGHT, MOST = 3.5, 400  # power/background of the bins that enter the search, and their largest number
TAIL = 0.08  # part of the bins expected on a mode
HARMONICS, WIDTH, PHASES = 4, 0.05, 16  # Fourier terms, width and trial phases of a comb line, in cycles
STEP, LONGEST = 0.12, 1500  # largest phase error between grid points, in cycles, and most spacings
PATTERNS = (1.0, 0.85), (0.08, 0.08), (0.4, 0.4)  # share of m = 0 in the grid, and at the start of the climb
SEEDS = 56
STAGES = (0.06, 35, 0.15, 20), (0.035, 25, 0.08, 14), (0.02, 20, 0.04, 14)  # width, steps, step length, combs kept
RAW = 8  # points of the grid that are ranked without a climb, which can lose a good one
LINEWIDTH = 0.12  # typical width of an acoustic mode, in μHz
BLUR = 0.05  # extra width of the lines in the ranking, in cycles
Q, D01 = (0.03, 0.6), (-0.1, 0.12)
SHIFTS = 0.0, -0.06, 0.06  # phases tried around each comb in the ranking


class TooFew(ValueError):
    """There are not enough bins, or bright bins, for a search."""


def _order(f, p, v):
    """Continuous radial order on the ridge p, and its derivative."""
    top = v / p["dnu"] - p["eps"]
    y = f / p["dnu"] - v / p["dnu"]
    root = np.sqrt(np.maximum(1 + 2 * p["curvature"] * y, 0.05))
    return top + 2 * y / (1 + root), 1 / (p["dnu"] * root)


def _weight(y, envelope):
    """ln likelihood ratio of bins on a mode of unknown height. The null case has a share TAIL of such bins too."""
    m = 1 + np.geomspace(1, 60, 8)[:, None] * np.maximum(envelope, 0.02)
    on = np.mean(np.exp(np.minimum(y, 500) * (1 - 1 / m)) / m, axis=0)  # the ratio saturates far below 500
    return np.log(on / (1 - TAIL + TAIL * on))


class Search:
    """The bins between the l = 0 and l = 2 ridges of p (dnu, eps, curvature, d02).

    A comb is a row of 1/ΔΠ1, phase at νmax, q, δν01, δν_core/ΔΠ1, and the share of power in the central component.
    """

    def __init__(self, f, y, v, p):
        d = p["dnu"]
        n, slope = _order(f, p, v)
        x = n - np.floor(n)
        keep = (x > RIDGES[0]) & (x < 1 - p["d02"] / d - RIDGES[1]) & (abs(f - v) < REACH * d)
        keep &= (x < OCTUPOLE[0]) | (x > OCTUPOLE[1])
        if keep.sum() < 200:
            raise TooFew("too few bins between the ridges")
        self.v, self.centre = v, 1e6 / v
        self.resolution = np.median(np.diff(f))
        self.y, self.envelope = y[keep], np.exp(-0.5 * ((f[keep] - v) / (0.28 * v**0.88)) ** 2)
        self.all = 1e6 / f[keep], n[keep], slope[keep]
        self.span = self.all[0][0] - self.all[0][-1]
        bright = np.flatnonzero(self.y > BRIGHT)
        if len(bright) < 5:
            raise TooFew("too few bright bins")
        self.height = np.clip(np.percentile(self.y[bright], 80), 3, 300)
        w = _weight(self.y[bright], self.envelope[bright])
        if len(bright) > MOST:
            top = np.sort(np.argsort(w)[-MOST:])
            bright, w = bright[top], w[top]
        self.w = w
        self.bright = tuple(a[bright] for a in self.all)

    @staticmethod
    def _coupling(bins, u, q, d01):
        """g in cycles, its derivatives by q and δν01, and (1 - ζ) / ζ of a comb."""
        period, n, slope = bins
        t = np.pi * (n - 0.5 - d01)
        sn, cs = np.sin(t), np.cos(t)
        size = sn**2 + (q * cs) ** 2
        return np.arctan2(q * cs, sn) / np.pi, cs * sn / size / np.pi, q / size, 1e6 * slope * q / (size * u * period**2)

    def grid(self, lo, hi, couplings, offsets, fastest):
        """The best different points of the grid between the spacings lo and hi, in seconds."""
        period = self.bright[0]
        u = np.linspace(1 / hi, 1 / lo, int(np.clip((1 / lo - 1 / hi) * self.span / STEP, 30, LONGEST)))
        top = fastest / lo
        r = np.linspace(0, top, int(np.clip(top * 1e-6 * np.quantile(period, 0.9) ** 2 / STEP, 4, 40)) + 1)
        pairs = [(q, x) for q in couplings for x in offsets]
        terms = [self._coupling(self.bright, (lo * hi) ** -0.5, q, x) for q, x in pairs]
        g = np.array([t[0] for t in terms])
        w = self.w / np.sqrt(1 + np.array([t[3] for t in terms]))  # acoustic modes are broad and say little
        turn = np.exp(TAU * 1j * np.outer(u, period - self.centre)).astype(np.complex64)
        outer = TAU * 1e-6 * r[:, None, None] * period**2
        phase = TAU * np.arange(PHASES) / PHASES
        damping = np.exp(-2 * (np.pi * WIDTH * np.arange(1, HARMONICS + 1)) ** 2)
        total = np.zeros((len(u), len(r) * len(pairs), PHASES), np.float32)
        power = np.ones_like(turn)
        for k, a in enumerate(damping, 1):
            power = power * turn
            comb = w * np.exp(TAU * 1j * k * g) * np.cos(k * outer)
            s = power @ comb.reshape(-1, len(period)).T.astype(np.complex64)
            basis = a * np.array([np.cos(k * phase), np.sin(k * phase)], np.float32)
            total += np.stack([s.real, s.imag], -1) @ basis
        noise = np.sqrt((w**2).sum(1) * (damping**2).sum() / 2)
        total = total.reshape(len(u), len(r), len(pairs), PHASES) / noise[:, None].astype(np.float32)
        z = np.full((len(PATTERNS), len(u), len(r)), -np.inf)
        where = np.zeros(z.shape, int)
        for i, (c, _) in enumerate(PATTERNS):
            part = slice(0, 1) if i == 0 else slice(1, None)
            t = (c * total[:, :1] + (1 - c) * total[:, part]).reshape(len(u), -1, len(pairs) * PHASES)
            where[i, :, part] = np.argmax(t, -1)
            z[i, :, part] = np.max(t, -1) / np.sqrt(c**2 + (1 - c) ** 2 / (1 if i == 0 else 2))
        z[:, r > fastest * u[:, None]] = -np.inf
        free, out = np.isfinite(z), []
        for flat in np.argsort(z, axis=None)[::-1]:
            i, j, k = np.unravel_index(flat, z.shape)
            if not free[i, j, k]:
                continue
            free[i, max(j - 1, 0) : j + 2, max(k - 1, 0) : k + 2] = False
            pair, e = divmod(where[i, j, k], PHASES)
            out.append((u[j], e / PHASES, *pairs[pair], r[k] if i else 0.3 * r[1], PATTERNS[i][1]))
            if len(out) == SEEDS:
                break
        return np.array(out)

    def _density(self, combs, width):
        """Weighted ln density of the bright bins around each comb, and its gradient at fixed linewidths."""
        u, e, q, d01, r, c = (combs[:, i, None] for i in range(6))
        period = self.bright[0]
        g, g_q, g_d01, acoustic = self._coupling(self.bright, u, q, d01)
        broad = LINEWIDTH * acoustic / (1 + acoustic) * 1e-6 * period**2 * (1 + acoustic) * u / 2.355
        kappa = 1 / (TAU**2 * (width**2 + broad**2))
        norm, x, shift = i0e(kappa), period - self.centre, 1e-6 * period**2

        def line(at):
            k = np.exp(kappa * (np.cos(TAU * at) - 1)) / norm
            return k, -TAU * kappa * np.sin(TAU * at) * k

        at, part = u * x + g - e, 0.6
        (k0, d0), (k1, d1), (k2, d2) = line(at), line(at + r * shift), line(at - r * shift)
        density = 1 - part + part * (c * k0 + (1 - c) / 2 * (k1 + k2))
        w = self.w * part / density
        move = w * (c * d0 + (1 - c) / 2 * (d1 + d2))
        grad = (move * x, -move, move * g_q, move * g_d01, w * (1 - c) / 2 * (d1 - d2) * shift, w * (k0 - (k1 + k2) / 2))
        return (self.w * np.log(density)).sum(1), np.stack([a.sum(1) for a in grad], 1)

    def polish(self, combs, lo, hi, fastest):
        """Climb from every comb while the lines narrow, and merge those that meet."""
        scale = np.array([0.1 / self.span, 0.02, 0.01, 0.005, 0.05e6 / np.median(self.bright[0]) ** 2, 0.1])
        low = np.array([1 / hi, -np.inf, Q[0], D01[0], 0, 0.02])
        high = np.array([1 / lo, np.inf, Q[1], D01[1], np.inf, 0.98])
        for width, steps, rate, most in STAGES:
            m, s = np.zeros_like(combs), np.zeros_like(combs)
            best, value = combs.copy(), np.full(len(combs), -np.inf)
            for i in range(1, steps + 1):
                now, grad = self._density(combs, width)
                up = now > value
                best[up], value[up] = combs[up], now[up]
                grad = grad * scale
                m, s = 0.9 * m + 0.1 * grad, 0.999 * s + 0.001 * grad**2
                step = m / (1 - 0.9**i) / (np.sqrt(s / (1 - 0.999**i)) + 1e-8)
                combs = np.clip(combs + rate * scale * step, low, high)
                combs[:, 4] = np.minimum(combs[:, 4], 1.2 * fastest * combs[:, 0])
            combs = best[self.distinct(best, value, most)]
        return combs

    def distinct(self, combs, value, most):
        """Indices of the best combs, the best first, without repetitions."""
        out = []
        for i in np.argsort(-value):
            du, de, *_, dr, _ = abs(combs[out] - combs[i]).T if out else np.empty((6, 0))
            same = (du * self.span < 0.1) & (abs((de + 0.5) % 1 - 0.5) < 0.05) & (dr * 1e-6 * self.centre**2 < 0.05)
            if not same.any():
                out.append(i)
            if len(out) == most:
                break
        return out

    def rank(self, combs):
        """Every comb as it is and without splitting, each with its best phase, and their gains in ln L.

        Both go on, because near the pole the outer components are faint and their distance changes little here.
        """
        combs = np.vstack([combs, np.where(np.arange(6) == 4, 0, combs)])
        trials = combs + np.multiply.outer(SHIFTS, np.arange(6) == 1)[:, None]
        gain = self._gain(trials.reshape(-1, 6)).reshape(len(trials), -1)
        best, i = gain.argmax(0), np.arange(len(combs))
        return trials[best, i], gain[best, i]

    def _gain(self, combs):
        """Gain in ln L over a flat spectrum, for the best of a few heights."""
        u, e, q, d01, r, c = (combs[:, i, None] for i in range(6))
        period = self.all[0]
        g, _, _, acoustic = self._coupling(self.all, u, q, d01)
        share = acoustic / (1 + acoustic)
        width = LINEWIDTH * share + self.resolution
        a = np.pi / 2 * np.clip(width * 1e-6 * period**2 * (1 + acoustic) * u + BLUR, 1e-4, 3)
        sinh2 = np.sinh(a) ** 2
        top = a * np.sinh(2 * a) / 2
        at, shift = u * (period - self.centre) + g - e, r * 1e-6 * period**2

        def line(at):
            return top / (sinh2 + np.sin(np.pi * at) ** 2)

        shape = self.envelope * LINEWIDTH * share / width
        shape = shape * (c * line(at) + (1 - c) / 2 * (line(at + shift) + line(at - shift)))
        out = []
        for h in self.height * np.geomspace(1 / 3, 3, 4):
            m = 1 + h * shape
            out.append((self.y * (1 - 1 / m) - np.log(m)).sum(1))
        return np.max(out, 0)


def search(f, y, v, p, spacing, couplings, offsets, fastest):
    """Combs on the ridge p with a period spacing in the range (lo, hi) = spacing, the best first.

    fastest is the largest core splitting in μHz. Returns dictionaries with dpi, eps_g, q, d01, rot (core splitting) and c0 (share of the
    central component).
    """
    s = Search(f, y, v, p)
    seeds = s.grid(*spacing, couplings, offsets, fastest)
    combs = s.polish(seeds, *spacing, fastest)
    combs, gain = s.rank(np.vstack([combs, seeds[:RAW]]))
    return [
        {"dpi": 1 / u, "eps_g": (e + s.centre * u) % 1, "q": q, "d01": x, "rot": r / u, "c0": c}
        for u, e, q, x, r, c in combs[s.distinct(combs, gain, len(combs))].tolist()
    ]
