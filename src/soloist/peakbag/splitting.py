"""Other core splittings that may explain the spectrum as well as the fitted one.

Workflow: explore.py tries them after the short fit of a giant. The test for a core field starts from them
(extensions/magnetic_splitting.py).

The combs of the azimuthal orders can line up with the peaks at several splittings, and a fit cannot cross from one to the next.
Also, the comb taken for the central component can be an outer one. So the likelihood is scanned over the splitting and these
displacements, with everything else held at the fit.
"""

import numpy as np

from .physics import visibility

STEP = 0.12  # of the mode spacing at νmax
FASTEST = 1.0  # μHz
CENTRES = 0.0, 1.0, -1.0  # displacement of the central component, in splittings
WORTH = 70.0  # loss of ln L before the other parameters have adjusted
COSI2 = np.array([0.03, 0.15, 0.35, 0.6, 0.85])  # the inclination is free at every splitting


def scan(model, x, dpi):
    """Local maxima over the splitting, the best first.

    x holds the coordinates of a fit with period spacing dpi. Returns rows with the splitting in μHz, inclination in degrees,
    displacement and ln L.
    """
    roots = model.roots
    dipole = model.cl == 1
    height, width, fixed = _parts(model, x)
    centre, sides = dipole & (model.m == 0), dipole & (model.m != 0)
    spacing = dpi * model.v**2 * 1e-6
    rates = np.arange(0.5 * STEP * spacing, FASTEST, STEP * spacing)
    y, j = x.copy(), model.params.index["log_split_g"]
    now = float(model.rotation(x, np.zeros(1))[2][0])
    rows = []
    for s in CENTRES:
        loss = np.empty((len(rates), len(COSI2)))
        for k, rate in enumerate(rates):
            y[j] = x[j] + np.log(rate / now) / model.prior_g[1]

            def moved(z, s=s, rate=rate):
                acoustic, gravity = model.moved(z)
                return acoustic, gravity + s * rate * dipole

            nu, zeta = roots.solve_components(y, moved)
            inertia = np.log(np.maximum(1e-6, 1 - zeta))
            a, b = (_spectrum(model, nu, height + inertia, width + inertia, use) for use in (centre, sides))
            mu = fixed + COSI2[:, None] * a + 0.5 * (1 - COSI2[:, None]) * b
            loss[k] = np.sum(np.log(mu) + model.snr / mu, axis=1)
        best = -loss.min(axis=1)
        peak = (best >= np.r_[-np.inf, best[:-1]]) & (best >= np.r_[best[1:], -np.inf])
        incl = np.degrees(np.arccos(np.sqrt(COSI2[loss.argmin(axis=1)])))
        rows.extend((float(rates[k]), float(incl[k]), s, float(best[k])) for k in np.flatnonzero(peak))
    roots.forget()
    return sorted(rows, key=lambda r: -r[3])


def alternatives(model, x, row, limit=2):
    """Starts with another splitting, or another central component, than the fit in row."""
    out = []
    scale = 0.5 * STEP * row["dpi"] * model.v**2 * 1e-6
    best = -model.evaluate(x)[0]
    for rate, incl, s, score in scan(model, x, row["dpi"]):
        if score < best - WORTH or len(out) == limit:
            break
        if s == 0 and abs(rate - row["split_g"]) < 2 * scale:
            continue  # the fit itself
        dpi, eps_g = displaced(row["dpi"], row["eps_g"], model.v, s * rate)
        out.append({"dpi": dpi, "eps_g": eps_g, "q": row["q"], "d01": row["d01"], "rot": rate, "incl": incl})
    return out


def tilted(model, x):
    """Local maxima over splittings whose outer pair is displaced as a whole, the best first.

    A core field moves the outer components against the central one, by an amount that falls as the cube of the frequency. The regular
    fit may have taken an outer comb for the central one, so its splitting also gives the possible displacements of the centre.
    Returns rows with the splitting, the displacement of the pair at νmax and that of the centre in μHz, the inclination in degrees
    and ln L.
    """
    roots = model.roots
    dipole = model.cl == 1
    height, width, fixed = _parts(model, x)
    # Lines as wide as a step, so that the grid cannot pass between two maxima.
    now = float(model.rotation(x, np.zeros(1))[2][0])
    step = max(now / 6, model.res)
    broad = np.log(np.exp(width) + step)
    centre, sides = dipole & (model.m == 0), dipole & (model.m != 0)
    rates, leans = np.arange(0.4 * now, 3.0 * now, step), np.arange(-0.8 * now, 1.6 * now, step)
    cubic = (model.v / roots.nu[model.i]) ** 3 * sides
    y, j = x.copy(), model.params.index["log_split_g"]
    rows = []
    for s in np.array(CENTRES) * now:
        loss = np.empty((len(rates), len(leans), len(COSI2)))
        for a, rate in enumerate(rates):
            y[j] = x[j] + np.log(rate / now) / model.prior_g[1]
            for b, lean in enumerate(leans):

                def moved(z, s=s, lean=lean):
                    acoustic, gravity = model.moved(z)
                    return acoustic, gravity + s * dipole + lean * cubic

                nu, zeta = roots.solve_components(y, moved)
                inertia = np.log(np.maximum(1e-6, 1 - zeta))
                one, two = (_spectrum(model, nu, height + inertia, broad + inertia, use, 0.05) for use in (centre, sides))
                mu = fixed + COSI2[:, None] * one + 0.5 * (1 - COSI2[:, None]) * two
                loss[a, b] = np.sum(np.log(mu) + model.snr / mu, axis=1)
        best = np.pad(-loss.min(axis=2), 1, constant_values=-np.inf)
        around = np.max([np.roll(best, (da, db), (0, 1)) for da in (-1, 0, 1) for db in (-1, 0, 1) if da or db], axis=0)
        for a, b in np.argwhere((best > around)[1:-1, 1:-1]):
            incl = np.degrees(np.arccos(np.sqrt(COSI2[loss[a, b].argmin()])))
            rows.append((float(rates[a]), float(leans[b]), float(s), float(incl), float(-loss[a, b].min())))
    roots.forget()
    return sorted(rows, key=lambda r: -r[-1])


def _parts(model, x):
    """Powers and widths of the components without the effect of inclination and inertia, and the rest of the spectrum."""
    (f, lp, lw), aux, _ = model.state(x, True)
    own = aux["inertia"]
    height = lp - np.log(np.maximum(_share(model, x), 1e-24)) - own
    fixed = np.exp(model.B @ x[model.bg]) + _spectrum(model, f, lp, lw, model.cl != 1)
    return height, lw - own, fixed


def displaced(dpi, eps_g, numax, shift):
    """Spacing and phase of the comb after a shift in μHz, linear in the period around νmax."""
    period, k = 1e6 / numax, shift * 1e-6 / dpi
    rate = 1 / dpi + 2 * k * period
    return 1 / rate, (eps_g + (rate - 1 / dpi) * period - k * period**2) % 1


def _share(model, x):
    cosi = np.broadcast_to(model.rotation(x, np.zeros(1))[1], model.n)
    return visibility(model.cl, model.m, cosi[model.i])


def _spectrum(model, f, lp, lw, use, least=1e-3):
    """Mean power of the selected components that are higher than `least`."""
    mu = np.zeros(len(model.freq))
    width = np.exp(lw) + model.res
    height = 2 / np.pi * np.exp(lp) / width
    for c in np.flatnonzero(use & (height > least)):
        lo, hi = model.lower[c], model.upper[c]
        t = (model.freq[lo:hi] - f[c]) * (2 / width[c])
        t *= t
        t += 1.0
        mu[lo:hi] += height[c] / t
    return mu
