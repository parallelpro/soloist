"""Finish a fit that stalled before its maximum.

Workflow: full fits of the stages peakbag and extensions. refine.py and extensions/ call `settle`, which calls the optimizer
(inference.py) until nothing improves.
"""

import numpy as np

from .inference import optimize
from .spectrum import profiles

MISSED = 10.0  # log likelihood of an unexplained peak worth moving an undetected dipole to
WEAK = 5.0  # the same for a peak tried on its own
SEED = 21  # of the small random moves of a restart
REACH = 0.15  # largest move, in Δν


def settle(model, x, attempts=3, floor=-np.inf, moves=True):
    """Fit from x, and repeat after small moves if the fit stalled. Returns the best fit.

    The line search can stop on a crease of the objective, short of the maximum. From the same point it would stop again at once, so
    it starts again a small step away, within the local errors. A fit with a score below floor has lost and is not improved further.

    With moves, undetected dipoles are also tried on unexplained peaks nearby. This needs dipoles far enough apart to tell which peak
    belongs to which. Without moves, a fit that used all its iterations is not improved further.
    """
    rng = np.random.default_rng(SEED)
    fit = optimize(model, initial=x)
    for _ in range(attempts):
        if fit["converged"] or at_edge(model, fit["x"]) or fit["score"] < floor:
            break
        if not moves and fit["iterations"] >= model.spec.iterations:
            break  # Hundreds of dense modes that wander this long do not settle in another run.
        limit = 0.95 * model.prior.limit
        start = np.clip(fit["x"] + 0.3 * fit["W"] @ rng.standard_normal(model.ndim), -limit, limit)
        trial = optimize(model, initial=start)
        if trial["converged"] and trial["score"] > fit["score"] - 1.0 or trial["score"] > fit["score"]:
            fit = trial
    # One mode beside its peak can hold the shared pattern and scatter in place.
    # Clear peaks are taken together. Weaker ones follow one by one, so that a
    # wrong move among them cannot spoil a right one.
    if not moves or not fit["converged"] or fit["score"] < floor:
        return fit
    for _ in range(2):
        moves = missed(model, fit, MISSED)
        trial = optimize(model, initial=moved(model, fit, moves)) if moves else None
        if trial is None or not trial["converged"] or trial["score"] < fit["score"] + 1.0:
            break
        fit = trial
    tried = set()
    for _ in range(3):
        moves = {j: m for j, m in missed(model, fit, WEAK).items() if j not in tried}
        if not moves:
            break
        j = max(moves, key=lambda j: moves[j][0])
        tried.add(j)
        trial = optimize(model, initial=moved(model, fit, {j: moves[j]}))
        if trial["converged"] and trial["score"] >= fit["score"] + 1.0:
            fit = trial
    return fit


def at_edge(model, x):
    """Whether the curvature of the ridge reached the end of its chart, which is no physical limit."""
    i = model.params.index["curvature"]
    return abs(x[i]) > 0.95 * model.prior.limit[i]


def missed(model, fit, least):
    """Undetected dipoles with an unexplained peak nearby: {mode: (gain, shift)}. The gain in ln L must exceed `least`.

    A fit cannot move a mode across the empty stretch between its prediction and the peak, and the scatter of the frequencies shrinks
    while the mode stays behind.
    """
    dipole = model.l == 1
    mu, aux = fit["mu"], fit["aux"]
    f, power, width = fit["state"][0], np.exp(fit["state"][1]), np.exp(fit["state"][2])
    moves = {}
    for j in np.flatnonzero(dipole & (fit["gain"] < 3.0)):
        use, centre = model.i == j, aux["fc"][j]
        others = aux["fc"][dipole & (np.arange(model.n) != j)]
        # Beyond the midpoint the peak belongs to the next dipole.
        reach = min(REACH * model.d, 0.5 * np.min(abs(others - centre), initial=np.inf))
        edge = reach + 0.05 * model.d
        b = slice(*np.searchsorted(model.freq, [centre - edge, centre + edge]))
        nu, y = model.freq[b], model.snr[b]

        def line(shift, use=use, nu=nu):
            delta = nu[:, None] - f[use] - shift
            return profiles(delta, power[use], width[use], model.res, jac=False).sum(axis=1)

        base = np.maximum(mu[b] - line(0.0), 1e-3)
        now = max(fit["gain"][j], 0.0)
        best = least + now
        for shift in np.arange(-reach, reach, max(model.res, 0.2 * width[use].min())):
            # An undetected mode has shrunk, so try more power as well.
            new = base + np.array([1.0, 4.0, 16.0])[:, None] * line(shift)
            gain = np.max(np.sum(np.log(base / new) + y * (1 / base - 1 / new), axis=1))
            if gain > best:
                best, moves[j] = gain, (gain - now, shift)
    return moves


def moved(model, fit, moves):
    """The coordinates with these dipoles moved onto their peaks. The caller fits again and compares the scores."""
    x, aux = fit["x"].copy(), fit["aux"]
    residual = x[model.residuals][: model.n]
    for j, (_, shift) in moves.items():
        residual[j] += shift / aux["sigma"][j]
        # Widen the scatter until the move costs no more than 2.5 sigma.
        name, group = next((name, group) for name, group in model.scatters["frequency"].items() if group[j])
        step = model.params.step[name]
        grow = min(np.log(max(1.0, abs(residual[j]) / 2.5)) / step, 5.0)
        x[model.params.index[name]] += grow
        residual[group] /= np.exp(step * grow)
    x[model.residuals.start : model.residuals.start + model.n] = residual
    return np.clip(x, -0.95 * model.prior.limit, 0.95 * model.prior.limit)
