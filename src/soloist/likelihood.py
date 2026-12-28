"""Maximum-likelihood fits of smooth curves to power spectra, for many starting values or data sets at once.

Workflow: the optimizer of the stages background and collapse. The mode fit has its own (modes/fit/inference.py).

A mean of k values of a spectrum follows a gamma distribution. With the data y, the model m and Gaussian priors on the
parameters x, the function to minimise is

    Σ k (ln m + y / m) + ½ Σ ((x - centre) / width)².

The method is Fisher scoring. It needs only the first derivatives J of the model, because the expected curvature is
Jᵀ (k / m²) J. The steps are damped as in the Levenberg-Marquardt method, and some tens of them are enough.
"""

import numpy as np

STEPS = 200  # at most
SETTLED = 1e-4  # a fit ends when a step promises less than this
LARGEST = 0.5  # largest change of a parameter in one step


def loss(m, y, k):
    """The function to minimise without the priors, summed along the last axis."""
    return np.sum(k * (np.log(m) + y / m), axis=-1)


def maximize(model, x, y, k, bounds, centre=0.0, width=np.inf, steps=STEPS):
    """Fit each row of parameters x to its row of data y. Returns the fitted parameters and their losses.

    model(x, rows) returns the model for these rows of the data, and its derivatives with the parameters in the last axis.
    bounds(x) returns the lowest and highest value allowed for every parameter.
    """
    precision = np.broadcast_to(np.asarray(width, float) ** -2.0, x.shape[1:])
    y, k = np.broadcast_to(y, (len(x), np.shape(y)[-1])), np.broadcast_to(k, (len(x), np.shape(k)[-1]))
    prior = lambda x: 0.5 * np.sum((x - centre) ** 2 * precision, axis=-1)
    rows, diagonal = np.arange(len(x)), np.arange(x.shape[1])
    x = np.clip(x, *bounds(x))
    m, J = model(x, rows)
    value, damping = loss(m, y, k) + prior(x), np.full(len(x), 1e-2)
    out, best = x.copy(), value.copy()
    for _ in range(steps):
        w = k / m
        gradient = np.matvec(J.mT, w * (1 - y / m)) + (x - centre) * precision
        root = J * np.sqrt(w / m)[..., None]
        F = root.mT @ root
        F[:, diagonal, diagonal] += precision
        # A parameter on a bound that it would cross stays there.
        low, high = bounds(x)
        held = (x <= low) & (gradient > 0) | (x >= high) & (gradient < 0)
        gradient = np.where(held, 0.0, gradient)
        F *= ~held[:, :, None] & ~held[:, None, :]
        F[:, diagonal, diagonal] = np.where(held, 1.0, F[:, diagonal, diagonal] * (1 + damping[:, None]) + 1e-12)
        step = -np.linalg.solve(F, gradient[..., None])[..., 0]
        promise = -0.5 * np.sum(gradient * step, axis=-1)
        # Each parameter has its own limit: the amplitude of a term that is not in the data has no optimum and must not hold up the rest.
        there = x + np.clip(step, -LARGEST, LARGEST)
        there = np.clip(there, *bounds(there))
        m1, J1 = model(there, rows)
        value1 = loss(m1, y, k) + prior(there)
        worse = ~(value1 < value)  # also where it is not a number
        for new, old in ((there, x), (m1, m), (J1, J), (value1, value)):
            new[worse] = old[worse]
        x, m, J, value = there, m1, J1, value1
        damping = np.where(worse, damping * 4, np.maximum(damping / 5, 1e-7))
        out[rows], best[rows] = x, value
        go = (promise > SETTLED) & (damping < 1e8)
        if not go.any():
            break
        if not go.all():
            rows, x, m, J, value, damping, y, k = (a[go] for a in (rows, x, m, J, value, damping, y, k))
    return out, best


def curvature(model, x, y, k, centre=0.0, width=np.inf, h=1e-5):
    """Second derivatives of the loss at x, for one row of parameters. Their inverse gives the errors."""
    near = x + h * np.concatenate([np.eye(len(x)), -np.eye(len(x))])
    m, J = model(near, np.zeros(len(near), int))
    g = np.matvec(J.mT, k / m * (1 - y / m)) + (near - centre) * np.asarray(width, float) ** -2.0
    H = (g[: len(x)] - g[len(x) :]) / (2 * h)
    return 0.5 * (H + H.T)
