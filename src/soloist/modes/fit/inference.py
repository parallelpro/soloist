"""Find the best fit of a model, its score and its errors.

Workflow: the optimizer of all mode fits. Called by explore (short fits), peakbag/restarts.py (full fits), extensions and sampling. The
stages background and collapse have their own (soloist.likelihood).

The score is a Laplace approximation: the height of the maximum and the volume of the Gaussian around it.

The errors come from the Fisher matrix, with a correction. The Fisher matrix gives the smallest error that a line can have.
Bright lines reach it. But a line that barely stands out can jump to the next noise peak, and a giant has dozens of such modes.
So for the errors every mode counts with the weight gain / (gain + LOCATED), where gain is what it adds to ln L. In simulations
of one line with a known profile, this lies between its typical error and the mean square with the outliers. In spectra drawn
from real giants the scatter of the shared parameters is 0.85-1.35 of their errors. The score and the search use the plain
Fisher matrix.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from . import scatter

LOCATED = 5.0  # gain in ln L of a line whose position is worth half its Fisher information


def optimize(model, *, initial=None, iterations=None):
    """Go from `initial` to the maximum of the posterior. Returns the fit as a dictionary.

    Its main entries are x, score, converged, W and errors. W is the inverse root of the Fisher matrix, which scales the steps and
    is updated as the modes move. errors is the same for the matrix with weighted modes, and all errors in the tables follow from
    it. The residuals of the single modes are integrated out (scatter.py), so that their scatter around the shared laws does not
    shrink to zero.

    With iterations, the fit stops after about that many steps, to compare starts. The errors are then the plain ones.
    """
    x = np.zeros(model.ndim) if initial is None else np.array(initial, dtype=float, copy=True)
    prior = model.prior
    limit = prior.limit
    remaining = model.spec.iterations if iterations is None else iterations
    idx, B = active = scatter.coordinates(model)
    used = stalled = 0
    before = None
    while remaining:
        F = model.information(x)[2]
        linear, quadratic, _, _ = scatter.correction(F[model.residuals, model.residuals], B)
        F[np.ix_(idx, idx)] += quadratic
        if used:
            gradient = model.gradient(x)[1]
            gradient[idx] += linear
            if np.linalg.norm(solve_triangular(np.linalg.cholesky(F), gradient, lower=True)) < 0.03:
                break
        W = inverse_root(F + np.eye(len(x)) * 0.3)

        def objective(z, x=x, W=W, linear=linear, quadratic=quadratic):
            trial = x + W @ z
            # Continue the objective quadratically beyond extreme line-search probes.
            # A hard, flat penalty makes L-BFGS incorrectly declare convergence.
            safe = np.clip(trial, -limit, limit)
            v, g = model.gradient(safe)
            du = safe[idx] - x[idx]
            change = quadratic @ du
            v += (linear + 0.5 * change) @ du
            g[idx] += linear + change
            delta = trial - safe
            return v + 1.0e4 * (delta @ delta), W.T @ np.where(delta == 0, g, 2.0e4 * delta)

        opt = minimize(
            objective,
            np.zeros_like(x),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=min(remaining, 40), maxcor=15, ftol=1.0e-12, gtol=1.0e-4, maxls=24),
        )
        new = x + W @ opt.x
        # The scatter correction is refreshed between rounds and can settle in
        # a cycle of two solutions. Continue from their midpoint.
        if before is not None and np.linalg.norm(new - before) < 0.5 * np.linalg.norm(new - x):
            new = 0.5 * (new + x)
        before, x = x, new
        used += opt.nit
        remaining -= max(1, opt.nit)
        # A restarted line search can report a successful step at roundoff.
        # The final gradient still decides on convergence.
        stalled = stalled + 1 if np.linalg.norm(opt.x) < 1.0e-5 else 0
        if stalled >= 2 or opt.nit == 0 or np.any(abs(x) > limit):
            break
    if iterations is not None:
        loss, _, F = model.information(x)
        W = inverse_root(F)
        score = -loss - prior.loss(x) + prior.log_volume + np.log(np.diag(W)).sum()
        return dict(x=x, W=W, errors=W, score=float(score), aux=model.state(x, True)[1], iterations=used, converged=False)
    loss, mu, F, T, state, aux, gain = model.detection(x)
    gradient = model.gradient(x)[1]
    adjustment, info = scatter.precision_at_solution(model, x, F, active)
    gradient[idx] += adjustment
    W = inverse_root(F)
    err = np.linalg.norm(W.T @ gradient)
    score = -loss - prior.loss(x) + prior.log_volume + np.log(np.diag(W)).sum()
    seen = np.maximum(gain, 0)
    weighted = model.information(x, seen / (seen + LOCATED))[2]
    scatter.precision_at_solution(model, x, weighted, active)
    return dict(
        x=x,
        mu=mu,
        F=F,
        T=T,
        state=state,
        aux=aux,
        gain=gain,
        W=W,
        errors=inverse_root(weighted),
        score=float(score),
        loglike=-loss,
        iterations=used,
        gradient=err,
        converged=bool(err < 0.5 and np.all(abs(x) < limit)),
        scatter_info=info,
        scatter_indices=idx,
    )


def inverse_root(F):
    """The matrix W with W Wᵀ = F⁻¹."""
    return solve_triangular(np.linalg.cholesky(F).T, np.eye(len(F)), lower=False)
