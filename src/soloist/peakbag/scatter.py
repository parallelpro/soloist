"""Fit the scatter of the modes around their shared laws, by integrating over the residuals of the single modes.

Workflow: used in every mode fit. inference.py calls it at every update of the Fisher matrix.

Why: if the residuals were simply fitted, the best scatter would always be zero. The integral is a local Gaussian
approximation. Let J be the derivative of ln(mean power) by the standardized residuals r, and C = (I + JᵀJ)⁻¹. Every column of J
scales as exp(B u), where u are the coordinates of the scatter. Integrating over r adds ½ ln det(I + JᵀJ) to -ln posterior. The
gradient of this term is Bᵀ diag(K) with K = I - C. A residual without data adds nothing, however many modes are predicted. J and
the Fisher weights are updated at every step.
"""

import numpy as np
from scipy.linalg import cho_solve


def coordinates(model):
    """Indices of the scatter parameters, and the matrix B: the derivative of ln(scatter) of every residual by each of them."""
    indices, columns = [], []
    for i, key in enumerate(("frequency", "amplitude", "linewidth")[: model.local_count]):
        for name, group in model.scatters[key].items():
            indices.append(model.params.index[name])
            col = np.zeros((model.local_count, model.n))
            col[i, group] = model.params.step[name]
            columns.append(col.ravel())
    return np.asarray(indices), np.stack(columns, axis=1)


def correction(precision, B):
    """Gradient, curvature and Fisher matrix of the scatter parameters, and K.

    All residuals are integrated together, including those with a fixed scatter. The cross terms between blended modes, and between
    frequency, power and width, are kept.
    """
    L = np.linalg.cholesky(precision)
    K = -cho_solve((L, True), np.eye(len(L)), check_finite=False)
    K.flat[:: len(K) + 1] += 1
    gradient = B.T @ K.diagonal()
    information = 2 * B.T @ (K * K) @ B
    curvature = 2 * B.T @ (K.diagonal()[:, None] * B) - information
    return gradient, curvature, information, K


def precision_at_solution(model, x, F, active):
    """Add the scatter parameters to the Fisher matrix F of the fit, in place. Returns the gradient of the added term, and diagnostics.

    The mean and the scatter of a Gaussian have no expected cross information. With the shared parameters fixed, the best residual
    changes with the scatter by (2 C - I) diag(r) B. This carries the errors of the scatter over to the frequencies. The determinant is
    the product of both parts, so the volume of the residuals counts exactly once in the score.
    """
    idx, B = active
    r = model.residuals
    grad, _, info, K = correction(F[r, r], B)
    rhs = x[r, None] * B
    slope = rhs - 2 * K @ rhs
    cross = -F[:, r] @ slope
    F[:, idx] = cross
    F[idx, :] = cross.T
    F[np.ix_(idx, idx)] = np.eye(len(idx)) + info - slope.T @ cross[r]
    diagnostics = {
        model.params.names[i] + "_effective": g / b.max()
        for i, g, b in zip(idx, grad, B.T, strict=True)
    }
    return grad, diagnostics
