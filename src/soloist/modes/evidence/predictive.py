"""What the rest of a star predicts for a mode, without the data around that mode.

Workflow: evidence of the modes. detection.py groups the modes and asks for a prediction for every group. window.py uses it as
the prior.
"""

import numpy as np
from scipy.linalg import solve_triangular


def groups(model, fit):
    """Sort the modes into singles and overlapping pairs. A further blended mode may take part, but is not judged.

    An acoustic pair of l = 0 and 2, or 1 and 3, has the same order. For mixed modes the closest visible components count,
    including the rotational side peaks.
    """
    n, aux = model.n, fit["aux"]
    visible = aux["shares"] >= 0.02
    ids = model.i[visible]
    fc = fit["state"][0, visible]
    width = aux["gamma"] + model.res
    gap = np.full((n, n), np.inf)
    # Sweep components instead of allocating a square array of all m values.
    for i, f in zip(ids, fc, strict=True):
        np.minimum.at(gap[i], ids, np.abs(fc - f))
    gap /= np.maximum(width[:, None], width)
    np.fill_diagonal(gap, np.inf)
    paired = {}
    acoustic = aux["zeta"] == 0
    even_odd = np.abs(model.l[:, None] - model.l) == 2
    partners = even_odd & (model.roots.n_p[:, None] == model.roots.n_p) & acoustic[:, None] & acoustic
    # Test both acoustic identities even if the resolved peaks barely overlap.
    i, j = np.nonzero(np.triu(partners | (gap < 3), 1))
    for k in np.argsort(np.where(partners[i, j], -1.0, gap[i, j]), kind="stable"):
        a, b = int(i[k]), int(j[k])
        if a not in paired and b not in paired:
            paired[a], paired[b] = b, a
    for i in range(n):
        if paired.get(i, i) < i:
            continue
        targets = (i, paired[i]) if i in paired else (i,)
        nearby = gap[list(targets)].min(axis=0)
        nearby[list(targets)] = np.inf
        j = int(nearby.argmin())
        yield targets, (j,) if nearby[j] < 3 else ()


class Predictor:
    """Takes the bins of a window out of the full fit, and predicts the modes there from what is left.

    The fit is linearized. Let W Wᵀ be its covariance, and R the derivatives of ln(mean power) in the window multiplied by W. In
    these coordinates the precision without the window is I - RᵀR. The Woodbury formula reduces the inversion to the size of the
    window.
    """

    def __init__(self, model, fit, physical):
        self.model, self.fit = model, fit
        self.design = model.design(fit["x"], fit["state"], fit["mu"])
        free = np.ones(model.ndim, bool)
        # The integrated scale curvature is not a sum over spectral bins.
        # Condition the window downdate on those scales, retaining all
        # individual residuals and the ordinary stellar parameters.
        free[fit["scatter_indices"]] = False
        L = np.linalg.cholesky(fit["F"][np.ix_(free, free)])
        w = np.zeros((model.ndim, len(L)))
        w[free] = solve_triangular(L.T, np.eye(len(L)), lower=False)
        self.mapping = np.vstack((fit["T"] @ w, w[model.bg0 :]))
        self.physical = physical @ w
        self.bg = w[model.bg]
        self.residual = 1 - model.snr / fit["mu"]
        grad = model.prior.gradient(fit["x"])
        self.gradient = self.mapping.T @ (self.design.T @ self.residual) + w.T @ grad

    def outside(self, bins, projection):
        """Mean and covariance of the quantities `projection`, as predicted without these bins."""
        design = self.design[bins]
        active = np.unique(design.indices)
        design = design[:, active]
        mapping = self.mapping[active]
        gradient = mapping.T @ (design.T @ self.residual[bins]) - self.gradient
        if design.shape[0] > len(active):
            # Compress long high-resolution windows before the downdate.
            gram = (design.T @ design).toarray()
            eig, vec = np.linalg.eigh(gram)
            use = eig > 0
            R = (np.sqrt(eig[use])[:, None] * vec[:, use].T) @ mapping
        else:
            R = design @ mapping
        L = np.linalg.cholesky(np.eye(len(R)) - R @ R.T)
        A = solve_triangular(L, R @ projection.T, lower=True)
        delta = projection @ gradient + A.T @ solve_triangular(L, R @ gradient, lower=True)
        return delta, projection @ projection.T + A.T @ A

    def window(self, ids):
        """The window around the modes ids: its bins, the background terms there, the predicted mean and covariance, and the covariance of
        the full fit.
        """
        m, fit = self.model, self.fit
        aux = fit["aux"]
        idx = np.flatnonzero(np.isin(m.i, ids))
        # Use all components with the same bins under every hypothesis.
        j = m.i[idx]
        pad = np.minimum(
            0.22 * m.d,
            np.maximum.reduce(
                [5 * (aux["gamma"][j] + m.res), 4 * aux["sigma"][j], np.full(len(j), 8 * m.res)]
            ),
        )
        f = fit["state"][0, idx]
        low = np.minimum(f, aux["pattern"][j]) - pad
        high = np.maximum(f, aux["pattern"][j]) + pad
        left, right = np.searchsorted(m.freq, [low.min(), high.max()])
        left, right = max(0, left - 1), min(len(m.freq), right + 1)
        if left >= right:
            raise ValueError("empty spectral comparison window")
        bins = slice(left, right)
        bg = np.flatnonzero(m.B[bins].any(axis=0))
        coords = np.array([3 * i + k for i in ids for k in range(3)])
        projection = np.vstack((self.physical[coords], self.bg[bg]))
        mean, cov = self.outside(bins, projection)
        return bins, bg, mean, cov, projection @ projection.T
