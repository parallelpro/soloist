"""Check whether the chains agree, and how many independent draws they are worth (Vehtari et al. 2021).

Workflow: stage sampling. sample.py uses it to decide when to stop.
"""

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def diagnose(draws):
    """R-hat and effective sample size of one parameter, from draws of shape (chain, draw).

    The draws are replaced by the normal scores of their ranks, and each chain is cut in two halves. So heavy tails, and a drift within
    a chain, count as well.
    """
    n = draws.shape[1] // 2
    if n < 4 or not np.isfinite(draws).all() or np.ptp(draws) == 0:
        return np.nan, np.nan
    halves = np.concatenate([draws[:, :n], draws[:, -n:]])
    x = ndtri((rankdata(halves).reshape(halves.shape) - 0.375) / (halves.size + 0.25))
    within = x.var(axis=1, ddof=1).mean()
    total = within * (n - 1) / n + x.mean(axis=1).var(ddof=1)
    # Autocorrelation of all chains together, summed over pairs of lags while it is positive and falls (Geyer 1992).
    power = np.fft.rfft(x - x.mean(axis=1, keepdims=True), 2 * n)
    covariance = np.fft.irfft(abs(power) ** 2)[:, :n].mean(axis=0) / n
    rho = 1 - (within - covariance * n / (n - 1)) / total
    rho[0] = 1.0
    pairs = rho[: n // 2 * 2].reshape(-1, 2).sum(axis=1)
    end = np.argmax(pairs < 0) if np.any(pairs < 0) else len(pairs)
    time = 2 * np.minimum.accumulate(pairs[:end]).sum() - 1
    return float(np.sqrt(total / within)), float(x.size / max(time, 1 / np.log10(x.size)))
