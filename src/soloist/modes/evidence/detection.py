"""Evidence for every mode: is there a peak where the model puts one?

Workflow: stages peakbag and extensions, on the adopted fit. Called by results.py. predictive.py says what the rest of the star
predicts for a mode, window.py compares the spectrum with and without it. The resulting lnK goes to confidence.py.
"""

import time

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from .predictive import Predictor, groups
from .window import Hypothesis, Window, laplace


def marginal(logz, count):
    """ln K of every mode in a group of overlapping ones, averaged over whether the others are there (each as likely as not)."""
    states = np.arange(1 << count)[:, None] & (1 << np.arange(count))
    logz = np.asarray(logz)
    return np.array([logsumexp(logz[s != 0]) - logsumexp(logz[s == 0]) for s in states.T])


HOPELESS = 1.0  # shortfall of the likelihood gain below the threshold that settles a mode


def _hopeless(conditional, gain, group):
    """The row of a mode that stays below the threshold whatever its evidence, so it is not computed."""
    score = min(conditional, gain)
    row = dict.fromkeys(("frequency_information", "power_information", "predictive_sigma_fc", "power_correlation"), np.nan)
    return row | dict(
        detection_group=group,
        partner_id="",
        lnK_conditional=conditional,
        lnK=score,
        p_inclusion=expit(score),
        evidence_method="bound",
        laplace_status="skipped",
    )


def assess(model, fit, modes, physical, threshold):
    """The evidence of every mode of a fit.

    A multiplet, or a pair of blended ones, is judged as a whole: its evidence is integrated over frequency, power and width in a
    window around it. The rest of the star enters through what it predicts for that window.
    """
    start = time.perf_counter()
    pred = Predictor(model, fit, physical)
    info = [None] * model.n
    comparisons = []
    conditional = modes.lnK.to_numpy()
    for group, (targets, nuisance) in enumerate(groups(model, fit)):
        if np.max(fit["gain"][list(targets)]) < threshold - HOPELESS:
            # The evidence for a mode cannot exceed the likelihood it gains.
            for i in targets:
                info[i] = _hopeless(conditional[i], fit["gain"][i], group)
            continue
        ids = targets + nuisance
        n = len(targets)
        win = Window(pred, targets, nuisance)
        hypotheses = [Hypothesis(win, mask) for mask in range(1 << n)]
        results = [laplace(h) for h in hypotheses]
        status = next((r.status for r in results if r.status != "ok"), "ok")
        scores = marginal([r.logz for r in results], n) if status == "ok" else np.full(n, np.nan)
        for mask, (h, r) in enumerate(zip(hypotheses, results, strict=True)):
            comparisons.append(
                dict(
                    group=group,
                    targets=" ".join(model.ids[list(targets)]),
                    nuisance=" ".join(model.ids[list(nuisance)]),
                    included=" ".join(model.ids[j] for k, j in enumerate(targets) if mask & (1 << k)),
                    first_bin=win.first,
                    stop_bin=win.last,
                    dimensions=h.dim,
                    lnZ=r.logz,
                    status=r.status,
                    calls=r.calls,
                )
            )
        for k, i in enumerate(targets):
            j = 3 * k
            shrink = 1 - win.posterior.diagonal() / win.cov.diagonal()
            corr = 0.0
            for other in range(len(ids)):
                if other == k:
                    continue
                a, b = j + 1, 3 * other + 1
                c = win.posterior[a, b] / np.sqrt(win.posterior[a, a] * win.posterior[b, b])
                if abs(c) > abs(corr):
                    corr = c
            info[i] = dict(
                detection_group=group,
                partner_id=model.ids[targets[1 - k]] if n == 2 else "",
                frequency_information=shrink[j],
                power_information=shrink[j + 1],
                predictive_sigma_fc=np.sqrt(win.cov[j, j]),
                power_correlation=corr,
                lnK_conditional=conditional[i],
                lnK=scores[k],
                p_inclusion=expit(scores[k]),
                evidence_method="laplace",
                laplace_status=status,
            )
    table = pd.DataFrame(info, index=modes.index)
    return modes.assign(**table), pd.DataFrame(comparisons), time.perf_counter() - start
