"""Decide which modes are detected, and flag those that look odd.

Workflow: stages peakbag and extensions, after the evidence of every mode is known (detection.py). Called by results.py. It
changes no frequency and no score.
"""

from dataclasses import dataclass

import numpy as np

OFF_RIDGE = ("ridge_offset", "inconsistent_d02")
ANCHOR = 5.0  # lnK of the neighbours that define the local ridge
PRECISE = 0.024  # largest frequency error, in units of Δν, of a mode that has a place on a ridge


@dataclass(frozen=True)
class Cuts:
    """The evidence (lnK) from which a mode counts as detected. It depends on the support of neighbouring modes."""

    candidate: float = 3.0  # can count at all, and can support a neighbour
    ridge: float = 3.0  # detected next to another candidate of its ridge
    isolated: float = 5.0  # detected without one
    off_ridge: float = 12.0  # detected although it lies off its ridge


def classify_modes(modes, dnu, cuts=Cuts()):
    """Add the columns on detection and flags to the mode table of a star. Offsets are in units of Δν.

    The phase number of a mode says which modes are neighbours, also for mixed modes that share an acoustic order. For acoustic
    modes of l = 0-2 there is one more check, whether the peak is well localized.

    A mode with lnK of cuts.off_ridge or more counts as detected even off its ridge or with an odd small separation, and keeps the
    flag. Of 25 such l = 0 and 2 modes in 272 giants 21 match a published mode, like other modes of the same strength.
    """
    if not np.isfinite(dnu) or dnu <= 0 or not np.isfinite(cuts.candidate) or cuts.candidate < 0:
        raise ValueError("need positive dnu and a nonnegative candidate threshold")
    if ("star" in modes and modes.star.nunique() > 1) or modes.duplicated(["l", "order"]).any():
        raise ValueError("expected one star and unique (degree, order) pairs")
    out = modes.copy()
    degree = out.l.to_numpy()
    order = out.order.to_numpy()
    score = out.lnK.to_numpy()
    candidate = np.isfinite(score) & (score >= cuts.candidate)
    freq = out.fc.to_numpy()
    residual = (freq - out.pattern.to_numpy()) / dnu
    acoustic = (degree <= 2) & (out.zeta.to_numpy() == 0)
    index = {(l, n): i for i, (l, n) in enumerate(zip(degree, order, strict=True))}
    offset = residual.copy()
    # Estimate local departures from the curved pattern (e.g. a glitch) without
    # using the mode under test. Fall back to the shared fit at sparse edges.
    precise = np.isfinite(out.e_fc) & (out.e_fc <= PRECISE * dnu)
    anchors = acoustic & candidate & (score >= ANCHOR) & (abs(residual) <= 0.06) & precise.to_numpy()
    for i in np.flatnonzero(acoustic):
        nearby = [
            j
            for step in (-2, -1, 1, 2)
            if (j := index.get((degree[i], order[i] + step))) is not None and anchors[j]
        ]
        if len(nearby) >= 2:
            offset[i] -= np.median(residual[nearby])

    reason = np.full(len(out), "", dtype=object)
    reason[acoustic & ~precise.to_numpy()] = "uncertain_frequency"
    reason[acoustic & ((abs(residual) > 0.06) | (abs(offset) > 0.04))] = "ridge_offset"
    # Test the small separation only for two plausible acoustic identifications.
    # Prefer the member closer to its own ridge. Ties have no secure assignment.
    eligible = candidate & (reason == "")
    for i in np.flatnonzero(eligible & (degree == 0)):
        j = index.get((2, order[i]))
        if j is None or not acoustic[j] or not eligible[j]:
            continue
        if freq[i] <= freq[j] or abs(offset[i] - offset[j]) > 0.035 or abs(residual[i] - residual[j]) > 0.05:
            if abs(offset[i]) >= abs(offset[j]):
                reason[i] = "inconsistent_d02"
            if abs(offset[j]) >= abs(offset[i]):
                reason[j] = "inconsistent_d02"

    eligible = candidate & (reason == "")
    support = {(degree[i], order[i]) for i in np.flatnonzero(eligible)}
    adjacent = np.array(
        [(l, n - 1) in support or (l, n + 1) in support for l, n in zip(degree, order, strict=True)],
        dtype=bool,
    )
    ridge = eligible & adjacent & (score >= cuts.ridge)
    isolated = eligible & ~adjacent & (score >= cuts.isolated)
    aside = candidate & np.isin(reason, OFF_RIDGE) & (score >= cuts.off_ridge)
    detected = ridge | isolated | aside
    reason[eligible & ~detected] = np.where(score[eligible & ~detected] < cuts.ridge, "low_score", "isolated")
    reason[~candidate] = "weak"
    reason[~np.isfinite(score)] = "evidence_failed"
    return out.assign(
        local_candidate=candidate,
        adjacent=adjacent,
        ridge_offset=np.where(acoustic, offset, np.nan),
        confidence=np.select(
            [ridge, isolated, aside, candidate],
            ["ridge_supported", "strong_isolated", "strong_off_ridge", "tentative"],
            default="below_cut",
        ),
        detected=detected,
        flag=reason,
    )
