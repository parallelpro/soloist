"""Find period spacings of dense mixed dipoles, separately for the branch and for the clump.

Workflow: Level 0 of a giant. starts.py calls `spacings` for a radial ridge. The combs come from stretched.py and, in the clump,
also from period.py. They go to the short fits of explore.py.

A star on the red-giant branch and one in the clump can have the same νmax and Δν, but their dipole period spacings differ by a
factor of three or more. A single search over both ranges would compare combs of very different density, and its score favours one
of them. So each range has its own search, and the likelihood of the fits decides.
"""

import numpy as np

from ..modes.model.regimes import CLUMP
from . import period
from .stretched import TooFew, search

# Trial couplings. The search polishes its best combinations, so a coarse grid is enough.
BRANCH_COUPLINGS = 0.09, 0.13, 0.18
CLUMP_COUPLINGS = 0.15, 0.22, 0.32, 0.45
LARGEST_SPLIT = 1.0, 0.1  # largest core splittings searched on the branch and in the clump, in μHz
OFFSETS = np.arange(-0.06, 0.041, 0.02)
SAME = 0.006  # fractional difference of two spacings that lead to the same fit
SPLIT = 0.04  # difference of two core splittings, in μHz, that lead to different fits
SLOW = {"rot": 0.04, "incl": 60.0}  # start in the clump, where splittings are too small for the search


def spacings(f, y, v, p, ranges, *, largest_split=LARGEST_SPLIT, combs=3, images=2):
    """Candidate combs on the ridge p (dnu, eps, curvature, d02), the best first in each of the ranges.

    The bright bins between the l = 0 and l = 2 ridges are compared with combs of rotationally split mixed modes, and the best are
    ranked by the likelihood of the spectrum (stretched.py). On the branch several splittings can line up with one comb, so combs with
    the same spacing and another splitting count as different. In the clump few dipoles stand out. There the spectrum folded in period
    adds up to `images` candidates (period.py).

    Returns dictionaries with dpi, eps_g, q, d01, rot, incl, range and source.
    """
    out = []
    for lo, hi in ranges:
        clump = lo >= CLUMP[0]
        couplings = CLUMP_COUPLINGS if clump else BRANCH_COUPLINGS
        try:
            found = search(f, y, v, p, (lo, hi), couplings, OFFSETS, largest_split[clump])
        except TooFew:
            found = []
        own = []
        for c in found:
            incl = np.degrees(np.arccos(np.sqrt(np.clip(c.pop("c0"), 0.0, 1.0))))
            c = c | (SLOW if clump else {"incl": float(incl)})
            if all(_other(c, o, not clump) for o in own):
                own.append(c | {"source": "comb"})
            if len(own) == combs - clump:
                break
        if clump and images:
            found = [c for c in period.spacings(f, y, v, p, 12) if lo <= c["dpi"] <= hi]
            for c in found[:images]:
                if all(_other(c, o, False) for o in own):
                    own.append(c | SLOW | {"source": "image"})
        out.extend(c | {"range": (lo, hi)} for c in own)
    return out


def _other(a, b, splitting):
    """Whether two combs lead to different fits."""
    return abs(np.log(a["dpi"] / b["dpi"])) > SAME or splitting and abs(a["rot"] - b["rot"]) > SPLIT
