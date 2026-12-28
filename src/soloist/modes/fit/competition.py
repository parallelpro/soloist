"""Which models compete for a star, and how one of them is chosen.

Workflow: stage peakbag. peakbag/refine.py asks for the models with `first` and `combinations`, fits them, and gives the fits to `rank`.

A model gives every degree a type of modes (physics.py), or leaves the degree out. Every combination of the types that a star
can have at its Δν (regimes.py) is a model. The only exception: mixed quadrupoles need mixed dipoles, which give their period
spacing. The order of the fits:

1. One model with single peaks for the dipoles, and one with mixed dipoles if they can be mixed (`first`). They settle the
   radial ridge and the gravity modes. Octupoles are left out here if they can be off.
2. The other combinations, from the fits of these.
3. Those with mixed quadrupoles, if mixed dipoles lead.

If the types do not allow a first model, it is fitted all the same, as a start for others. It is adopted only if no allowed
model converged, with the status incomplete. All models of a star use the same bins and the same physical priors.

A fit is named after its start, and after the types that differ from those of the first model: single, comb3,
ridge0_series1, comb3-l3-blended. Several starts of one model are only different places to begin the search. They are not
independent votes for its physics.
"""

import re
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from ..model.physics import ModelSpec
from ..model.regimes import DEGREES


def _peaks(dense):
    """The usual type of a degree with one peak per order."""
    return "blended" if dense else "acoustic"


def first(types, dense=False, mixed=False):
    """The model that is fitted first with this kind of dipoles, as {degree: type}.

    Every degree that can be there has its peaks, so that no other mode has to explain them. Octupoles are the exception: if they
    can be off, they wait. With them, a model with l = 0 and 2 exchanged for l = 1 and 3 fits almost as well, so the ridge has to be
    settled before.
    """
    def kind(l):
        if l == "l1" and mixed:
            return "mixed"
        if set(types[l]) == {"off"} or l == "l3" and "off" in types[l]:
            return "off"
        return next((k for k in types[l] if k not in ("mixed", "off")), _peaks(dense))

    return {l: kind(l) for l in DEGREES}


def combinations(types, dense=False):
    """All models that these types allow, as a list of {degree: type}.

    If quadrupoles are to be mixed in every star, they have one peak per order in the models whose dipoles are not mixed.
    """
    found = []
    for choice in product(*(types[l] for l in DEGREES)):
        model = dict(zip(DEGREES, choice, strict=True))
        if model["l2"] == "mixed" and model["l1"] != "mixed":
            if set(types["l2"]) != {"mixed"}:
                continue
            model["l2"] = _peaks(dense)
        if set(model.values()) != {"off"}:
            found.append(model)
    return found


def physics(model, dense=False):
    """The ModelSpec of a model given as {degree: type}."""
    return ModelSpec(**model, dense=dense and model["l1"] == "mixed")


def kinds(record):
    """The model {degree: type} of a record or of a ModelSpec."""
    return {l: record[l] if isinstance(record, dict) else getattr(record, l) for l in DEGREES}


def ridge(name):
    """The number of the radial ridge in the name of a fit."""
    found = re.search(r"^ridge(\d+)", name)
    return int(found[1]) if found else 0


def check(model, zeta):
    """Raise an error if a mixed degree has no gravity modes in the window. The model would only repeat one with single peaks."""
    for degree in model.relation.degrees:
        mask = model.l == degree
        if not mask.any():
            raise ValueError(f"no fitted modes for l={degree}")
        if model.relation.mixed[degree] and not np.any(zeta[mask] > 0):
            raise ValueError(f"inactive mixed phase for l={degree}")


@dataclass(frozen=True)
class Margins:
    """By how much score mixed dipoles, mixed quadrupoles, or the presence of a degree must win over the simpler model.

    - Subgiants: gravity modes with free positions can also bend an acoustic ridge. This gains up to 15 in subgiants without
      mixed modes.
    - Giants: a dense series has no such freedom. In simulated giants without mixed modes it always scores below the acoustic
      model.
    - Low giants: only the spacings of the clump are searched. Among all Kepler giants there, those that lead by 5 to 20 agree
      with a published spacing in 53%, the others in 78%. With blended quadrupoles it is 64% for 5 to 20, and a margin of 5 keeps
      the 78%.
    - Quadrupoles: with a wrong phase of their gravity modes, they gain more than 15 in 2% of the fits of 60 giants.
    """

    subgiant: float = 15.0
    giant: float = 0.0
    low_giant: float = 20.0
    quadrupoles: float = 15.0
    presence: float = 5.0

    def price(self, model, ctx):
        """How much a model must score above the simplest one of the star to be chosen."""
        types = ctx["types"]
        total = self.presence * sum(kind != "off" and "off" in types[l] for l, kind in model.items())
        if model["l1"] == "mixed":
            total += self.subgiant if not ctx["dense"] else self.low_giant if ctx["level0"]["regime"] == "low_giant" else self.giant
        if model["l2"] == "mixed" and set(types["l2"]) != {"mixed"}:
            total += self.quadrupoles
        return total


DOUBTFUL = 10.0  # distance from a margin within which the choice is not clear
TRAILING = "behind after the short fit"  # error of a start that got no full fit
# Two radial ridges closer in score than this cannot be told apart: a giant keeps its first
# ridge, and l = 0 and l = 1 are called undecided. Among 2,635 Kepler giants with few modes, a second
# ridge that led by more had the right large separation, and the first a wrong one, in 20 stars, the reverse in 4;
# with a lead of 15 to 20 it was 5 against 10.
RIDGE_MARGIN = 20.0


def _favour_simple(t):
    """Put the fit first that leads after every model has paid its price. Also returns whether the dipoles were a close choice."""
    good = t[t.converged & t.allowed]
    if good.empty:
        return t, False
    lead = good.score - good.price
    leader = lead.idxmax()
    single, mixed = (lead[(good.l1 == "mixed") == k].max() for k in (False, True))
    return pd.concat([t.loc[[leader]], t.drop(leader)]).reset_index(drop=True), abs(mixed - single) < DOUBTFUL


def _favour_first_ridge(t):
    """Choose the model on each radial ridge of a giant, then choose the ridge.

    The second ridge must win by RIDGE_MARGIN over the one that Level 0 preferred. Most giants have one ridge only.
    """
    second = t.name.map(ridge) == 1
    if not second.any():
        return _favour_simple(t)
    ridges = []
    for part in (t[~second], t[second]):
        part, doubtful = _favour_simple(part.reset_index(drop=True))
        ridges.append((part.score.iloc[0] if part.converged.iloc[0] else -np.inf, part, doubtful))
    one, other = ridges
    if other[0] - one[0] >= RIDGE_MARGIN:
        one, other = other, one
    rest = pd.concat([one[1].iloc[1:], other[1]]).sort_values(["converged", "score"], ascending=False, kind="stable")
    return pd.concat([one[1].iloc[:1], rest]).reset_index(drop=True), one[2]


def _ridge_gap(t):
    """By how much the chosen radial ridge leads the other. NaN if there is only one."""
    good = t[t.converged]
    best = good.groupby(good.name.map(ridge)).score.max().nlargest(2)
    return best.iloc[0] - best.iloc[1] if len(best) > 1 else np.nan


MIN_GAP = 3.0  # lead in score over the next that settles a choice
SAME_SPACING = 0.01  # largest difference in ln of two period spacings that are the same
SAME_SPLITTING = 0.2  # the same for core splittings


def rank(records, exploration, margins=Margins()):
    """Sort all fits, the adopted one first, and say how safe the choice is. Returns the table and the status.

    gap_l0 to gap_l3 are the leads over the best fit with another type of that degree, dpi_gap the lead over the best one with
    another period spacing, split_gap that over the best one with another core splitting, ridge_gap that over the other radial ridge. All
    are differences of the score, without the margins. A choice is safe if the dipoles were not a close one, and if a fit converged for
    every allowed set of mixed degrees.
    """
    ctx = exploration.handoff
    t = pd.DataFrame(records)
    every = combinations(ctx["types"], ctx["dense"])
    t["allowed"] = [kinds(r) in every for r in records]
    t["price"] = [margins.price(kinds(r), ctx) for r in records]
    t = t.sort_values(["converged", "allowed", "score"], ascending=False, kind="stable").reset_index(drop=True)
    choose = _favour_first_ridge if ctx["dense"] else _favour_simple
    t, doubtful = choose(t)
    t["ridge_gap"] = _ridge_gap(t)
    t["best"] = t.index == 0
    t["delta_score"] = t.score - t.score.iloc[0]
    t["search_score"] = t.name.map(exploration.trials.set_index("name").score)
    good, best = t[t.converged & t.allowed], t.iloc[0]
    for gap, value, same in (("dpi_gap", "dpi", SAME_SPACING), ("split_gap", "split_g", SAME_SPLITTING)):
        t[gap] = best.score - good.score[abs(np.log(good[value].astype(float) / best[value])) > same].max() if best.l1 == "mixed" else np.nan
    for l in DEGREES:
        t[f"gap_{l}"] = best.score - good.score[good[l] != best[l]].max()
    mixed = t[list(DEGREES)].eq("mixed").apply(tuple, axis=1)  # which degrees are mixed
    # A start that a short fit left behind another model has settled its kind of model without a maximum.
    found = set(mixed[good.index])
    settled = set(mixed[t.error == TRAILING]) - found
    expected = set(mixed[t.allowed]) - settled
    doubtful = bool(doubtful or t.gap_l1.iloc[0] < MIN_GAP or t.ridge_gap.iloc[0] < RIDGE_MARGIN)
    t["ambiguous"] = doubtful
    if expected - found or not best.allowed:
        return t, "incomplete"
    if doubtful:
        return t, "inconclusive"
    return t, "single" if len(expected) == 1 and not settled else "selected"
