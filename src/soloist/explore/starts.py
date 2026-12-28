"""Put the starts of a star together: its radial ridges, and on them the gravity modes that it can show.

Workflow: the entry point of Level 0. explore.py calls `starts`. The order here is ridges.py, then regimes.py, then either combs.py
(many mixed dipoles) or gpositions.py (few gravity modes).
"""

import numpy as np

from ..modes.model.regimes import DNU_DENSE, Types, Unfit, regime
from ..scaling import dnu_scaling
from . import combs, period, ridges
from .gpositions import Evidence, positions, ridge_score

GAIN = 10.0  # evidence for gravity modes worth a mixed fit, not a detection
FAR = 0.15  # fraction of the best total by which a runner-up ridge is out of the running
RIDGE = "dnu", "eps", "curvature", "d02"  # parameters of a ridge that every start takes over


def starts(bins, numax, retain, largest_split=combs.LARGEST_SPLIT, types=Types()):
    """Level 0 of a star. bins are those of the window around νmax. Returns four things:

    - a plan with the ridges, the regime and the types of modes of the star,
    - starts for full fits,
    - starts for short fits of dense combs,
    - whether the gravity modes are dense.
    """
    found = ridges.search(*bins, numax)
    if not found:
        raise Unfit("no measurable ridge")
    kinds = types.at(found[0]["dnu"])
    mixed = "mixed" in kinds["l1"]
    if dnu_scaling(numax) > DNU_DENSE:
        plan, jobs = sparse(bins, numax, found, retain, kinds["l1"])
        return plan | {"types": kinds}, jobs, [], False
    plan = {"regime": regime(numax, found[0]["dnu"]).name, "types": kinds, "ridges": [{"parameters": p} for p in found]}
    return plan, *dense(bins, numax, found[0], largest_split, mixed), True


def second_ridge(bins, numax, plan, largest_split, mixed):
    """The same starts as `dense`, on the ridge that Level 0 ranked second. Empty if there is none."""
    if len(plan["ridges"]) < 2:
        return [], []
    jobs, trials = dense(bins, numax, plan["ridges"][1]["parameters"], largest_split, mixed)
    for job in (*jobs, *trials):
        job["name"] = "ridge1_" + job["name"]
    return jobs, trials


def dense(bins, numax, ridge, largest_split, mixed):
    """Starts on a ridge of a giant: one with single dipole peaks and, if dipoles can be mixed, one for every candidate comb."""
    base = {k: ridge[k] for k in RIDGE}
    jobs = [{"name": "single", "mixed": False, "score": 0.0, "gain": 0.0, "seed": base}]
    if not mixed:
        return jobs, []
    trials = []
    # The clump first. Its fits are the cheaper ones and can settle the question.
    ranges = regime(numax, ridge["dnu"]).ranges[::-1]
    for i, c in enumerate(combs.spacings(*bins, numax, base, ranges, largest_split=largest_split)):
        seed = base | {k: c[k] for k in ("dpi", "eps_g", "q", "d01")}
        start = seed | {k: c[k] for k in ("rot", "incl") if k in c}
        trials.append({"name": f"{c['source']}{i}", "mixed": True, "seed": seed, "start": start,
                       "range": list(c["range"])})
    return jobs, trials


def sparse(bins, numax, found, retain, dipoles):
    """Starts for full fits of a star with few gravity modes. Returns the plan and the starts.

    The best radial ridge, and a second one if it is not far behind, keep their pattern without gravity modes and their best set of
    gravity modes. Other sets are kept if they are among the best `retain` overall. This is counted separately for starts from a
    strictly regular series (names with series) and from displaced modes (names with shifted).

    dipoles are the types that l = 1 can have. Gravity modes are searched if they can be mixed. If single peaks are not among the types,
    gravity modes need no evidence.
    """
    least = GAIN if {"acoustic", "blended"} & set(dipoles) else -np.inf
    rows, mixed = [], []
    for i, p in enumerate(found):
        evidence = Evidence(*bins, numax, p)
        score = ridge_score(evidence)
        # The scan for positions does not reach the densest series of late subgiants, but the folded light does.
        sets = positions(evidence, series=period.spacings(*bins, numax, p, 1), limit=retain) if "mixed" in dipoles else []
        rows.append({"parameters": p, "score": score, "total": score + max([s["gain"] for s in sets], default=0.0),
                     "positions": [{k: s[k] for k in ("nu_g", "nu", "inertia", "gain")} for s in sets]})
        for j, s in enumerate(sets):
            if s["gain"] >= least:
                kind = "series" if s["regular"] else "shifted"
                mixed.append({"name": f"ridge{i}_{kind}{j}", "mixed": True, "score": score + s["gain"],
                              "gain": s["gain"], "seed": s["parameters"], "ridge": i, "regular": s["regular"]})
    # Gravity modes can reverse the order of two ridges, so rank with them included.
    mixed.sort(key=lambda s: -s["score"])
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["total"])
    top = rows[order[0]]["total"]
    jobs = []
    for i in order[:2]:
        if rows[i]["total"] < top - max(100.0, FAR * abs(top)):
            continue
        jobs.append({"name": f"ridge{i}_single", "mixed": False, "score": rows[i]["score"], "gain": 0.0,
                     "seed": {k: found[i][k] for k in (*RIDGE, "d01")}, "ridge": i})
        own = [s for s in mixed if s["ridge"] == i]
        for kind in (True, False):
            rank = [s for s in mixed if s["regular"] == kind]
            jobs.extend(s for s in own if s in rank[:retain] or s in rank and s is own[0])
    return {"regime": regime(numax, found[order[0]]["dnu"]).name, "ridges": rows, "best_ridge": order[0]}, jobs
