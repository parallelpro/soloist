"""The final fit of a star: all detected effects in one model.

Workflow: the last step of the stage extensions, after every effect was tested alone (single.py). Its result has the name final in
the files.

Each effect is left out in turn, and stays only if it still gains as much as its detection needs. A core field and a misalignment
cannot be in one model. Of these two, the one with the larger gain beside the other effects stays.
"""

import numpy as np

from ..modes.fit.fitting import candidate, check
from ..modes.fit.inference import optimize
from .core_env_misalignment import CoreEnvMisalignment
from .effect import Builder, Extension, inside
from .magnetic_splitting import MagneticSplitting

TILT = CoreEnvMisalignment.name
EXCLUSIVE = (MagneticSplitting.name, TILT)
FINAL = ("dnu", "eps", "d02", "d01", "dpi", "eps_g", "q", "split_g", "split_p", "incl")


def combine(result, found):
    """Fit all detected effects together, without those that the others explain.

    The row has the parameters of the fit, the effects in it, and the gain of each beside the others. If no effect is left, it repeats
    the regular fit and has no candidate.
    """
    seen = {k: found[k] for k in sorted(found, key=lambda k: -np.nan_to_num(found[k].row["delta_score"])) if found[k].row["detected"]}
    gains, note = {k: e.row["delta_score"] for k, e in seen.items()}, ""
    solver = None
    if set(EXCLUSIVE) <= seen.keys():
        others = [k for k in seen if k not in EXCLUSIVE]
        both = [_together(result, seen, [k, *others]) for k in EXCLUSIVE]
        rival = [g.get(k, -np.inf) for (g, *_), k in zip(both, EXCLUSIVE, strict=True)]
        gains, solver, note = both[int(np.argmax(rival))]
    elif len(seen) > 1:
        gains, solver, note = _together(result, seen, list(seen))
    if not gains:
        best = result.best
    elif len(gains) == 1:
        best = seen[next(iter(gains))].candidate
    else:
        best = candidate(*solver, result.cuts)
    row = dict(name="final", effects=";".join(k for k in found if k in gains), error=note)
    row |= {f"gain_{k}": float(v) for k, v in gains.items()}
    row |= {p + k: best.row.get(p + k, np.nan) for k in FINAL for p in ("", "e_")} | {"n_detected": best.row["n_detected"]}
    if len(gains) > 1:
        for k in gains:
            values = seen[k].effect.values(*solver, best)
            if "e_position" in seen[k].row:  # a glitch keeps the position of its own test
                values["e_position"] = seen[k].row["e_position"]
            row |= {f"{k}_{key}": v for key, v in values.items()}
    result.final = Extension(row, best if gains else None)
    return result.final


def _together(result, seen, names):
    """Fit effects together and drop the least needed one until all are needed. Returns the gains, the model with its fit, and a note."""
    names, note = sorted(names, key=lambda k: -seen[k].row["delta_score"]), []

    def joint(keep, common, *others):
        """Best fit with these effects, started from each of their own fits and from the fits in others."""
        changes = common | {f: getattr(seen[k].candidate.spec, f) for k in keep for f in seen[k].effect.terms}
        plain = {f: getattr(result.best.spec, f) for e in seen.values() for f in e.effect.terms} | changes
        fits = []
        for solver in (*others, *(seen[k].candidate.solver for k in keep[:2]), *([] if keep else [result.best.solver])):
            build = Builder(result, *solver)
            model, x = build(**plain)
            for k in keep:
                own, fit = seen[k].candidate.solver
                for i, key in enumerate(own.params.names):
                    # The terms this start does not have yet come from the fit that found them.
                    if key in model.params and not key.startswith("residual") and key not in solver[0].params:
                        x[model.params.index[key]] = fit["x"][i]
            try:
                fit = optimize(model, initial=inside(model, x))
                check(model, fit)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if fit["converged"]:
                fits.append((model, fit))
        return max(fits, key=lambda s: s[1]["score"], default=None)

    while len(names) > 1:
        # A given rate of the outer layers and the kind of the quadrupoles are no part of the tilt, so the fits without it keep them.
        common = {k: getattr(seen[TILT].candidate.spec, k) for k in ("split_p", "l2")} if TILT in names else {}
        full = joint(names, common)
        if full is None:
            note.append(f"no fit with {' and '.join(names)}")
            names.pop()
            continue
        gains = {}
        for k in names:
            rest = joint([n for n in names if n != k], common, full)
            if rest is None:
                gains[k] = -np.inf
                continue
            gains[k] = seen[k].effect.gain(full[1]["score"] - rest[1]["score"] + seen[k].occam, full[1]["loglike"] - rest[1]["loglike"])
        weakest = min(gains, key=lambda k: gains[k] - seen[k].effect.detection_gain)
        if gains[weakest] > seen[weakest].effect.detection_gain:
            return gains, full, "; ".join(note)
        note.append(f"{weakest} not needed beside {', '.join(n for n in names if n != weakest)}")
        names.remove(weakest)
    return {k: seen[k].row["delta_score"] for k in names}, None, "; ".join(note)
