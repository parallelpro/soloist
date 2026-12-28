"""A magnetic field in the core: it shifts the dipole gravity modes, m = 0 against m = +-1, by an amount that falls as frequency^-3.

Workflow: the effect magnetic_splitting of the stage extensions.

Validation. 13 of 16 spectra with an injected field are detected on the red-giant branch, and 4 of 16 in the clump.
"""

from dataclasses import dataclass

import numpy as np

from ..modes.fit import splitting
from ..modes.fit.fitting import initial
from ..modes.fit.inference import optimize
from .effect import FULL, SHORT, Effect, inside, not_dense

FIELDS = 6  # starting fields compared after a few steps
GEOMETRY = (-0.25, 0.4)  # starting geometry for an outer pair displaced down and up
HIDDEN = 0.03  # share of power below which the central component is not seen


@dataclass(frozen=True)
class MagneticSplitting(Effect):
    """A magnetic field in the core."""
    name = "magnetic_splitting"
    terms = ("magnetic",)

    def unsuitable(self, model):
        return not_dense(model)

    def starts(self, build):
        """Fields from a scan over the splitting and the displacement of the outer pair (splitting.tilted).

        The best ones after a few steps go to the full fit. The scan holds the central comb in place, so the shift that a field gives it is
        taken back through the period spacing and phase.
        """
        model, x = build(magnetic=True)
        v, index, step = model.v, model.params.index, model.params.step
        now = float(np.squeeze(build.fit["aux"]["split_g"]))
        unit = 1e6 / (v * v * model.relation.dpi)  # phase of the gravity modes per μHz at νmax
        # The regular fit itself with a weak field, then the maxima of the scan.
        proposals = [(now, 0.0, 0.0, None)] + [row[:4] for row in splitting.tilted(build.model, build.fit["x"])[:FIELDS]]
        trials = []
        for rate, lean, moved, incl in proposals:
            a = GEOMETRY[lean >= 0]
            shift = max(lean / (1.5 * a), 0.003 / unit)
            y = x.copy()
            y[index["log_split_g"]] += np.log(rate / now) / step["log_split_g"]
            y[index["magnetic_shift"]] = model.coordinate("magnetic_shift", shift)
            y[index["field_geometry"]] = model.coordinate("field_geometry", a)
            if incl is not None:
                y[index["cos_incl"]] = initial(model, {"incl": incl})[index["cos_incl"]]
            back, moved = (1 - a) * shift * unit, moved * unit
            y[index["g_phase"]] += (back - moved) / step["g_phase"]
            y[index["g_spacing"]] += (5 * back - 2 * moved) / (step["g_spacing"] * 1e6 / (v * model.relation.dpi))
            short = optimize(model, initial=inside(model, y), iterations=SHORT)
            trials.append((short["score"], short["x"]))
        trials.sort(key=lambda t: -t[0])
        return [(model, y) for _, y in trials[:FULL]]

    def values(self, model, fit, candidate):
        W, params = fit["errors"], model.params
        shift, a = candidate.row["mag"], candidate.row["field_geometry"]
        da = (a + 0.5) * (1.0 - a) / 1.5  # by the logit of its coordinate
        spread = params.spread("magnetic_shift", W, a) + params.spread("field_geometry", W, da)
        out = dict(mag=shift, e_mag=params.error("magnetic_shift", W, shift), field_geometry=a,
                   e_field_geometry=params.error("field_geometry", W, da), asym=3 * a * shift, e_asym=3 * shift * np.linalg.norm(spread))
        # Without a visible central component the pair alone cannot tell a field from another phase.
        out["hidden_centre"] = bool(model.rates(fit["x"])[0][0] ** 2 < HIDDEN)
        return out | {k: candidate.row[k] for k in ("dpi", "e_dpi", "eps_g", "split_g", "incl")}
