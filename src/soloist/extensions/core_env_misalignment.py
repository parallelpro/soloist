"""Misaligned rotation: the outer layers rotate about another axis than the core.

Workflow: the effect core_env_misalignment of the stage extensions. It can use a table of surface rotation periods, given in the
inlist.

Physics. If the outer layers have their own axis, every dipole multiplet has its own splitting and inclination: those of the sum of
both rotation vectors, weighted with the inertia of the mode (Ong 2025, arXiv:2412.19451). This is first order in the splitting
and does not hold where multiplets nearly touch.

Test. The fit is compared with one whose outer layers rotate about the core axis, with a free split_p, or with one near the given
surface rotation. Only the dipoles decide: the quadrupoles are taken as blended here, which do not split. No surface rotation is
needed, but without it slow aligned layers and fast tilted ones can look alike. rate_rejected marks a given rate that fits with
neither axis.

Look-alikes. Two other effects of the core also displace the components of a multiplet. So the test is made beside a buoyancy
glitch, if that improves the fit, and the gain must be larger than that of a core field (field_gain). Without a given rate nothing
is detected if the outer layers come out faster than the core (fast_split_p: split_p above twice split_g).

Validation, on 30 branch and 30 clump giants with split_p drawn from 0.03-0.2 μHz:

- 120 aligned spectra, with or without the rate: no detection.
- Random axes: 9 and 0 of 30 detected without the rate, 19 and 9 of 30 with the rate known to 10%. The obliquity then scatters by
  0.8 of its error on the branch and 1.1 in the clump. Without the rate it is 1.0-1.7, and split_p comes out too large by half on
  the branch.
- 180 real giants without a rate: 3 detected, all on the branch.
- Kepler-56 with its surface period of 74 d, known to 10%: gain 50, obliquity 94.2 +- 3.4 degrees. With the period to 4%: gain 87,
  95.3 +- 2.8. Without the period: not detected.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import ndtri

from ..folder import star_name
from ..modes.fit.inference import optimize
from .buoyancy_glitch import BuoyancyGlitch
from .effect import FULL, SHORT, Builder, Effect, Extension, beside, best, inside, not_dense
from .magnetic_splitting import MagneticSplitting

FIELDS = 6  # starting axes compared after a few steps
RATES = (0.01, 0.02, 0.04, 0.08, 0.16, 0.3)  # scanned split_p of misaligned outer layers in μHz
TILTS = (-0.75, -0.25, 0.25, 0.75)  # scanned cosines of its inclination
AZIMUTHS = (0.125, 0.375, 0.625, 0.875)  # and azimuths in half turns
DAY = 1e6 / 86400  # rate in μHz of a rotation period of one day
SURFACE = 0.1  # relative error of a surface rate that is given without one
REJECTED = 10.0  # loss of ln L at a given rate, tilted or not, from which that rate is not the star's
FAST = 2.0  # split_p over split_g from which the outer layers are faster than the core


@dataclass(frozen=True)
class CoreEnvMisalignment(Effect):
    """Outer layers with a rotation axis of their own."""
    name = "core_env_misalignment"
    terms = ("misaligned", "split_p", "l2")
    split_p: tuple = ()  # rate of the outer layers in μHz known from elsewhere, and its error or None

    def unsuitable(self, model):
        return not_dense(model)

    def gain(self, score, loglike):
        # A tilt has to describe the spectrum better, not only to be likelier before the fit.
        return min(score, loglike)

    def detected(self, row):
        if row.get("rate_rejected", False) or not self.split_p and row.get("fast_split_p", False):
            return False
        return super().detected(row) and not row.get("field_gain", -np.inf) > row["delta_score"]

    def fit(self, build):
        """Let the outer layers rotate about their own axis, at a free or a given rate.

        The quadrupoles are blended here. Unresolved mixing broadens them, and outer layers at right angles to the core would explain that
        as well: they split the quadrupoles and leave the dipoles nearly as they are.
        """
        if build.model.spec.l2 == "acoustic":
            build = Builder(build.result, *best([build(l2="blended")]))
        given, build = {}, beside(build, BuoyancyGlitch())
        if self.split_p:
            rate, error = self.split_p
            error = max(error or SURFACE * rate, 0.01 * rate)
            # Both models get the rate, so that only the axis is compared.
            free = build.fit["loglike"]
            aligned, x = build(split_p=(float(rate), float(error)))
            base = optimize(aligned, initial=x)
            given = dict(given_split_p=rate, e_given_split_p=error, delta_loglike_aligned=base["loglike"] - free)
            if not base["converged"]:
                return Extension(self.row(error="unconverged aligned fit", **given), effect=self)
            build = replace(build, model=aligned, fit=base)
        found = super().fit(build)
        found.row.update(given)
        if found.candidate is None or found.row["delta_score"] <= 0:
            return found
        # The aligned fit may have missed another split_p. It gets the same chance.
        tilted, there = found.candidate.solver
        aligned, x = replace(build, model=tilted, fit=there)(misaligned=False)
        cosb = float(tilted.axes(there["x"])[2][0])
        for share in (1.0, max(0.05, abs(cosb))):
            y = x.copy()
            y[aligned.params.index["log_split_p"]] += np.log(share) / aligned.prior_p[1]
            rival = optimize(aligned, initial=inside(aligned, y))
            gain = there["score"] - rival["score"]
            if rival["converged"] and gain < found.row["delta_score"]:
                found.row.update(delta_score=gain, delta_loglike=there["loglike"] - rival["loglike"])
        if found.row["delta_score"] > self.detection_gain:
            found.row["field_gain"] = MagneticSplitting().fit(build).row["delta_score"]
        if self.split_p:
            # Where neither axis can hold the rate, it belongs to another star or to spots at another latitude.
            found.row["rate_rejected"] = bool(there["loglike"] - free < -REJECTED)
        return found

    def starts(self, build):
        """Axes and rates of the outer layers: a scan with the rest held at the fit, then a few steps from the best."""
        model, x = build(misaligned=True)
        i, j, k = (model.params.index[n] for n in ("log_split_p", "cos_incl_p", "azimuth_p"))
        rates = [x[i]] if model.spec.split_p else [x[i], *model.coordinate("log_split_p", np.array(RATES))]
        loss = np.empty((len(rates), len(TILTS), len(AZIMUTHS)))
        trials = np.tile(x, (*loss.shape, 1))
        trials[..., i] = np.reshape(rates, (-1, 1, 1))
        trials[..., j] = ndtri((1 + np.array(TILTS)) / 2)[:, None]
        trials[..., k] = ndtri(AZIMUTHS)
        for at in np.ndindex(loss.shape):
            loss[at] = model.evaluate(trials[at])[0] + model.prior.loss(trials[at])
        # The best axis at every rate, so that the starts differ in what is least certain.
        axis = loss.reshape(len(rates), -1).argsort(axis=1)[:, : max(1, FIELDS // len(rates))]
        starts = [trials[(a, *np.unravel_index(b, loss.shape[1:]))] for a in range(len(rates)) for b in axis[a]]
        model.roots.forget()
        short = [optimize(model, initial=y, iterations=SHORT) for y in starts]
        short.sort(key=lambda t: -t["score"])
        return [(model, t["x"]) for t in short[:FULL]]

    def values(self, model, fit, candidate):
        """Both axes and rates with their errors, angles in degrees."""

        def axes(x):
            ci, *rates = model.rates(x)
            ce, azimuth, cosb = model.axes(x)
            angles = np.degrees([np.arccos(np.clip(cosb, -1, 1)), np.arccos(ci), np.arccos(ce), azimuth])
            return np.concatenate([angles, rates])[..., 0]

        x, W = fit["x"], fit["errors"]
        names = ("obliquity", "incl_g", "incl_p", "azimuth", "split_g", "split_p")
        spread = np.zeros((len(names), W.shape[1]))
        for key in ("cos_incl", "cos_incl_p", "azimuth_p", "log_split_g", "log_split_p"):
            step = np.zeros(len(x))
            step[model.params.index[key]] = 1e-4
            spread += np.outer((axes(x + step) - axes(x - step)) / 2e-4, W[model.params.index[key]])
        out = dict(zip(names, map(float, axes(x)), strict=True))
        out.update({"e_" + k: float(e) for k, e in zip(names, np.linalg.norm(spread, axis=1), strict=True)})
        out["fast_split_p"] = bool(out["split_p"] > FAST * out["split_g"])
        return out


def surface_rates(path):
    """Read a table of surface rotation: {star: (split_p, its error or None)}, in μHz.

    Its columns are star, and prot and e_prot in days, or split_p and e_split_p in μHz.
    """
    if not path:
        return {}
    known = lambda x: x is not None and np.isfinite(x) and x > 0
    rates = {}
    for row in pd.read_csv(path).to_dict("records"):
        star = star_name(row["star"])
        prot, e_prot, rate, error = (row.get(k) for k in ("prot", "e_prot", "split_p", "e_split_p"))
        if known(rate):
            rates[star] = float(rate), float(error) if known(error) else None
        elif known(prot):
            rates[star] = DAY / prot, DAY * e_prot / prot**2 if known(e_prot) else None
    return rates
