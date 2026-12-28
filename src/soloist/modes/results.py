"""Turn a fit into tables: modes, components, and the physical parameters of the star with their errors.

Workflow: the last step of a fit, in the stages explore, peakbag and extensions. detection.py and confidence.py judge the modes
on the way. files.py writes the tables of the adopted fit into the run folder.
"""

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence.confidence import Cuts, classify_modes
from .evidence.detection import assess
from .model.physics import ModelSpec, exponential_coupling, number
from .model.relation import QUADRUPOLES


@dataclass
class Candidate:
    """One converged fit with its tables. solver holds its model and position, so that another fit can start from it."""

    spec: ModelSpec
    modes: pd.DataFrame
    components: pd.DataFrame
    predictions: pd.DataFrame
    parameters: pd.DataFrame
    covariance: dict
    mean: np.ndarray
    diagnostics: dict
    row: dict
    evidence: pd.DataFrame | None = None
    gravity: pd.DataFrame | None = None
    solver: tuple | None = None

    def save(self, folder, cuts):
        """Write the tables of the fit, and its chart: what extensions.store.reopen needs to rebuild it."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([self.row]).to_csv(folder / "star.csv", index=False)
        for key in ("modes", "components", "parameters", "predictions", "gravity", "evidence"):
            table = getattr(self, key)
            if table is not None:
                table.to_csv(folder / f"{key}.csv", index=False)
            else:
                (folder / f"{key}.csv").unlink(missing_ok=True)
        np.savez_compressed(folder / "covariance.npz", **self.covariance)
        model = self.solver[0]
        chart = dict(seed=model.seed, spec=asdict(self.spec), cuts=asdict(cuts))
        (folder / "chart.json").write_text(json.dumps(chart, indent=2))


@dataclass
class FitResult:
    """All converged fits of a star, the table that compares them, and the choice."""
    best_model: str
    status: str
    model_comparison: pd.DataFrame
    candidates: dict
    frequency: np.ndarray
    spectrum: np.ndarray
    cuts: Cuts
    exploration: object
    extensions: dict | None = None  # further effects tested on the adopted fit
    final: object | None = None  # the fit with all detected effects together

    @property
    def best(self):
        """The adopted fit."""
        return self.candidates[self.best_model]

    @property
    def modes(self):
        """Its table of modes."""
        return self.best.modes

    @property
    def covariance(self):
        """Its covariance."""
        return self.best.covariance

    def save(self, folder):
        """Write all fits into one folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model_comparison.to_csv(folder / "comparison.csv", index=False)
        self.exploration.save(folder / "exploration")
        curves = {"frequency": self.frequency, "snr": self.spectrum}
        for name, c in self.candidates.items():
            c.save(folder / name, self.cuts)
            curves["mean_" + name] = c.mean
        if self.extensions:
            save_effects(self.extensions | ({"final": self.final} if self.final else {}), folder / "extensions", self.cuts)
        np.savez_compressed(folder / "spectra.npz", **curves)


def save_effects(found, folder, cuts):
    """Write the summary of the tested effects (extensions.Extension by name), and the tables of every one with a usable fit.

    What an earlier test left in the folder is replaced.
    """
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    pd.DataFrame([e.row for e in found.values()]).to_csv(folder / "summary.csv", index=False)
    for name, e in found.items():
        path = folder / name
        path.mkdir()
        if e.scan is not None:
            e.scan.to_csv(path / "scan.csv", index=False)
        if e.candidate is not None:
            e.candidate.save(path, cuts)


def summarize(model, fit, cuts, evidence=True):
    """Make the tables of a fit. Without evidence the modes keep only their score in the fit."""
    x, F, W = fit["x"], fit["F"], fit["errors"]
    a = fit["aux"]
    m0 = model.m == 0
    T = fit["T"]
    J = T[: len(m0)][m0]
    A = J @ W
    cov = A @ A.T
    # Conditional local Laplace score for adding the multiplet's three residuals.
    idx = model.global_count + np.arange(model.n)[:, None] + model.n * np.arange(3)
    block = F[idx[:, :, None], idx[:, None, :]]
    score = fit["gain"] - 0.5 * (np.linalg.slogdet(block)[1] + (x[idx] ** 2).sum(axis=1))
    row, gravity = physical_summary(model, fit)
    star = model.row.get("star", "target")
    specs = model.list.loc[model.list.fitted].reset_index(drop=True).copy()
    specs.insert(0, "star", star)
    specs = specs.rename(columns={"nu": "nu_list", "zeta": "zeta_list"})
    amp = amplitude(model, a["fc"], a["power"])
    incl = np.where(model.single, np.nan, np.rad2deg(np.arccos(np.clip(a["cosi"], -1, 1))))
    for k in ("fc", "pattern", "zeta", "sigma", "split", "asym", "power", "gamma"):
        specs[k] = a[k]
    specs.loc[model.single, "split"] = np.nan
    # Differentiate total power by summing the weighted log-component derivatives.
    nc = len(m0)
    log_power = np.zeros((model.n, len(x)))
    np.add.at(log_power, model.i, a["shares"][:, None] * T[nc : 2 * nc])
    e_log_power = np.linalg.norm(log_power @ W, axis=1)
    e_log_gamma = np.linalg.norm(T[2 * nc :][m0] @ W, axis=1)
    specs = specs.assign(
        dlnL=fit["gain"],
        e_power=a["power"] * e_log_power,
        e_gamma=a["gamma"] * e_log_gamma,
        e_amp=0.5 * amp * e_log_power,
        height=2 * a["power"] / np.pi / (model.res + a["gamma"]),
        e_fc=np.sqrt(np.diag(cov)),
        amp=amp,
        inclination=incl,
        lnK=score,
        m=0,
    )
    table, seconds = None, 0.0
    if evidence:
        physical = np.stack((J, log_power, T[2 * nc :][m0]), axis=1).reshape(3 * model.n, -1)
        specs, table, seconds = assess(model, fit, specs, physical, cuts.candidate)
    specs = classify_modes(specs, row["dnu"], cuts)
    detected = specs.detected.to_numpy()
    confidence = specs.confidence.to_numpy()
    components = pd.DataFrame(
        dict(
            star=star,
            candidate_id=model.ids[model.i],
            l=model.cl,
            m=model.m,
            fc=fit["state"][0],
            share=a["shares"],
            power=np.exp(fit["state"][1]),
            gamma=np.exp(fit["state"][2]),
            detected=detected[model.i],
            confidence=confidence[model.i],
            flag=specs.flag.to_numpy()[model.i],
        )
    )
    parameters = pd.DataFrame(
        dict(
            parameter=model.params.names,
            solver_map=x,
            local_sd=np.linalg.norm(W, axis=1),
            prior_scale=model.prior.scale,
            prior_bias=model.prior.bias,
        )
    )
    covariance = dict(candidate_id=model.ids[detected].astype(str), cov=cov[np.ix_(detected, detected)])
    predictions = model.list.assign(confidence="screened_out", status="screened_out")
    predictions.loc[predictions.fitted, "confidence"] = confidence
    predictions.loc[predictions.fitted, "status"] = np.where(detected, "detected", "not_detected")
    counts = dict(
        detection_seconds=seconds,
        n_evidence_failed=int((~np.isfinite(specs.lnK)).sum()),
        n_detected=int(detected.sum()),
        n_tentative=int(sum(confidence == "tentative")),
        n_isolated=int(sum(confidence == "strong_isolated")),
    )
    diagnostics = {k: v for k, v in fit.items() if np.isscalar(v)}
    diagnostics.update(
        counts,
        dimensions=model.ndim,
        n_modes=model.n,
        screened=len(model.list) - model.n,
        rotation=model.spec.rotation,
    )
    row.update(counts)
    for l in range(4):
        row[f"n_l{l}_det"] = int(sum((model.l == l) & detected))
    return Candidate(
        model.spec, specs, components, predictions, parameters, covariance, fit["mu"], diagnostics, row, table, gravity
    )


def amplitude(model, nu, power):
    """Amplitude of modes in ppm from their power over the background, corrected for the averaging over a cadence."""
    level = model.row.get("level")
    if level is None:
        return np.full(len(nu), np.nan)
    amp, nyquist = np.sqrt(power * np.interp(nu, model.freq, level)), number(model.row, "nyquist")
    return amp / abs(np.sinc(nu / (2 * nyquist))) if nyquist > 0 else amp


def physical_values(model, x, central=False):
    """The shared parameters of a star at the coordinates x, by name. Δν and ε are those of the ridge at νmax. With central they are those at the
    central radial mode of the model, as the seed of another model needs them."""
    p, s, params = model.relation, model.spec, model.params

    def change(name, unit=1.0):
        return float(np.squeeze(params.change(name, x, unit)))

    # Rotation shows in modes that split, and in the core only where they are mixed.
    cosi, split_g, split_p = map(float, np.squeeze(np.broadcast_arrays(*model.rates(x))))
    turns = s.rotation != "none"
    dnu, eps, curvature = p.central(x) if central else p.at_numax(x)[:3]
    row = dict(
        dnu=dnu,
        eps=eps,
        curvature=curvature,
        dpi=p.dpi * np.exp(change("g_spacing")) if p.any_mixed else np.nan,
        rot=s.rotation,
        incl=np.rad2deg(np.arccos(cosi)) if turns else np.nan,
        split_g=split_g if p.any_mixed else np.nan,
        split_p=split_p if turns else np.nan,
    )
    for l in p.nonradial:
        if p.mixed[l]:
            logq = np.log(p.q[l]) + change(f"coupling{l}") + (change("coupling1") if l == 2 else 0.0)
            row[f"q{l}"] = exponential_coupling(logq)[0]
            row[f"q_raw{l}"] = np.exp(logq)
            row[f"q_slope{l}"] = (p.qs if l == 1 else 0.0) + change(f"q_slope{l}")
        row[f"offset{l}"] = p.offset[l] + change(f"offset{l}")
    for l in model.blended:
        row[f"broadening{l}"] = np.exp(change(f"broadening{l}"))
    if "curv1" in params:
        row.update(
            d01_slope=(p.slope + change("slope1")) * dnu / p.d,
            d01_curv=(p.d01_curv + change("curv1")) * (dnu / p.d) ** 2,
        )
    row.update(
        q=row.get("q1", np.nan),
        q_slope=row.get("q_slope1", np.nan),
        eps_g=_gravity_phase(model, x, row["dpi"]) % 1 if p.any_mixed else np.nan,
        d01=row.get("offset1", np.nan) - 0.5,
        d02=-row.get("offset2", np.nan) * dnu,
        d03=(0.5 - row.get("offset3", np.nan)) * dnu,
    )
    if s.magnetic:
        row["mag"], row["field_geometry"] = (float(np.squeeze(v)) for v in model.field(x))
    for name, depth in p.glitches:
        row[name + "_depth"] = depth
        for phase in ("sin", "cos"):
            row[name + "_" + phase] = change(name + "_" + phase, p.d)
    for key in ("frequency", "amplitude", "linewidth"):
        name = key + "_scatter"
        row["acoustic_" + name] = np.exp(change(name))
        row["mixed_" + name] = np.exp(change("mixed_" + name)) if "mixed_" + name in params else np.nan
    if p.mixed[2]:
        row["eps_g21"] = QUADRUPOLES[1] + change("g_phase2")
        name = "quadrupole_frequency_scatter"
        row[name] = np.exp(change(name)) if name in params else np.nan
    if s.buoyancy:
        waves = change("buoyancy_sin"), change("buoyancy_cos")
        row["buoyancy_amplitude"], row["buoyancy_phase"] = np.hypot(*waves), np.arctan2(*waves[::-1])
    return row


def _gravity_phase(model, x, dpi):
    """Phase of the gravity modes at zero period, with whole cycles. It is fitted at νmax."""
    p = model.relation
    return p.eg + float(np.squeeze(model.params.change("g_phase", x))) + 1e6 / model.v * (1 / dpi - 1 / p.dpi)


def physical_summary(model, fit):
    """The shared parameters of a fit with their errors, and a table of the gravity modes if there are few."""
    x, p = fit["x"], model.relation
    row = dict(star=model.row.get("star", "target"), numax=model.v) | physical_values(model, x)
    row |= dict(n_modes=model.n, converged=fit["converged"],
                g_model="own" if p.resonances is not None else "series" if p.any_mixed else "acoustic")
    row |= {f"n_l{l}": int(sum(model.l == l)) for l in range(4)}
    gravity = None
    if p.resonances is not None:
        gravity = _gravity_modes(model, x, fit["errors"], row["dpi"], _gravity_phase(model, x, row["dpi"]))
    row.update(fit.get("scatter_info", {}))
    _uncertainties(row, model, fit)
    return row, gravity


def _uncertainties(row, model, fit):
    """Errors of the shared parameters (inference.py), for the adopted model and its mode labels."""
    p, params, W = model.relation, model.params, fit["errors"]
    row.update(dict.fromkeys(("e_dpi", "e_eps_g", "e_q", "e_d01", "e_d02", "e_d03", "e_split_g", "e_split_p", "e_incl"), np.nan))
    norm = np.linalg.norm
    # The rates are fitted as logarithms and the inclination as the logit of its cosine (components.py).
    if "log_split_g" in params:
        row["e_split_g"] = params.error("log_split_g", W, row["split_g"])
    if "log_split_p" in params:
        row["e_split_p"] = params.error("log_split_p", W, row["split_p"])
        cosi = np.cos(np.deg2rad(row["incl"]))
        row["e_incl"] = np.rad2deg(params.error("cos_incl", W, cosi * np.sqrt((1 - cosi) / (1 + cosi))))
    partials = p.at_numax(fit["x"])[3]
    spacing, eps = (sum(by[i] * W[params.index[name]] for name, by in partials.items()) for i in range(2))
    row["e_dnu"], row["e_eps"] = norm(spacing), norm(eps)
    for l in model.blended:
        row[f"e_broadening{l}"] = params.error(f"broadening{l}", W, row[f"broadening{l}"])
    if "offset1" in params:
        row["e_d01"] = params.error("offset1", W)
    if "offset2" in params:
        row["e_d02"] = norm(row["offset2"] * spacing + params.spread("offset2", W, row["dnu"]))
    if "offset3" in params:
        row["e_d03"] = norm((row["offset3"] - 0.5) * spacing + params.spread("offset3", W, row["dnu"]))
    if p.any_mixed:
        g = params.spread("g_spacing", W)
        row["e_dpi"] = row["dpi"] * norm(g)
        row["e_eps_g"] = norm(params.spread("g_phase", W) - 1e6 / (model.v * row["dpi"]) * g)
    for degree in np.flatnonzero(p.mixed):
        derivative = exponential_coupling(np.log(row[f"q_raw{degree}"]))[1]
        spread = params.spread(f"coupling{degree}", W, derivative)
        if degree == 2:  # fitted as a fraction of that of the dipoles
            spread = spread + params.spread("coupling1", W, derivative)
        row["e_q" if degree == 1 else f"e_q{degree}"] = norm(spread)
        row[f"e_q_slope{degree}"] = params.error(f"q_slope{degree}", W)
    if p.mixed[2]:
        row["e_eps_g21"] = params.error("g_phase2", W)


def _gravity_modes(model, x, W, dpi, eg):
    """Periods of the single gravity modes, and their distances from the regular series."""
    r, params = model.relation.resonances, model.params
    base = (r.orders + eg) * dpi
    delta = r.offsets(x) * dpi
    periods = base + delta
    # The gravity phase is pivoted at numax. Include the covariance
    # between the individual offsets, phase and mean spacing.
    grad = np.zeros((len(periods), len(x)))
    grad[:, params.index["g_spacing"]] = params.step["g_spacing"] * (periods - 1e6 / model.v)
    grad[:, params.index["g_phase"]] = params.step["g_phase"] * dpi
    scaled = delta / (dpi * r.bound)
    grad[np.arange(len(periods)), r.indices] = dpi * r.width * (1 - scaled**2)
    return pd.DataFrame(
        {
            "order": r.orders + int(np.floor(eg)),
            "series_s": base,
            "offset_s": delta,
            "period_s": periods,
            "e_period_s": np.linalg.norm(grad @ W, axis=1),
            "frequency_uHz": 1e6 / periods,
            "in_window": (1e6 / periods >= model.freq[0]) & (1e6 / periods <= model.freq[-1]),
        }
    )


def weak_ridge(row):
    """Whether too few radial and quadrupole modes were detected to trust the radial ridge of a fit."""
    return bool(row["n_l0_det"] <= 1 or row["n_l0_det"] + row["n_l2_det"] <= 3)
