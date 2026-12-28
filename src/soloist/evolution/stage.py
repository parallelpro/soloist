"""The stage evolution: red-giant branch or clump for every star.

Workflow: after collapse. It takes S/B, νmax and Δν, for TESS stars also the light curve, and writes the state to the table.
classifier.py has the method and how often it is right.

Output (evolution/evolution_fits.csv):

    state        RGB, RC or uncertain. Empty if the star was not classified (see reason)
    p_rc         calibrated probability of the clump
    p_rc_raw     mean of the networks, and p_rc_std their standard deviation. A large spread is a warning: such stars
                 are uncertain whatever p_rc says
    days         observing time without gaps
    weights      kepler or tess
    reason       short_data      fewer than 90 d (Kepler) or 365 d (TESS): p_rc is given, state is uncertain
                 no_dnu          the stage collapse has no Δν
                 not_giant       Δν above 25 μHz, long before the clump
                 no_light_curve  the tess weights need one
                 few_bins        too few frequency bins around νmax for the fold
                 background_flag νmax is not trusted (numax_off, no_env, sig_bound or gran_collapse of the stage
                                 background): p_rc is given, state is uncertain
                 low_snr         flag of the stage collapse. The state is given, but is right less often
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .. import batch
from ..folder import observed_level
from . import figures
from .classifier import N_BINS, TooFewBins, classifier, profile, yearly_power

DNU_GIANT = 25.0  # no classification above this Δν [μHz]
MIN_DAYS = {"kepler": 90.0, "tess": 365.0}  # shorter data get no confident state
NO_NUMAX = {"numax_off", "no_env", "sig_bound", "gran_collapse"}  # flags of the stage background that rule out a confident state
COLUMNS = ["star", "numax", "dnu", "state", "p_rc", "p_rc_raw", "p_rc_std", "days", "weights", "reason"]


def run(cfg, folder, targets):
    """Stage evolution: RGB or RC for every star."""
    fits, background = folder.table("collapse"), folder.table("background")
    jobs = [dict(star=s, numax=float(fits.numax[s]), dnu=float(fits.dnu[s]), eps=float(fits.eps[s]), flag=fits.flag[s], background_flag=background.flag[s],
                 weights=weights(cfg, s), path=folder.ratio(s), ps_path=folder.spectrum(s), lc_path=folder.lightcurve(s), plot=folder.plot("evolution", s))
            for s in targets]
    folder.write("evolution", batch.run(classify_star, jobs, cfg.project.workers), COLUMNS, digits=6)


def weights(cfg, star):
    """Which weights a star needs, from the inlist and its name."""
    model = cfg.evolution.model
    return model if model != "auto" else "tess" if star.startswith("TIC") else "kepler"


def classify_star(job):
    """Classify one star and return its row of the table."""
    star, numax, dnu, weights = job["star"], job["numax"], job["dnu"], job["weights"]
    row = dict.fromkeys(COLUMNS, np.nan) | dict(star=star, numax=numax, dnu=dnu, state="", weights=weights, reason="")

    def skip(reason):
        return dict(row, reason=reason), f"{star} not classified: {reason}"

    if not (np.isfinite(dnu) and dnu > 0):
        return skip("no_dnu")
    if dnu > DNU_GIANT:
        return skip("not_giant")
    data = pd.read_parquet(job["path"])
    nu, snr = data["freq_uHz"].to_numpy(), data["snr"].to_numpy()
    row["days"] = 1e6 / 86400 / np.median(np.diff(nu))
    if weights == "tess":
        level = observed_level(data, job["ps_path"])
        if level is None or not Path(job["lc_path"]).is_file():
            return skip("no_light_curve")
        near = (nu > max(0.05, numax - 4 * dnu)) & (nu < numax + 4 * dnu) & (snr > 0)
        lc = pd.read_parquet(job["lc_path"], columns=["time", "flux"])
        power = yearly_power(lc["time"], lc["flux"], nu[near]) if near.sum() >= N_BINS else None
        if power is None:
            return skip("few_bins" if near.sum() < N_BINS else "short_data")
        nu, snr = nu[near], power / level[near]
    try:
        folded = profile(nu, snr, numax, dnu)
    except TooFewBins:
        return skip("few_bins")
    state, p, raw, spread = (v[0] for v in classifier(weights).classify(folded, dnu))
    reasons = ["short_data"] if row["days"] < MIN_DAYS[weights] else []
    if NO_NUMAX & set(job["background_flag"].split(";")):
        reasons.append("background_flag")
    if reasons:
        state = "uncertain"
    if "low_snr" in job["flag"].split(";"):
        reasons.append("low_snr")
    row.update(state=str(state), p_rc=p, p_rc_raw=raw, p_rc_std=spread, reason=";".join(reasons))
    if job.get("plot"):
        figures.evolution(job["plot"], row | dict(flag=""), folded, job["eps"])
    return row, f"{star} {state} P(RC) = {p:.3f} {row['reason']}"
