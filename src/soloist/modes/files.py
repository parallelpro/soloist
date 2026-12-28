"""What the four stages of the mode fit do with files: read the spectrum, run the fit of a star, write its tables.

Workflow: used by stage.py of explore, peakbag, extensions and sampling.
"""
from time import perf_counter

import numpy as np
import pandas as pd

from ..lightcurves.spikes import clean_spikes, mask_cadence_lines
from ..scaling import dnu_scaling
from .model.regimes import Unfit


def read_spectrum(folder, star, numax, mask_lines):
    """Read the S/B of a star without instrumental lines: (frequency, S/B), and the level of the background."""
    data = pd.read_parquet(folder.ratio(star))
    f = data.freq_uHz.to_numpy()
    y, _ = clean_spikes(f, data.snr.to_numpy(), numax, dnu_scaling(numax))
    if mask_lines:
        y, _ = mask_cadence_lines(f, y)
    return (f, y), data.get("observed_background")


def publish(out, label, fit, lists=False):
    """Write the tables of a fit: detected modes, their components and covariance, and with lists all modes of the model."""
    tables = {"modes": (fit.modes, "modes"), "components": (fit.components, "components")}
    if lists:
        tables["lists"] = fit.predictions, "list"
    for sub, (table, suffix) in tables.items():
        (out / sub).mkdir(parents=True, exist_ok=True)
        table.to_csv(out / sub / f"{label}.{suffix}.csv", index=False)
    (out / "covariance").mkdir(exist_ok=True)
    np.savez(out / "covariance" / f"{label}.npz", **fit.covariance)


def fitted(job):
    """Run job["fit"], and return its row and a message. A star whose spectrum allows no fit gets a row with the reason."""
    start = perf_counter()
    try:
        row, message = job["fit"](**{k: v for k, v in job.items() if k != "fit"})
    except Unfit as error:
        row, message = dict(flag="not_fitted", reason=str(error)), f"not fitted: {error}"
    seconds = perf_counter() - start
    return dict(star=job["star"]) | row | dict(time=seconds), f"{job['star']} {message} [{seconds:.1f} s]"
