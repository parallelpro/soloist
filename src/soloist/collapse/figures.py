"""The figure of the stage collapse: the echelle, the folded spectrum with its ridges, and the scan of Δν.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..sheet import BLUE, DATA, DEGREES, INK, MUTED, RATIO, SMOOTH, echelle, sheet
from . import folded

COLLAPSE = {
    "Pattern": {r"$\Delta\nu$ ($\mu$Hz)": "dnu", r"$\varepsilon$": "eps", r"$\delta\nu_{02}$ ($\mu$Hz)": "d02", r"$\delta\nu_{01}$ ($\mu$Hz)": "d01"},
    "Visibility": {r"$V_1^2$": "V1", r"$V_2^2$": "V2", r"$V_3^2$": "V3", "radial amplitude (ppm)": "A_max"},
    r"Ridges, height and width ($\mu$Hz)": {rf"$\ell={l}$": f"{{h{l}}},  {{w{l}}}" for l in range(3)},
    "Trust": {"quality": "quality", r"gain in $\ln L$ over no ridges": "dlogL_flat", "harmonic combs removed": "n_comb"},
    "Start": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"$\Delta\nu$ ($\mu$Hz)": "dnu_start", "from": "start_from",
              "scanned, fraction": "dnu_scan_range", r"expected $\varepsilon$": "eps_prior"},
}


def collapse(path, row, fit):
    """The echelle, the folded spectrum with the fitted ridges, and the likelihood of the other Δν.

    fit is the result of ridges.fit_ridges, row the row of the table.
    """
    dnu, (tried, posterior, smoothed) = row["dnu"], fit.trials
    with sheet(path, "Collapsed echelle", row, COLLAPSE, (2.8, 1.7, 1.5)) as (top, middle, bottom):
        place = echelle(top, fit.nu, fit.snr, dnu, row["eps"])
        top.axhline(row["numax"], color=INK, ls="--", lw=0.8, label=r"$\nu_{\rm max}$")
        for n, draw in ((100, lambda x: middle.step(*x, where="mid", color=SMOOTH, label="mean of the orders")),
                        (1000, lambda x: middle.plot(*x, color=INK, lw=1.3, label="fit"))):
            phase = folded.phases(n)
            order = np.argsort(place(phase * dnu))
            mean = folded.fold(fit.nu, fit.snr, dnu, n)[0][0] if n == 100 else folded.ridges(fit.theta, phase)
            draw((place(phase * dnu)[order], mean[order]))
        for degree, centre in enumerate(folded.centres(fit.theta) % 1):
            for ax in (top, middle):
                if np.isfinite(row[f"h{degree}"]):
                    ax.axvline(place(centre * dnu), color=DEGREES[degree][1], ls=":", label=rf"$\ell={degree}$" if ax is middle else None)
        middle.set(xlim=top.get_xlim(), xlabel=top.get_xlabel(), ylabel="Mean " + RATIO[0].lower() + RATIO[1:])
        best = np.max(smoothed)
        bottom.plot(tried, posterior - best, ".", color=DATA, ms=3, label="trials")
        bottom.plot(tried, smoothed - best, color=INK, label="smoothed")
        bottom.axvspan(dnu - row["e_dnu"], dnu + row["e_dnu"], color=BLUE, alpha=0.25, lw=0, label=r"$\Delta\nu$ and its error")
        bottom.axvline(row["dnu_start"], color=MUTED, ls="--", lw=0.8, label="start")
        bottom.set(xlim=tried[[0, -1]], xlabel=r"$\Delta\nu$ tried ($\mu$Hz)", ylabel=r"$\ln$ posterior $-$ best")
