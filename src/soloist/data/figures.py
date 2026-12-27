"""The figure of the stage lightcurves.

Workflow: called by lightcurves.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""

import numpy as np

from ..sheet import BLUE, FREQUENCY, INK, sheet, spectrum
from .spectrum import log_smooth

SHOWN = {
    "Light curve": {"mission": "mission", "pipeline": "authors", "flux": "flux", "segments": "segments", "span (d)": "span",
                    "duty cycle": "duty", "cadence (s)": "cadence", "points": "points", "outliers cut": "clipped",
                    r"high-pass $\sigma$ (d)": "highpass"},
    "Scatter (ppm)": {"total": "scatter", "point to point": "noise"},
    "Spectrum": {r"resolution ($\mu$Hz)": "resolution", r"highest frequency ($\mu$Hz)": "highest",
                 r"level at the end (ppm$^2$ $\mu$Hz$^{-1}$)": "white"},
}


def lightcurve(path, star, lc, nu, psd):
    """Draw the light curve, in alternating shades per quarter or sector, and its power spectrum."""
    time, flux, segment = (lc[k].to_numpy() for k in ("time", "flux", "segment"))
    a, step = lc.attrs, np.median(np.diff(time))
    robust = lambda x: 1.4826 * np.median(abs(x - np.median(x)))
    row = dict(star=star, mission=a.get("mission", "").replace("kepler", "Kepler").replace("tess", "TESS"),
               authors=", ".join(sorted(set(a.get("authors", {}).values()))), flux=", ".join(a.get("flux_column", [])),
               segments=len(np.unique(segment)), span=time[-1] - time[0], duty=len(time) * step / (time[-1] - time[0] + step),
               cadence=86400 * step, points=len(time), clipped=a.get("n_clipped", 0), highpass=a.get("highpass_sigma_d"),
               scatter=robust(flux), noise=robust(np.diff(flux)) / np.sqrt(2),
               resolution=nu[1] - nu[0], highest=nu[-1], white=psd[nu > 0.95 * nu[-1]].mean())
    with sheet(path, "Light curve and power spectrum", row, SHOWN, (2.2, 3.2)) as (top, bottom):
        for i, s in enumerate(np.unique(segment)):
            here = segment == s
            top.plot(time[here], flux[here], ",", color=BLUE if i % 2 == 0 else "#92C5DE", rasterized=True)
        lo, hi = np.percentile(flux, [0.1, 99.9])
        top.set(xlim=time[[0, -1]], ylim=(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)), xlabel=f"Time (d, {a.get('time_ref', 'as given')})".replace(" - ", " − "),
                ylabel="Flux (ppm)")
        ok = psd > 0
        spectrum(bottom, nu[ok], psd[ok], log=True, label="spectrum")
        bottom.plot(*log_smooth(nu[ok], psd[ok]), color=INK, label="mean in logarithmic bins")
        bottom.set(xscale="log", yscale="log", xlim=nu[[0, -1]], ylim=(np.percentile(psd[ok], 1), 2 * psd.max()), xlabel=FREQUENCY,
                   ylabel=r"Power density (ppm$^2$ $\mu$Hz$^{-1}$)")
