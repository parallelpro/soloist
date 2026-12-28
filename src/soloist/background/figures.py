"""The figures of the stage background: the spectrum with its background, and the search for a starting νmax.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..lightcurves.spectrum import log_smooth
from ..sheet import BLUE, FREQUENCY, GREEN, INK, MUTED, PURPLE, RATIO, RED, SALMON, SMOOTH, extremes, sheet, smooth, spectrum
from .locate import SNR_MIN

PARTS = {  # line of every part of the background fit
    "low": ("low frequency", PURPLE, ":"), "gran1": ("granulation 1", BLUE, "--"), "gran2": ("granulation 2", GREEN, "-."),
    "envelope": ("oscillations", RED, "--"), "white": ("white noise", MUTED, ":"), "leak": ("window leakage", SALMON, ":")}
LOCATED = {
    "Result": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"$\Delta\nu$ ($\mu$Hz)": "dnu", "strength of the spacing": "snr"},
    r"$\nu_{\rm max}$ of the passes ($\mu$Hz)": {r"1, $\Delta\nu$ free": "numax_1", r"2, $\Delta\nu$ fixed": "numax_2"},
    "Check": {r"scatter of $\Delta\nu$ / $\Delta\nu$": "dnu_spread"},
}
BACKGROUND = {
    "Oscillations": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"width $\sigma$ ($\mu$Hz)": "sig_env", r"height (ppm$^2$ $\mu$Hz$^{-1}$)": "Pg",
                     "height / background": "hbr"},
    "Granulation (ppm, $\\mu$Hz)": {"low frequency, amplitude": "a0", "low frequency, knee": "b0", "1, amplitude": "a1", "1, knee": "b1",
                                    "2, amplitude": "a2", "2, knee": "b2", "exponent": "c"},
    "Noise": {r"white (ppm$^2$ $\mu$Hz$^{-1}$)": "white", r"leakage at $\nu_{\rm max}$ / background": "leak_numax",
              r"Nyquist frequency ($\mu$Hz)": "nyquist"},
    "Start": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax_start", r"$\Delta\nu$ ($\mu$Hz)": "dnu_start", "from": "start_from"},
}


def located(path, star, found, curves):
    """The search of locate: how regular the spectrum is around every frequency, and the νmax found from it."""
    centre, *passes = curves
    passes = [s / np.median(s[s > 0]) for s in passes]
    with sheet(path, "Starting values from the spacing of the modes", dict(star=star) | found, LOCATED, (3.2,)) as (ax,):
        for s, color, label in zip(passes, (BLUE, RED), (r"1, $\Delta\nu$ free", r"2, $\Delta\nu$ fixed")):
            ax.loglog(centre, s, color=color, label=label)
        ax.axhline(SNR_MIN, color=MUTED, ls=":", label="weak if 1 stays below")
        ax.axvline(found["numax"], color=INK, ls="--", lw=0.8, label=r"$\nu_{\rm max}$")
        ax.set(xlim=centre[[0, -1]], ylim=(0.3, 2 * np.max(passes)), xlabel=FREQUENCY, ylabel="Strength of the spacing / median")


def background(path, row, nu, power, parts):
    """The spectrum with every part of its fit, and S/B around νmax.

    parts holds the power of every part at nu, with the names of PARTS.
    """
    level = sum(p for name, p in parts.items() if name != "envelope")
    with sheet(path, "Granulation background", row, BACKGROUND, (3.4, 2.4)) as (top, bottom):
        spectrum(top, nu, power, log=True)
        top.plot(*log_smooth(nu, power), color=SMOOTH)
        k = np.unique(np.geomspace(1, len(nu), 1000).astype(int) - 1)
        for name, (label, color, style) in PARTS.items():
            if parts[name].any():
                top.plot(nu[k], parts[name][k], color=color, ls=style, label=label)
        top.plot(nu[k], (level + parts["envelope"])[k], color=INK, lw=1.3, label="sum")
        end = nu > 0.9 * nu[-1]
        top.set(xscale="log", yscale="log", xlim=nu[[0, -1]], ylim=(0.2 * np.median(power[end]), 2 * power.max()), xlabel=FREQUENCY,
                ylabel=r"Power density (ppm$^2$ $\mu$Hz$^{-1}$)")
        near = abs(nu - row["numax"]) < 6 * row["sig_env"]
        f, ratio = nu[near], (power / level)[near]
        spectrum(bottom, f, ratio)
        bottom.plot(*extremes(f, smooth(f, ratio, row["sig_env"] / 10)), color=SMOOTH, label="smoothed")
        bottom.plot(f, (1 + parts["envelope"] / level)[near], color=INK, lw=1.3, label="fit")
        bottom.axvline(row["numax"], color=INK, ls="--", lw=0.8, label=r"$\nu_{\rm max}$")
        bottom.set(yscale="log", xlim=f[[0, -1]], ylim=(0.1, 1.5 * ratio.max()), xlabel=FREQUENCY, ylabel=RATIO)
