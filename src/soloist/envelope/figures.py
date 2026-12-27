"""The figures of the stages background, collapse and evolution.

Workflow: called by background.py, collapse.py and evolution.py for every star, if save_plots is on. Uses the page layout of
soloist.sheet.
"""

import numpy as np

from ..data.spectrum import log_smooth
from ..sheet import (BLUE, DATA, DEGREES, FREQUENCY, GREEN, INK, MUTED, PURPLE, RATIO, RED, SALMON, SMOOTH, echelle, extremes, sheet, smooth,
                     spectrum)
from . import folded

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
COLLAPSE = {
    "Pattern": {r"$\Delta\nu$ ($\mu$Hz)": "dnu", r"$\varepsilon$": "eps", r"$\delta\nu_{02}$ ($\mu$Hz)": "d02", r"$\delta\nu_{01}$ ($\mu$Hz)": "d01"},
    "Visibility": {r"$V_1^2$": "V1", r"$V_2^2$": "V2", r"$V_3^2$": "V3", "radial amplitude (ppm)": "A_max"},
    r"Ridges, height and width ($\mu$Hz)": {rf"$\ell={l}$": f"{{h{l}}},  {{w{l}}}" for l in range(3)},
    "Trust": {"quality": "quality", r"gain in $\ln L$ over no ridges": "dlogL_flat", "harmonic combs removed": "n_comb"},
    "Start": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"$\Delta\nu$ ($\mu$Hz)": "dnu_start", "from": "start_from",
              "search, fraction": "dnu_range", r"expected $\varepsilon$": "eps_prior"},
}
EVOLUTION = {
    "State": {"state": "state", "P(clump)": "p_rc", "before calibration": "p_rc_raw", "spread of the networks": "p_rc_std", "reason": "reason"},
    "Input": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"$\Delta\nu$ of collapse ($\mu$Hz)": "dnu", "length of the data (d)": "days", "weights": "weights"},
}


def located(path, star, found, curves):
    """The search of locate: how regular the spectrum is around every frequency, and the νmax found from it."""
    from .locate import SNR_MIN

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


def collapse(path, row, fit):
    """The echelle, the folded spectrum with the fitted ridges, and the likelihood of the other Δν.

    fit is the result of collapse.fit_ridges, row the row of the table.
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


def evolution(path, row, folded, eps):
    """The folded spectrum that the networks see, and the state."""
    left, n = eps - 0.25, len(folded)
    first = int(np.floor(left * n))
    with sheet(path, "Red-giant branch or clump", row, EVOLUTION, (2.8,)) as (ax,):
        ax.stairs(folded[np.arange(first, first + n + 1) % n], np.arange(first, first + n + 2) / n, color=INK)
        ax.axvline(eps, color=DEGREES[0][1], ls=":", label=r"$\ell=0$")
        ax.set(xlim=(left, left + 1), ylim=(0, 1.05), xlabel=r"$\nu/\Delta\nu$ $-$ order", ylabel=RATIO + ", relative")
