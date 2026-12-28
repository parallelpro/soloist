"""The figures of the stage peakbag: spectrum and model, and the echelles in Δν and ΔΠ₁.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..modes.figures import PATTERN, dipoles, draw_modes
from ..sheet import CELLS, DEGREES, FREQUENCY, GREEN, INK, PURPLE, RATIO, RED, SMOOTH, cells, extremes, image, mark, sheet, smooth, spectrum

AZIMUTHAL = {-1: ("v", GREEN), 0: ("o", RED), 1: ("^", PURPLE)}  # marker and colour of a dipole component
STRIPS = 5  # rows into which the spectrum is cut
PEAKBAG = PATTERN | {
    "Detected modes": {rf"$\ell={l}$": f"{{n_l{l}_det}} of {{n_l{l}}}" for l in range(4)},
    "Model": {"best fit": "best_model"} | {rf"$\ell={l}$": f"l{l}" for l in range(4)} | {
              "choice": "selection_status", r"lead on other types of $\ell=1$": "gap_l1", "lead on other spacings": "dpi_gap",
              "lead on other splittings": "split_gap",
              "weak radial ridge": "weak_ridge", "regime": "regime", r"$\nu_{\rm max}$ ($\mu$Hz)": "numax"},
}


def fit(path, row, result):
    """Stage peakbag: the spectrum in strips with the adopted model and its modes, and the ratio of the two."""
    f, y, mean = result.frequency, result.spectrum, result.best.mean
    modes, width = result.modes, 0.01 * row["dnu"]
    running = smooth(f, y, width)
    ends = np.linspace(f[0], f[-1], STRIPS + 1)
    with sheet(path, "Level 1: fit of the spectrum", row, PEAKBAG, (1.05,) * STRIPS + (0.9,), gap=0.32) as (*strips, last):
        for ax, lo, hi in zip(strips, ends, ends[1:]):
            here = (f >= lo) & (f <= hi)
            spectrum(ax, f[here], y[here])
            ax.plot(f[here], running[here], color=SMOOTH, label="smoothed" if ax is strips[0] else None)
            ax.plot(f[here], mean[here], color=INK, lw=1.0, label="model" if ax is strips[0] else None)
            for degree, g in modes.groupby("l"):
                marker, color = DEGREES[degree]
                at, seen = g.fc.to_numpy(), g.detected.to_numpy(bool)
                height = 0.93 - 0.09 * (degree == 1)
                inside = (at >= lo) & (at <= hi)
                ax.plot(at[inside & seen], np.full((inside & seen).sum(), height), marker, mfc="none", mec=color, ms=4, mew=1,
                        transform=ax.get_xaxis_transform())
                if ax is strips[0]:
                    ax.plot([], [], marker, mfc="none", mec=color, ms=4, mew=1, label=rf"$\ell={degree}$")
            ax.set(yscale="log", xlim=(lo, hi), ylim=(0.2, 12 * max(5, mean.max())))
        strips[STRIPS // 2].set_ylabel(RATIO)
        spectrum(last, f, y / mean)
        last.plot(*extremes(f, smooth(f, y / mean, width)), color=SMOOTH)
        last.axhline(1, color=INK, lw=0.8)
        last.set(xlim=f[[0, -1]], ylim=(0, None), xlabel=FREQUENCY, ylabel="Data / model")


def echelles(path, row, result):
    """Stage peakbag: the spectrum folded by Δν. If the star has a ΔΠ₁, also the stretched periods of its dipoles folded by ΔΠ₁.

    The markers of the dipoles show their rotational components.
    """
    gravity = row["dpi"] > 0
    with sheet(path, "Level 1: echelles", row, PEAKBAG, (6.3,), columns=1 + gravity) as (left, *right):
        draw_modes(left, row, result, result.best.components)
        if gravity:
            _stretched(*right, row, result)
            right[0].set(ylim=left.get_ylim(), yticklabels=[])


def _stretched(ax, row, result):
    """The stretched periods of the dipoles folded by ΔΠ₁. The modes of m = 0 lie at ε_g."""
    (model, solution), f = result.best.solver, result.frequency
    left = row["eps_g"] - 0.5

    def phase(nu):
        return model.relation.stretched(nu, solution["x"]) + row["eps_g"] - left

    # The phase falls with frequency. Every row is one order, between the frequencies where a new one begins.
    s = phase(f)
    orders = np.arange(np.ceil(s[-1]), np.floor(s[0]) + 1)
    edges = np.interp(-np.linspace(orders[-1], orders[0], CELLS * (len(orders) - 1) + 1), -s, f)
    image(ax, left + np.linspace(0, 1, CELLS + 1), edges[::CELLS], cells(f, _without(result), edges)[:, ::-1])
    for m, g in dipoles(result.best.components).groupby("m"):
        nu = g.fc.to_numpy()
        mark(ax, phase(nu) % 1 + left, nu, g.detected, *AZIMUTHAL[m], f"$m={m:+d}$" if m else "$m=0$")
    ax.set(xlim=(left, left + 1), xlabel=r"$\tau/\Delta\Pi_1$ $-$ order")


def _without(result):
    """The spectrum with all detected modes blanked except the dipoles."""
    y = result.spectrum.copy()
    others = result.best.components.query("l != 1 and detected")
    for nu, width in zip(others.fc, others.gamma):
        y[abs(result.frequency - nu) < 1.5 * width] = 1.0
    return y
