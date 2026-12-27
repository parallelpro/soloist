"""The figures of the stages explore, peakbag, extensions and sampling.

Workflow: called by stages.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from ..sheet import (BLUE, DEGREES, FREQUENCY, GREEN, INK, MUTED, PURPLE, RATIO, RED, SMOOTH, CELLS, cells, echelle, extremes, image, mark, sheet,
                     smooth, spectrum)

AZIMUTHAL = {-1: ("v", GREEN), 0: ("o", RED), 1: ("^", PURPLE)}  # marker and colour of a dipole component
VISIBLE = 0.1  # smallest share of a component in the power of its mode to be marked
STRIPS = 5  # rows into which the spectrum is cut

PATTERN = {
    "Pattern": {r"$\Delta\nu$ ($\mu$Hz)": "dnu", r"$\varepsilon$": "eps", r"$\delta\nu_{02}$ ($\mu$Hz)": "d02", r"$\delta\nu_{03}$ ($\mu$Hz)": "d03",
                r"$\delta\nu_{01}$ / $\Delta\nu$": "d01", r"curvature ($\mu$Hz)": "curvature"},
    "Gravity modes": {r"$\Delta\Pi_1$ (s)": "dpi", r"$\varepsilon_{\rm g}$": "eps_g", "$q$": "q"},
    "Rotation": {r"$\delta\nu_{\rm g}$ ($\mu$Hz)": "split_g", r"$\delta\nu_{\rm p}$ ($\mu$Hz)": "split_p", "inclination (deg)": "incl"},
    "Width over that of radial modes": {rf"$\ell={l}$": f"broadening{l}" for l in (1, 2, 3)},
}
EXPLORE = PATTERN | {
    "Search": {"regime": "regime", r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", "starts tried": "n_trials",
               "kept for the full fits": "n_retained"},
}
PEAKBAG = PATTERN | {
    "Detected modes": {rf"$\ell={l}$": f"{{n_l{l}_det}} of {{n_l{l}}}" for l in range(4)},
    "Model": {"best fit": "best_model"} | {rf"$\ell={l}$": f"l{l}" for l in range(4)} | {
              "choice": "selection_status", r"lead on other types of $\ell=1$": "gap_l1", "lead on other spacings": "dpi_gap",
              "weak radial ridge": "weak_ridge", "regime": "regime", r"$\nu_{\rm max}$ ($\mu$Hz)": "numax"},
}


def starts(path, row, spectrum, found):
    """Stage explore: the echelle with what the best start predicts (its modes, or only its ridges), and the scores of all starts."""
    f, y = spectrum
    keep = abs(f - row["numax"]) <= found.handoff["half_width"]
    # Only starts with a short fit have more than their seed.
    seed = next((job["seed"] for job in found.handoff["jobs"] if job["name"] == row["name"]), {})
    row = seed | {k: v for k, v in row.items() if v == v}
    modes = dict(list(found.predictions[found.predictions.name == row["name"]].groupby("l")))
    ridges = {0: 0.0, 1: 0.5 + row.get("d01", np.nan), 2: -row["d02"] / row["dnu"], 3: 0.5 - row.get("d03", np.nan) / row["dnu"]}
    ridges = {l: ridge for l, ridge in ridges.items() if found.handoff["types"][f"l{l}"] != ["off"]}
    trials = found.trials.sort_values("score", ascending=False)
    lost = 1 + trials.score.max() - trials.score  # from 1, for the logarithm
    with sheet(path, "Level 0: starts, after their short fits", row, EXPLORE, (4.2, 0.3 + 0.19 * len(trials))) as (top, bottom):
        place = echelle(top, f[keep], y[keep], row["dnu"], row["eps"])
        for degree, ridge in ridges.items():
            label = rf"$\ell={degree}$"
            if degree in modes:
                nu = modes[degree].nu
                mark(top, place(nu), nu, np.ones(len(nu)), *DEGREES[degree], label)
            elif np.isfinite(ridge):
                top.axvline(place(row["dnu"] * (row["eps"] + ridge)), color=DEGREES[degree][1], ls=":", label=label)
        _scores(bottom, lost.fillna(1), [name if x == x else f"{name}, not compared" for name, x in zip(trials.name, lost)],
                trials.retained.to_numpy(bool), ("kept", "dropped"))
        bottom.set(xscale="log", xlim=(0.8, 20 * lost.max() if lost.any() else 20), xlabel="1 + score behind the best start")


def _scores(ax, x, names, filled, labels, also=np.nan):
    """One line for each name with a dot at x, filled or open. The name stands to the right of it and of a second value."""
    x, line = np.asarray(x, float), np.arange(len(x))
    for these, face, edge, label in ((filled, BLUE, BLUE, labels[0]), (~filled, "none", MUTED, labels[1])):
        ax.plot(x[these], line[these], "o", mfc=face, mec=edge, ms=5, label=label)
    for i, (name, right) in enumerate(zip(names, np.fmax(x, also))):
        ax.annotate(name, (right, i), (8, 0), textcoords="offset points", va="center", color=MUTED)
    ax.set(ylim=(len(x) - 0.3, -0.7), yticks=[])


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
        _modes(left, row, result, result.best.components)
        if gravity:
            _stretched(*right, row, result)
            right[0].set(ylim=left.get_ylim(), yticklabels=[])


def _modes(ax, row, result, components):
    """The echelle with the modes of a fit."""
    place = echelle(ax, result.frequency, result.spectrum, row["dnu"], row["eps"])
    for degree, g in components.groupby("l"):
        g = _dipoles(g) if degree == 1 else g[g.m == 0]
        mark(ax, place(g.fc), g.fc, g.detected, *DEGREES[degree], rf"$\ell={degree}$")


def _dipoles(components):
    """The components of the dipoles that can be seen at the inclination of the star."""
    return components[(components.l == 1) & (components.share > VISIBLE)]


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
    for m, g in _dipoles(result.best.components).groupby("m"):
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


GLITCH = {"acoustic depth (s)": "position", r"amplitude ($\mu$Hz)": "amplitude", "phase (rad)": "phase", "depth / acoustic radius": "fraction"}
VALUES = {  # what every effect adds to the results
    "helium_glitch": GLITCH, "convection_glitch": GLITCH,
    "magnetic_splitting": {r"shift ($\mu$Hz)": "mag", "field geometry $a$": "field_geometry", r"asymmetry ($\mu$Hz)": "asym",
                 "central component hidden": "hidden_centre"},
    "buoyancy_glitch": {"buoyancy radius, fraction": "position", r"amplitude ($\Delta\Pi_1$)": "amplitude", "phase (rad)": "phase"},
    "core_env_misalignment": {"obliquity (deg)": "obliquity", "inclination, core (deg)": "incl_g", "inclination, outer (deg)": "incl_p",
                     r"$\delta\nu_{\rm g}$ ($\mu$Hz)": "split_g", r"$\delta\nu_{\rm p}$ ($\mu$Hz)": "split_p"},
}


def gains(path, star, result):
    """Stage extensions: the echelle with the modes of the final fit, and the gain of every effect, alone and beside the others."""
    final, best = result.final.row, result.final.candidate or result.best
    tested = {name: effect.row for name, effect in result.extensions.items() if name != "final"}
    row, shown = dict(best.row, star=star, flag=""), {"Tests": {name.replace("_", " "): name for name in tested}} | PATTERN
    for name, r in tested.items():
        row[name] = "detected" if r["detected"] else r["error"] or ("not detected" if r["applicable"] else "does not apply")
        if r["detected"]:
            shown[name.replace("_", " ").capitalize()] = {label: f"{name}_{k}" for label, k in VALUES[name].items()}
            for k in VALUES[name].values():
                row |= {p + f"{name}_{k}": final.get(f"{name}_{p}{k}", r.get(p + k)) for p in ("", "e_")}
    fitted = [name for name, r in tested.items() if np.isfinite(r["delta_score"])]
    alone = np.array([tested[name]["delta_score"] for name in fitted])
    needed, line = [result.extensions[name].effect.detection_gain for name in fitted], np.arange(len(fitted))
    together = np.array([final.get(f"gain_{name}", np.nan) for name in fitted])
    with sheet(path, "Level 2: extensions", row, shown, (4.2, 0.3 + 0.19 * max(1, len(fitted)))) as (top, bottom):
        _modes(top, row, result, best.components)
        _scores(bottom, alone, [name.replace("_", " ") for name in fitted], np.array([tested[name]["detected"] for name in fitted], bool),
                ("detected", "not detected"), together)
        bottom.plot(together, line, "|", color=INK, ms=9, mew=1.5, label="beside the others")
        bottom.vlines(needed, line - 0.5, line + 0.5, color=INK, ls="--", lw=0.8, label="needed")
        bottom.set_xscale("symlog", linthresh=10)
        bottom.set(xlim=(min(-10, *alone, 0) * 1.2, 20 * max([1, *needed, *alone])), xlabel="Gain in score")


LIGHT = "#A6C5DE"  # of the wider contour and the histograms
LABEL = {name: label for lines in PATTERN.values() for label, name in lines.items()} | {
    "d01_slope": r"slope of $\delta\nu_{01}$", "q_slope": "slope of ln $q$", "q2": r"$q_2$",
    "incl_p": "incl., outer (deg)", "obliquity": "obliquity (deg)", "width": r"$\Gamma$ at $\nu_{\rm max}$ ($\mu$Hz)",
    "envelope_center": r"envelope centre ($\mu$Hz)", "envelope_width": r"envelope width ($\mu$Hz)", "mag": r"magnetic shift ($\mu$Hz)"}
SHARES = 0.95, 0.68  # of the draws inside of a contour
CELLS_2D, BLUR = 40, 1.3  # cells per axis of a joint distribution, and its smoothing in cells


def corner(path, row, parameters, draws, names):
    """Stage sampling: the joint distributions of these parameters. Lines mark the fit.

    parameters is their table with the quantiles. The draws are for one model with its mode labels. Other models and other period
    spacings are not part of them.
    """
    names = [name for name in names if name in draws]
    table = parameters.set_index("parameter")
    shown = {"Median and 68% interval": {LABEL.get(k, k): k for k in names},
             "Chains": {"model": "best_model", "chains": "n_chains", "draws": "n_draws", "effective draws, least": "ess", "of": "slowest",
                        r"$\hat R$, largest": "rhat", "diverged": "n_diverged"}}
    row = row | {k: _interval(*table.loc[k, ["median", "p16", "p84"]]) for k in names} | dict(ess=f"{float(row['ess']):.0f}")
    n = max(1, len(names))
    with sheet(path, "Level 3: posterior of the adopted model", row, shown, (6.4 / n,) * n, columns=n, gap=0.06, between=0.06) as axes:
        for i, ax in enumerate(axes):
            (down, right), y = divmod(i, n), None
            if right > down or not names:
                ax.set_axis_off()
                continue
            x = draws[names[right]].to_numpy()
            if right < down:
                y = draws[names[down]].to_numpy()
                _joint(ax, x, y)
                ax.axhline(table.fit[names[down]], color=RED, lw=0.8)
                ax.set_ylim(_range(y))
            else:
                ax.hist(x, CELLS_2D, _range(x), histtype="stepfilled", color=LIGHT, ec=BLUE)
                ax.set_title(LABEL.get(names[right], names[right]), loc="left", pad=3)
            ax.axvline(table.fit[names[right]], color=RED, lw=0.8)
            ax.set_xlim(_range(x))
            ax.locator_params(nbins=3)
            ax.tick_params(axis="x", labelrotation=45, labelbottom=down == n - 1)
            ax.tick_params(axis="y", labelleft=right == 0 < down, left=right < down)
            ax.ticklabel_format(useOffset=False)
            if right == 0 < down:
                ax.set_ylabel(LABEL.get(names[down], names[down]))
                ax.yaxis.set_label_coords(-0.53 * n / 6.4, 0.5)  # in inches, whatever the size of the panels


def _range(x):
    """The interval that holds nearly all draws, with some room."""
    low, high = np.quantile(x, (0.002, 0.998))
    room = 0.08 * (high - low) or 1e-6
    return low - room, high + room


def _joint(ax, x, y):
    """Contours that enclose given shares of the draws."""
    counts, a, b = np.histogram2d(x, y, CELLS_2D, (_range(x), _range(y)))
    counts = gaussian_filter(counts, BLUR)
    fall = np.sort(counts.ravel())[::-1]
    levels = [fall[np.searchsorted(np.cumsum(fall), share * fall.sum())] for share in SHARES]
    middle = [0.5 * (e[1:] + e[:-1]) for e in (a, b)]
    if levels[0] < levels[1] < fall[0]:
        ax.contourf(*middle, counts.T, [*levels, fall[0]], colors=[LIGHT, BLUE])


def _interval(median, low, high):
    """A median with its distances to the ends of the interval, to two digits of the smaller one."""
    if not np.isfinite(median):
        return "–"
    up, down = high - median, median - low
    digits = max(0, 1 - int(np.floor(np.log10(max(min(up, down), 1e-12)))))
    return rf"${median:.{digits}f}^{{+{up:.{digits}f}}}_{{-{down:.{digits}f}}}$"
