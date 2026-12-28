"""The figure of the stage sampling: the joint distributions of the parameters.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from ..modes.figures import PATTERN
from ..sheet import BLUE, RED, sheet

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
