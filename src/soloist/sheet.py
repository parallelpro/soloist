"""The common layout of all figures of a run.

Workflow: used by the figures.py of the folders data, envelope and peakbag. Each stage draws its panels, this module
supplies the page around them.

The star and the step are on top and the panels on the left. The column on the right lists every result of the step with
its error. The list is the same for every star, so a missing value is visible as "–". Fonts, colours, markers and the
echelle (radial modes at ε) are the same everywhere. The fonts come with matplotlib, so no LaTeX is needed.
"""

from contextlib import contextmanager
from functools import cache

import numpy as np

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.7, "lines.linewidth": 1.0,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 2, "ytick.minor.size": 2,
}
BLUE, RED, SALMON, GREEN, LILAC, PURPLE = "#2166AC", "#B2182B", "#EF8A62", "#4D9221", "#C2A5CF", "#762A83"
INK, MUTED, DATA, SMOOTH = "#191919", "0.45", "0.8", "0.45"  # text and models, labels, spectra, smoothed spectra
DEGREES = {0: ("o", BLUE), 1: ("^", RED), 2: ("s", SALMON), 3: ("v", LILAC)}  # marker and colour of a mode
DPI = 150

# Inches. The panels end at PANELS[1], the column of results spans COLUMN.
WIDTH, PANELS, COLUMN = 10.2, (0.7, 7.1), (7.5, 9.95)
HEAD, FOOT, GAP, BETWEEN = 0.85, 0.5, 0.7, 0.25  # above, below, between rows and between columns of panels
BINS = round(DPI * (PANELS[1] - PANELS[0]))  # one per pixel of a panel
LINE = 0.175  # height of a line of the results
FREQUENCY = r"Frequency ($\mu$Hz)"
RATIO = "Signal / background"


@contextmanager
def sheet(path, step, row, shown, heights, columns=1, gap=GAP, between=BETWEEN):
    """Open a page, yield the axes of its panels row by row, and save it at the end.

    path       where to save
    step       the title below the name of the star
    row        the results by name, among them star and flag
    shown      what the column on the right prints: {heading: {label: name in row}}, see text
    heights    height of each row of panels in inches. They grow if the column needs more space
    columns    panels per row

    A panel with labelled artists gets a legend above it.
    """
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    shown = {"Flags": _flags(row)} | {head: {label: text(row, name) for label, name in lines.items()} for head, lines in shown.items()}
    need = LINE * sum(len(lines) + 1.8 for lines in shown.values())
    free = sum(heights) + gap * (len(heights) - 1)
    heights = [h + max(0, need - free) * h / sum(heights) for h in heights]
    height = HEAD + sum(heights) + gap * (len(heights) - 1) + FOOT
    with rc_context(STYLE):
        fig = Figure(figsize=(WIDTH, height), dpi=DPI)
        FigureCanvasAgg(fig).get_renderer().mathtext_parser = _mathtext()
        fig.text(PANELS[0] / WIDTH, 1 - 0.3 / height, row["star"], size=14, weight="bold", color=INK, va="baseline")
        fig.text(PANELS[0] / WIDTH, 1 - 0.48 / height, step, color=MUTED, va="baseline")
        _column(fig, shown, height)
        axes, top = [], height - HEAD
        wide = (PANELS[1] - PANELS[0] - between * (columns - 1)) / columns
        for h in heights:
            for k in range(columns):
                left = PANELS[0] + k * (wide + between)
                axes.append(fig.add_axes((left / WIDTH, (top - h) / height, wide / WIDTH, h / height)))
            top -= h + gap
        yield axes
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            if labels:
                ax.legend(handles, labels, loc="lower right", bbox_to_anchor=(1, 1), ncols=len(labels), frameon=False,
                          borderaxespad=0.2, borderpad=0, handlelength=1.8, handletextpad=0.4, columnspacing=1.2)
        fig.savefig(path)


@cache
def _mathtext():
    """One parser of formulae for all figures of a process. It remembers the labels, which are the same for every star."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    return FigureCanvasAgg(Figure()).get_renderer().mathtext_parser


def text(row, name):
    """A result as it is printed: value ± error, with the error e_<name> to two digits, or "–" if it is missing.

    A name with braces combines several results, as in "{n_l0_det} of {n_l0}".
    """
    if "{" in name:
        return name.format_map({k: text(row, k) for k in row})
    value, error = row.get(name), row.get("e_" + name)
    if value is None or value == "":
        return "–"
    if isinstance(value, (str, bool, np.bool_)):
        return {"True": "yes", "False": "no"}.get(str(value), str(value))
    if not np.isfinite(value):
        return "–"
    if error is not None and np.isfinite(error) and error > 0:
        digits = max(0, 1 - int(np.floor(np.log10(error))))
        return f"{value:.{digits}f} ± {error:.{digits}f}".replace("-", "−")
    if value == round(value) or abs(value) >= 1000:
        return f"{value:.0f}".replace("-", "−")
    return f"{value:.4g}".replace("-", "−")


def _flags(row):
    """The flags of a star as lines of the column."""
    flag = row.get("flag")
    return dict.fromkeys(flag.split(";"), "") if isinstance(flag, str) and flag else {"none": ""}


def _column(fig, shown, height):
    """Print the results on the right: headings, labels on the left, values on the right."""
    left, right = (x / WIDTH for x in COLUMN)
    y = height - HEAD
    for head, lines in shown.items():
        fig.text(left, y / height, head, weight="bold", color=INK, va="top")
        y -= 0.25 * LINE
        for label, value in lines.items():
            y -= LINE
            fig.text(left, y / height, label, color=RED if head == "Flags" and label != "none" else MUTED, va="top")
            fig.text(right, y / height, value, color=INK, va="top", ha="right")
        y -= 1.55 * LINE


def spectrum(ax, f, y, log=False, **line):
    """Draw a spectrum in grey. Only the lowest and highest value in every pixel are drawn, which looks the same and is faster."""
    ax.plot(*extremes(f, y, log), **dict(color=DATA, lw=0.5, rasterized=True) | line)


def extremes(x, y, log=False, n=BINS):
    """Thin out a curve for drawing: the lowest and highest y in each of n equal bins of x.

    x must be ascending. With log the bins are equal in ln x. If bins are no wider than a pixel, the drawn line looks the
    same. The input comes back unchanged if this would not save points.
    """
    t = np.log(x) if log else x
    k = np.floor((t - t[0]) * (n / (t[-1] - t[0])))
    start = np.flatnonzero(np.concatenate([[True], k[1:] != k[:-1]]))
    if 2 * len(start) >= len(x):
        return x, y
    last = np.concatenate([start[1:], [len(x)]]) - 1
    ends = np.column_stack([np.minimum.reduceat(y, start), np.maximum.reduceat(y, start)])
    return np.column_stack([x[start], x[last]]).ravel(), ends.ravel()


def smooth(f, y, width):
    """Running mean of y over `width` in frequency. Near the ends it averages fewer points."""
    half = max(1, int(round(width / (f[1] - f[0]) / 2)))
    total = np.concatenate([[0], np.cumsum(y)])
    i = np.arange(len(y))
    lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, len(y))
    return (total[hi] - total[lo]) / (hi - lo)


CELLS, BLUR = 200, 9  # columns of an echelle, and those of the window that smooths its rows


def cells(f, y, edges):
    """Mean of y in the cells of an echelle, smoothed along each row.

    edges are the frequencies that bound the cells, for rows of CELLS columns. A cell may be narrower than a frequency bin.
    """
    total = np.interp(edges, f + (f[1] - f[0]) / 2, np.cumsum(y) * (f[1] - f[0]))
    window = np.hanning(BLUR + 2)
    return np.convolve(np.diff(total) / np.diff(edges), window / window.sum(), "same").reshape(-1, CELLS)


def image(ax, columns, rows, power):
    """Draw S/B in grey on a square-root scale. `columns` and `rows` are the edges of the cells."""
    top = max(2.0, np.percentile(power, 99))
    ax.pcolormesh(columns, rows, np.sqrt(np.clip(power, 1, top)), cmap="Greys", rasterized=True)


def echelle(ax, f, y, dnu, eps):
    """Draw the echelle of a spectrum, with the radial modes at ε. Returns the function that gives the x position of a frequency."""
    left = eps - 0.25
    orders = np.arange(np.floor(f[0] / dnu - left), np.ceil(f[-1] / dnu - left) + 1)
    edges = dnu * (left + np.linspace(orders[0], orders[-1], CELLS * (len(orders) - 1) + 1))
    image(ax, left + np.linspace(0, 1, CELLS + 1), dnu * (left + orders), cells(f, y, edges))
    ax.set(xlim=(left, left + 1), ylim=f[[0, -1]], xlabel=r"$\nu/\Delta\nu$ $-$ order", ylabel=FREQUENCY)
    return lambda nu: (nu / dnu - left) % 1 + left


def mark(ax, x, nu, detected, marker, color, label):
    """Mark modes in an echelle: open symbols if detected, dots if not."""
    x, nu, detected = np.asarray(x), np.asarray(nu), np.asarray(detected, bool)
    ax.plot(x[~detected], nu[~detected], ".", color=color, ms=2)
    ax.plot(x[detected], nu[detected], marker, mfc="none", mec=color, ms=5, mew=1.1, label=label)
