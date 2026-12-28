"""What the figures of the four levels share: the values listed beside them, the modes in an echelle, and a list of scores.

Workflow: used by figures.py of explore, peakbag, extensions and sampling. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..sheet import BLUE, DEGREES, MUTED, echelle, mark

VISIBLE = 0.1  # smallest share of a component in the power of its mode to be marked
PATTERN = {
    "Pattern": {r"$\Delta\nu$ ($\mu$Hz)": "dnu", r"$\varepsilon$": "eps", r"$\delta\nu_{02}$ ($\mu$Hz)": "d02", r"$\delta\nu_{03}$ ($\mu$Hz)": "d03",
                r"$\delta\nu_{01}$ / $\Delta\nu$": "d01", r"curvature ($\mu$Hz)": "curvature"},
    "Gravity modes": {r"$\Delta\Pi_1$ (s)": "dpi", r"$\varepsilon_{\rm g}$": "eps_g", "$q$": "q"},
    "Rotation": {r"$\delta\nu_{\rm g}$ ($\mu$Hz)": "split_g", r"$\delta\nu_{\rm p}$ ($\mu$Hz)": "split_p", "inclination (deg)": "incl"},
    "Width over that of radial modes": {rf"$\ell={l}$": f"broadening{l}" for l in (1, 2, 3)},
}


def draw_scores(ax, x, names, filled, labels, also=np.nan):
    """One line for each name with a dot at x, filled or open. The name stands to the right of it and of a second value."""
    x, line = np.asarray(x, float), np.arange(len(x))
    for these, face, edge, label in ((filled, BLUE, BLUE, labels[0]), (~filled, "none", MUTED, labels[1])):
        ax.plot(x[these], line[these], "o", mfc=face, mec=edge, ms=5, label=label)
    for i, (name, right) in enumerate(zip(names, np.fmax(x, also))):
        ax.annotate(name, (right, i), (8, 0), textcoords="offset points", va="center", color=MUTED)
    ax.set(ylim=(len(x) - 0.3, -0.7), yticks=[])


def draw_modes(ax, row, result, components):
    """The echelle with the modes of a fit."""
    place = echelle(ax, result.frequency, result.spectrum, row["dnu"], row["eps"])
    for degree, g in components.groupby("l"):
        g = dipoles(g) if degree == 1 else g[g.m == 0]
        mark(ax, place(g.fc), g.fc, g.detected, *DEGREES[degree], rf"$\ell={degree}$")


def dipoles(components):
    """The components of the dipoles that can be seen at the inclination of the star."""
    return components[(components.l == 1) & (components.share > VISIBLE)]
