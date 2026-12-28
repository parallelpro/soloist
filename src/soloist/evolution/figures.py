"""The figure of the stage evolution: the folded spectrum that the networks see.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..sheet import DEGREES, INK, RATIO, sheet

EVOLUTION = {
    "State": {"state": "state", "P(clump)": "p_rc", "before calibration": "p_rc_raw", "spread of the networks": "p_rc_std", "reason": "reason"},
    "Input": {r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", r"$\Delta\nu$ of collapse ($\mu$Hz)": "dnu", "length of the data (d)": "days", "weights": "weights"},
}


def evolution(path, row, folded, eps):
    """The folded spectrum that the networks see, and the state."""
    left, n = eps - 0.25, len(folded)
    first = int(np.floor(left * n))
    with sheet(path, "Red-giant branch or clump", row, EVOLUTION, (2.8,)) as (ax,):
        ax.stairs(folded[np.arange(first, first + n + 1) % n], np.arange(first, first + n + 2) / n, color=INK)
        ax.axvline(eps, color=DEGREES[0][1], ls=":", label=r"$\ell=0$")
        ax.set(xlim=(left, left + 1), ylim=(0, 1.05), xlabel=r"$\nu/\Delta\nu$ $-$ order", ylabel=RATIO + ", relative")
