"""Quick-look echelle diagram for one star of the project's star list (overview.txt).

Usage (from anywhere):
    python -m soloist.echelle KIC2017541            # show interactively
    python -m soloist.echelle KIC2017541 -o out.png # save to file

Or from Python / a notebook:
    from soloist.echelle import examine_echelle
    fig, ax = examine_echelle("KIC2017541")
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .project import load_star
from .stretching import frequency_echelle

def examine_echelle(star, n_dnu=4, dnu=None, numax=None, smooth=None, ax=None):
    """Plot a replicated echelle (top) and collapsed echelle (bottom).

    Parameters
    ----------
    star : str
        Star name as in overview.txt, e.g. 'KIC2017541'.
    n_dnu : float
        Plot numax +/- n_dnu * dnu. Default 4.
    dnu, numax : float, optional
        Override the values from overview.txt.
    smooth : float, optional
        Boxcar width in muHz applied to the power spectrum before folding.
    ax : array of 2 Axes, optional
        Axes to draw into. A new figure is created if not given.

    Returns
    -------
    fig, ax
    """
    nu, ps, numax0, dnu0 = load_star(star)
    numax = numax0 if numax is None else numax
    dnu = dnu0 if dnu is None else dnu

    if smooth is not None:
        width = max(int(round(smooth / np.median(np.diff(nu)))), 1)
        ps = np.convolve(ps, np.ones(width) / width, mode="same")

    fmin, fmax = numax - n_dnu * dnu, numax + n_dnu * dnu
    z, ext = frequency_echelle(nu, ps, dnu, fmin=fmin, fmax=fmax, echelle_type="replicated")
    x = np.linspace(0, 2 * dnu, z.shape[1], endpoint=False)
    collapsed = np.sum(z, axis=0)

    if ax is None:
        fig, ax = plt.subplots(
            2, 1, figsize=(8, 8), sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        )
    else:
        fig = ax[0].figure

    ax[0].imshow(z, extent=ext, aspect="auto", interpolation="nearest", cmap="gray_r")
    ax[0].axhline(numax, color="C3", ls="--", lw=1, alpha=0.7)
    ax[0].axvline(dnu, color="C0", ls=":", lw=1, alpha=0.7)
    ax[0].set_ylabel("ν [μHz]")
    ax[0].set_title(f"{star}:  νmax = {numax:.3f} μHz,  Δν = {dnu:.3f} μHz")

    ax[1].plot(x, collapsed, lw=1.5, color="k")
    ax[1].axvline(dnu, color="C0", ls=":", lw=1, alpha=0.7)
    ax[1].set_xlim(0, 2 * dnu)
    ax[1].set_xlabel("ν mod Δν [μHz]")
    ax[1].set_ylabel("Collapsed power")

    return fig, ax


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("star", help="star name, e.g. KIC2017541")
    p.add_argument("-n", "--n-dnu", type=float, default=4, help="half-range in units of Δν (default 4)")
    p.add_argument("--dnu", type=float, default=None, help="override Δν [μHz]")
    p.add_argument("--numax", type=float, default=None, help="override νmax [μHz]")
    p.add_argument("--smooth", type=float, default=None, help="boxcar smoothing width [μHz]")
    p.add_argument("-o", "--output", default=None, help="save figure to this path instead of showing")
    args = p.parse_args()

    fig, _ = examine_echelle(args.star, n_dnu=args.n_dnu, dnu=args.dnu, numax=args.numax, smooth=args.smooth)
    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
        print(f"saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
