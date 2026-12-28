"""The figure of the stage explore: the best start and the scores of all.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..modes.figures import PATTERN, draw_scores
from ..sheet import DEGREES, echelle, mark, sheet

EXPLORE = PATTERN | {
    "Search": {"regime": "regime", r"$\nu_{\rm max}$ ($\mu$Hz)": "numax", "starts tried": "n_trials",
               "kept for the full fits": "n_retained"},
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
        draw_scores(bottom, lost.fillna(1), [name if x == x else f"{name}, not compared" for name, x in zip(trials.name, lost)],
                trials.retained.to_numpy(bool), ("kept", "dropped"))
        bottom.set(xscale="log", xlim=(0.8, 20 * lost.max() if lost.any() else 20), xlabel="1 + score behind the best start")
