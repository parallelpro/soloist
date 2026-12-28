"""The figure of the stage extensions: the modes of the final fit and the gain of every effect.

Workflow: called by stage.py for every star, if save_plots is on. Uses the page layout of soloist.sheet.
"""
import numpy as np

from ..modes.figures import PATTERN, draw_modes, draw_scores
from ..sheet import INK, sheet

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
        draw_modes(top, row, result, best.components)
        draw_scores(bottom, alone, [name.replace("_", " ") for name in fitted], np.array([tested[name]["detected"] for name in fitted], bool),
                ("detected", "not detected"), together)
        bottom.plot(together, line, "|", color=INK, ms=9, mew=1.5, label="beside the others")
        bottom.vlines(needed, line - 0.5, line + 0.5, color=INK, ls="--", lw=0.8, label="needed")
        bottom.set_xscale("symlog", linthresh=10)
        bottom.set(xlim=(min(-10, *alone, 0) * 1.2, 20 * max([1, *needed, *alone])), xlabel="Gain in score")
