"""The stage extensions: Level 2, the effects that the inlist switches on.

Workflow: after peakbag. It reopens the adopted fit of every star, tests each effect alone and fits the detected ones together.
The final fit goes to summary.csv and to the stage sampling.
"""
from .. import batch
from ..config import after_fit, surface_rotation
from ..modes.files import fitted, publish
from ..modes.results import save_effects
from . import BuoyancyGlitch, ConvectionGlitch, CoreEnvMisalignment, HeliumGlitch, MagneticSplitting, columns, combine, extend, figures, surface_rates
from .store import reopen_star


def run(cfg, folder, targets):
    """Stage extensions: the effects of Level 2 that the inlist switches on."""
    background, rates = folder.table("background"), surface_rates(surface_rotation(cfg))
    jobs = [dict(fit=_fit, star=s, folder=folder, nyquist=background.nyquist[s], effects=_effects(after_fit(cfg), rates.get(s, ())))
            for s in targets]
    folder.write("extensions", batch.run(fitted, jobs, cfg.project.workers))


def _effects(on, rate):
    """The effects to test in a star: those switched on in the inlist, with the surface rotation of the star if known."""
    effects = []
    for name, opt in on.items():
        gain = opt.detection_gain
        if name == "magnetic_splitting":
            effects.append(MagneticSplitting(gain))
        elif name == "acoustic_glitch":
            if opt.zones != "convection":
                effects.append(HeliumGlitch(gain, opt.helium_depths))
            if opt.zones != "helium":
                effects.append(ConvectionGlitch(gain, opt.convection_depths))
        elif name == "buoyancy_glitch":
            effects.append(BuoyancyGlitch(gain, opt.locations))
        elif name == "core_env_misalignment":
            effects.append(CoreEnvMisalignment(gain, rate))
    return effects


def _fit(star, folder, nyquist, effects):
    """Stage extensions for one star: every effect alone, then all detected ones together."""
    result = reopen_star(star, folder, nyquist)
    found = extend(result, effects)
    detected = [name for name, e in found.items() if e.row["detected"]]
    found["final"] = combine(result, found)
    out = folder.new("extensions")
    save_effects(found, out / "models" / star, result.cuts)
    if path := folder.plot("extensions", star):
        figures.gains(path, star, result)
    for name in (*detected, "final"):
        if found[name].candidate is not None:
            publish(out, f"{star}.{name}", found[name].candidate)
    return columns(found), f"{', '.join(detected) or 'nothing'} detected"
