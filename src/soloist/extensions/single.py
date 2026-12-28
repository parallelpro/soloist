"""Test every effect by itself.

Workflow: the first step of the stage extensions. combined.py then fits the detected ones together.
"""

import numpy as np

from ..modes.fit.fitting import candidate
from .acoustic_glitch import ConvectionGlitch, HeliumGlitch
from .buoyancy_glitch import BuoyancyGlitch
from .core_env_misalignment import CoreEnvMisalignment
from .effect import Extension
from .magnetic_splitting import MagneticSplitting

EFFECTS = {kind.name: kind for kind in (MagneticSplitting, HeliumGlitch, ConvectionGlitch, BuoyancyGlitch, CoreEnvMisalignment)}


def extend(result, effects=tuple(EFFECTS)):
    """Test each effect on the adopted fit of a FitResult. Returns {name: Extension}, and also attaches it to the result.

    An effect is given by its name, or as an object of its class with other settings than the default ones.
    """
    if unknown := {e for e in effects if isinstance(e, str)} - EFFECTS.keys():
        raise ValueError(f"unknown extensions: {sorted(unknown)}")
    found = {}
    for effect in (EFFECTS[e]() if isinstance(e, str) else e for e in effects):
        try:
            e = effect.test(result)
            e.row["detected"] = effect.detected(e.row)
            _judge_modes(e, result.cuts)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            e = Extension(effect.row(error=str(exc)), effect=effect)
        found[effect.name] = e
    result.extensions = found
    return found


def _judge_modes(e, cuts):
    """Give the modes of a detected effect the same evidence as those of the regular fit."""
    if e.row["detected"] and e.candidate.evidence is None:
        row = e.candidate.row
        e.candidate = candidate(*e.candidate.solver, cuts)
        e.candidate.row = row | e.candidate.row
