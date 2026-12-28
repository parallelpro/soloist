"""The usual Δν and ε of a star: relations between global parameters that several stages start from.

Workflow: no stage. background, collapse, explore and summary use them as a first guess or to notice odd values.
"""
import numpy as np


def dnu_scaling(numax):
    """The usual Δν (μHz) for a νmax (μHz), from the scaling relation."""
    return 0.263 * numax ** 0.772


def usual_eps(dnu):
    """The usual ε of a star with this Δν (μHz)."""
    return np.where(dnu > 25, 1.28, 0.61 + 0.625 * np.log10(dnu))
