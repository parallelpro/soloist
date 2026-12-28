"""From MAST to a power spectrum: download, cleaning, transform, and removal of instrumental lines.

Workflow: the first stage, lightcurves. Its spectra go to the stage background.
"""
from .curves import lightcurve, lightcurves  # noqa: F401
