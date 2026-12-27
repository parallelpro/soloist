"""Level 0: starting patterns for the fits, read from images of the spectrum.

Workflow: the first half of the stage explore. explore.py calls starts.starts with the window of S/B around νmax. The starts go to
the short fits of explore.py and the full fits of refine.py.

No single frequency is measured here. Every search looks for whole patterns: ridges in the echelle image, and regular or slightly
irregular series of gravity modes in the light between them. The results are global parameters and, in stars with few gravity
modes, the period of each. The scores only rank the starts and never enter the likelihood of the fits.
"""
