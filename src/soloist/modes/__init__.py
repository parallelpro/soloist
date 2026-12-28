"""The model of the oscillation spectrum, shared by the four stages of the mode fit.

Workflow: used by explore, peakbag, extensions and sampling. One hierarchical model holds for every star: all modes follow shared
laws, which are the radial ridge and the small separations, the coupling of acoustic and gravity modes, rotation, powers,
linewidths and background. Every mode keeps its own frequency, power and width around these laws, with a scatter that is fitted
too. Δν decides which models can apply, and the likelihood of the full fits chooses between them. Frequencies are in μHz.

    model/      how the shared parameters become a spectrum
    evidence/   which modes the spectrum shows
    results.py  what a fit hands out
    fit/        how a model is fitted to a spectrum, scored and compared with others

Each uses only those above it.
"""
