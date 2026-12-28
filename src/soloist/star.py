"""Fit one spectrum from Python: Levels 0 and 1, and Level 2 on request.

Workflow: the shortcut without inlist and run folder. It calls the same functions as the stages explore, peakbag and
extensions.
"""
from .explore.explore import explore_star
from .extensions import combine, extend
from .modes.evidence.confidence import Cuts
from .modes.fit.competition import Margins
from .peakbag.refine import refine_star


def fit_star(spectrum, *, numax, star="target", extensions=(), cuts=Cuts(), margins=Margins(), level=None, nyquist=None, **options):
    """Fit the modes of one spectrum, given as (frequency in μHz, S/B). Returns a FitResult.

    extensions lists the effects of Level 2 to test, as names or objects (see extensions.extend). cuts, margins, level and
    nyquist are those of refine.refine_star, further options those of explore.explore_star.
    """
    found = explore_star(spectrum, numax=numax, star=star, **options)
    result = refine_star(spectrum, found, cuts=cuts, margins=margins, level=level, nyquist=nyquist)
    if extensions:
        combine(result, extend(result, extensions))
    return result
