"""The mode fit: one model of the whole oscillation spectrum, for every star.

Workflow: the stages explore, peakbag, extensions and sampling, after background. The input is S/B (spectrum / background)
and νmax. The main products are a table of modes and the shared parameters of the star, which go to summary.csv.

    from soloist.peakbag import fit_star
    result = fit_star((frequency, snr), numax=120.0, extensions=("helium_glitch",))
    result.modes                 # one row per mode
    result.best.row              # pattern, rotation and shared laws
    result.extensions["helium_glitch"].row
    result.final.row             # the fit with all detected effects
    sampling.sample(result.best) # its full posterior

Frequencies are in μHz. All modes of a star follow shared laws: the radial ridge and the small separations, the coupling of
acoustic and gravity modes, rotation, powers, linewidths and background. Every mode keeps its own frequency, power and width
around these laws, with a scatter that is fitted too. Δν decides which models can apply (regimes.py, competition.py), and the
likelihood of the full fits chooses between them.

README.md in this folder is a map of the modules.

Validation. A published mode counts as found if a detected one lies within 0.01 Δν (l = 1) or 0.02 Δν of it. The comparison is
with a separate two-step fit, which identifies the modes first and then fits them one by one.

- 272 Kepler giants with published modes of l = 0-2: 8270 of 9558 found, in 2.2 s per star. The two-step fit finds 8065 in
  12.1 s. The two are about equal on the branch and in the clump. Most of the gain is in 8 stars whose mixed modes the
  two-step fit misses.
- 99 Kepler main-sequence stars and subgiants: 1620 of 2256 modes of the LEGACY sample, and 957 of 1052 of a list of checked
  modes, in 9.4 s per star. The two-step fit finds 1414 and 889 in 16.9 s. Five stars that it declines give 112 of the first
  gain. With forests (vision/forests.py) that have not seen the star, 4 and 5 fewer are found.
- 120 random Kepler giants with a reliable period spacing from the two-step fit: ΔΠ1 within 2% of it in 113. 52 random TESS
  giants: 45.
- The effects of soloist.peakbag.extensions have their own numbers there.

Known limits. The margins by which a mixed model must win were set on these samples. Isolated mixed quadrupoles are not
modelled. In hot main-sequence stars with wide modes the l = 0 and l = 1 ridges can be exchanged (flag inconclusive when the
two are close). The scores are approximations on one starting chart, not calibrated odds.
"""

from .explore import Exploration, explore_star  # noqa: F401
from .levels import fit_star
from .refine import refine_star  # noqa: F401
from .results import FitResult  # noqa: F401
