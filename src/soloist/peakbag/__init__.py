"""Level 1: full fits of all modes of a star, and the choice between the models.

Workflow: the stage peakbag, after explore. It takes S/B and the saved starts. The main products are a table of modes and the
shared parameters of the star, which go to summary.csv. The model and the tools of the fit are in soloist.modes.

Validation. A published mode counts as found if a detected one lies within 0.01 Δν (l = 1) or 0.02 Δν of it. The comparison is
with a separate two-step fit, which identifies the modes first and then fits them one by one.

- 272 Kepler giants with published modes of l = 0-2: 8270 of 9558 found, in 2.2 s per star. The two-step fit finds 8065 in
  12.1 s. The two are about equal on the branch and in the clump. Most of the gain is in 8 stars whose mixed modes the
  two-step fit misses.
- 99 Kepler main-sequence stars and subgiants: 1620 of 2256 modes of the LEGACY sample, and 957 of 1052 of a list of checked
  modes, in 9.4 s per star. The two-step fit finds 1414 and 889 in 16.9 s. Five stars that it declines give 112 of the first
  gain. With forests (explore/forests.py) that have not seen the star, 4 and 5 fewer are found.
- 120 random Kepler giants with a reliable period spacing from the two-step fit: ΔΠ1 within 2% of it in 113. 52 random TESS
  giants: 45.
- The effects of soloist.extensions have their own numbers there.

Known limits. The margins by which a mixed model must win were set on these samples. Isolated mixed quadrupoles are not
modelled. In hot main-sequence stars with wide modes the l = 0 and l = 1 ridges can be exchanged (flag inconclusive when the
two are close). The scores are approximations on one starting chart, not calibrated odds.
"""
