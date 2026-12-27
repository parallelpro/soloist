# peakbag: the mode fit

One hierarchical model of the whole oscillation spectrum, for every star. The method, its validation and its limits are in the
[guide](../guide/mode-fit.md). This page says where each part of it is.

```python
from soloist.peakbag import fit_star
result = fit_star((frequency, snr), numax=120.0)
```

## The way of a star

1. `regimes` says which types of modes the star can show, from Δν.
2. Level 0, `vision/`: ridges and gravity modes, as starts.
3. `explore`: short fits sort the starts.
4. Level 1, `refine`: full fits. `competition` says which models there are and chooses between them.
5. `detection` gives every mode its evidence, `confidence` decides which are detected, `results` writes the tables.
6. Level 2, `extensions`: further effects, tested on the finished fit.
7. Level 3, `sampling`: draws from the posterior of the final fit.

## Map of the code

**The steps above**

| file | does |
|---|---|
| `stages.py` | the stages `explore`, `peakbag`, `extensions` and `sampling` of a run: reads the spectrum, calls the levels, writes the files |
| `figures.py` | their figures: the starts and their scores, spectrum and model, echelles in Δν and ΔΠ₁, gains of the extensions, corner plot |
| `regimes.py` | which types of modes a star of given Δν can have, and which period spacings are searched |
| [`vision/`](vision/README.md) | Level 0: starting patterns from images of the spectrum |
| `explore.py` | Level 0 of a star and the short fits of its combs (`explore_star`) |
| `refine.py` | Level 1: the full fits, on a second ridge or with other types of modes where needed (`refine_star`) |
| `levels.py` | all levels for one spectrum (`fit_star`) |
| `competition.py` | the competing models, which are all combinations of the types of modes, the margins between them, the choice (`rank`) |
| [`extensions/`](extensions/README.md) | Level 2: core magnetism, glitches, misaligned rotation; `extend` tests each alone, `combine` fits the detected ones together |
| [`sampling/`](sampling/README.md) | Level 3: Hamiltonian Monte Carlo from the final fit, with priors of the user |
| `results.py` | what a fit hands out: `FitResult`, tables, physical values with errors |

**The model**: how shared parameters become a spectrum

| file | does |
|---|---|
| `physics.py` | what a model contains (`ModelSpec`), and the formulas its parts share |
| `coordinates.py` | the fitted coordinates by name, and what one unit of each means |
| `resonances.py` | the few gravity modes of a subgiant, around a regular series |
| `relation.py` | the phases of acoustic and gravity modes and their coupling |
| `roots.py` | the modes: labelled roots of the relation, with their derivatives |
| `model.py` | frequency, power and width of every rotationally split component |
| `priors.py` | the priors of the shared parameters |
| `spectrum.py` | likelihood of the spectrum, its gradient and Fisher information |

**The fit**

| file | does |
|---|---|
| `fitting.py` | one model on one spectrum: built around a seed, started, carried over to another model, tabulated |
| `inference.py` | the maximum, its score and the errors (`optimize`) |
| `marginal.py` | the score that decides between models: evidence with the positions of faint modes averaged out |
| `quadrupoles.py` | starts of mixed quadrupoles: a scan of the phase and coupling of their gravity modes |
| `scatter.py` | integrates over the residuals of the modes, so that their scatter about the shared laws can be fitted |
| `restarts.py` | goes on when a fit stalls, and moves dipoles that sit beside their peak |
| `splitting.py` | other values of the core splitting that explain a dense comb as well |

**The evidence of one mode**

| file | does |
|---|---|
| `predictive.py` | groups overlapping modes, and predicts a window from the rest of the star |
| `local.py` | the likelihood in one window with and without a mode, integrated |
| `detection.py` | from that, the evidence lnK of every mode |
| `confidence.py` | which modes are detected, from lnK and the neighbours (`Cuts`) |

Within the model each file only uses files above it.
Every value in a fit is a coordinate of order one: value = start + step · x, or the same in a logarithm.

## What can be set

The inlist has the choices that a science case can change: evidence for a detection and margins between models (`[peakbag]`),
range of core splittings (`[explore]`), effects to test and the gain that counts as a detection (`[extensions]`), priors and length of the chains (`[sampling]`). Capitalized
constants at the top of a file are numerical choices, tuned together on the validation samples. They are not in the inlist,
because changing one alone invalidates the validation numbers.
