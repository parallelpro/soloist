# fit: from a spectrum to the best model

| file | does |
|---|---|
| `scatter.py` | integrates over the residuals of the modes, so that their scatter about the shared laws can be fitted |
| `inference.py` | the maximum, its score and the errors (`optimize`) |
| `marginal.py` | the score that decides between models: evidence with the positions of faint modes averaged out |
| `competition.py` | the competing models, which are all combinations of the types of modes, the margins between them, the choice (`rank`) |
| `fitting.py` | one model on one spectrum: built around a seed, started, carried over to another model, tabulated |
| `splitting.py` | other core splittings that a fit can be mistaken for, and starts there |
