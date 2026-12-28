# sampling: Level 3

The full posterior of the final fit of a star, by Hamiltonian Monte Carlo. When to use it and what comes out:
[guide](../guide/sampling.md).

```python
from soloist.sampling import Density, sample
found = sample(result.best, {"incl": Density("isotropic")}, min_ess=400)   # result of fit_star
found.parameters     # fit, median, 68% interval, R-hat and effective draws of every parameter of the star
found.draws          # the draws
```

| file | does | start reading at |
|---|---|---|
| `stage.py` | the stage: which stars are sampled, and what is kept | `run` |
| `sample.py` | runs the chains until they agree and are long enough, and makes the tables | `sample` |
| `detected.py` | the model that is sampled: that of the fit without its undetected modes, and its maximum | `detected_only` |
| `posterior.py` | the density in the coordinates of the fit, and what a draw says about the star and its modes | `Posterior` |
| `priors.py` | priors on physical parameters in place of those of the fit, with the Jacobian | `PhysicalPrior`, `PARAMETERS` |
| `chains.py` | several chains that learn their step and metric together | `Chains` |
| `nuts.py` | the No-U-Turn sampler for a density with a unit metric. It knows nothing of stars | `transition` |
| `diagnostics.py` | R-hat and the effective number of draws | `diagnose` |
| `figures.py` | the corner plot | `corner` |

**One draw.** The density is the likelihood of the spectrum with the priors, in all coordinates of the model at once: the shared parameters,
the residuals of the detected modes and their scatter. Its gradient is that of the fit. The inverse root of the information matrix of the fit makes the
density nearly a unit Gaussian. A residual is in units of the scatter of its kind, so for a well measured mode it would have to follow every change of
that scatter; the sampler takes it in the unit of the fit instead, by the share that the data have in it. The modes come first in it, so that the shared parameters are a small block at its end, of which the warm-up learns
the full covariance from a few hundred draws. For the modes it only learns the variances.

**What it does not do.** It keeps the physics that Level 1 or 2 has chosen, the mode labels and the list of detected modes: another ridge, another period spacing or another
number of gravity modes is not part of the posterior.
