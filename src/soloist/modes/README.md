# modes: the model of the oscillation spectrum

What the four stages of the mode fit share. [`explore`](../explore/README.md), [`peakbag`](../peakbag/README.md),
[`extensions`](../extensions/README.md) and [`sampling`](../sampling/README.md) decide what is fitted. This folder knows how.

| where | question | main entry |
|---|---|---|
| [`model/`](model/README.md) | Which spectrum follows from the parameters of a star? | `StellarModel` |
| [`evidence/`](evidence/README.md) | Which modes does the spectrum show? | `detection`, `Cuts` |
| `results.py` | What does a fit hand out? Tables of modes and parameters, physical values with errors | `FitResult` |
| [`fit/`](fit/README.md) | Which parameters fit best, and which model? | `optimize`, `rank` |

Each uses only those above it. Two files serve the stages:

| file | does |
|---|---|
| `files.py` | reads the spectrum of a star for a fit, and puts the finished files of a star in place |
| `figures.py` | what the figures of these stages have in common: spectrum with model, scores of the starts |

Every value in a fit is a coordinate of order one: value = start + step · x, or the same in a logarithm.

## What can be set

The inlist has the choices that a science case can change: types of modes (`[modes]`), evidence for a detection and margins between models (`[peakbag]`),
range of core splittings (`[explore]`), effects to test and the gain that counts as a detection (`[extensions]`), priors and length of the chains
(`[sampling]`). Capitalized constants at the top of a file are numerical choices, tuned together on the validation samples. They are not in the inlist,
because changing one alone invalidates the validation numbers.
