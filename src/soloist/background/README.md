# background: granulation, white noise and νmax

The second stage. It gives νmax, height and width of the oscillation envelope, and the spectrum divided by the background (S/B), on
which all later stages work.

| file | does | start reading at |
|---|---|---|
| `stage.py` | the stage: reads the spectrum and the starting νmax of every star, writes S/B, sets the flags | `run` |
| `fit.py` | the fit of one spectrum, its priors and presets | `fit_background` |
| `granulation.py` | the model of the background, with its derivatives | `signal` |
| `leakage.py` | what the gaps of a light curve move from low frequencies to high ones, and the effect of a high-pass filter | `Leakage` |
| `locate.py` | a starting νmax and Δν from the regular spacing of the modes, if `numax_start = "locate"` | `locate` |
| `figures.py` | the figures of the fit and of the search for a start | `background`, `located` |

The optimizer is [`likelihood.py`](../likelihood.py) in the folder above, which `collapse` uses too.
