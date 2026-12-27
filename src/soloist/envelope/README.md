# envelope: the global parameters

What can be read off the oscillation envelope as a whole, without a fit of single modes. The stages of a run, in this order, and a function that the first one can call:

| file | stage | gives | start reading at |
|---|---|---|---|
| `background.py` | `background` | granulation background, νmax, height and width of the envelope, and the spectrum divided by the background | `fit_background` |
| `granulation.py` | | the model of the background, with its derivatives | `signal` |
| `leakage.py` | | what the gaps of a light curve move from low frequencies to high ones, and the effect of a high-pass filter | `Leakage` |
| `likelihood.py` | | the optimizer of these fits: many starts at once, by Fisher scoring | `maximize` |
| `collapse.py` | `collapse` | Δν, ε, δν₀₂, δν₀₁, radial amplitude and visibilities, from the spectrum folded by Δν | `fit_ridges` |
| `folded.py` | | the spectrum folded by Δν, and the ridges in it with their derivatives | `ridges` |
| `amplitudes.py` | | visibilities and the amplitude of the radial modes | `visibilities` |
| `evolution.py` | `evolution` | red-giant branch or clump, from the shape of the same folded spectrum | `classify_star` |
| `locate.py` | in `background`, if `numax_start = "locate"` | a starting νmax and Δν from the regular spacing of the modes. Also the scaling relation Δν(νmax) that the other modules use | `locate`, `dnu_scaling` |
| `figures.py` | | the figures of these stages | `background`, `collapse` |
| `evolution.npz` | | weights of the networks of `evolution.py` | |

The mode fit takes νmax and the divided spectrum from `background`. It takes nothing from `collapse` and `evolution`, so
these remain an independent check of its result (see `check` in `summary.csv`).
