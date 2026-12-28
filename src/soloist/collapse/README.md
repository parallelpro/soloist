# collapse: Δν from the folded spectrum

The third stage: Δν, ε, δν₀₂, δν₀₁, radial amplitude and visibilities, from the spectrum folded by Δν, without a fit of single modes. The
mode fit takes nothing from it, so it is an independent check of its result (see `check` in `summary.csv`).

| file | does | start reading at |
|---|---|---|
| `stage.py` | the stage: which range of Δν is scanned for each star, and with which preset | `run` |
| `ridges.py` | the fit of one star, its priors and flags | `fit_ridges` |
| `folded.py` | the spectrum folded by Δν, and the ridges in it with their derivatives | `ridges` |
| `amplitudes.py` | visibilities and the amplitude of the radial modes | `visibilities` |
| `figures.py` | the figure of the stage | `collapse` |
