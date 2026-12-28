# peakbag: Level 1, the fit of all modes

Full fits of the starts that `explore` kept, the choice between the models, and the table of modes. The method, its validation and its limits
are in the [guide](../guide/mode-fit.md).

| file | does | start reading at |
|---|---|---|
| `stage.py` | the stage: reads S/B and the starts, writes the tables of every star | `run` |
| `refine.py` | the fits of one star: every start, a second ridge or other types of modes where needed, other core splittings | `refine_star` |
| `restarts.py` | a full fit: goes on when it stalls, and moves dipoles that sit beside their peak | `settle` |
| `quadrupoles.py` | starts of mixed quadrupoles: a scan of the phase and coupling of their gravity modes | |
| `figures.py` | the figures: spectrum and model, echelles in Δν and ΔΠ₁ | `fit`, `echelles` |

The model, the optimizer, the score that chooses and the evidence of a mode serve all four stages of the mode fit. They are in
[`modes/`](../modes/README.md).

## The way of a star

1. `explore` finds starts and sorts them with short fits.
2. `refine.py` fits each of them fully. `modes/fit/competition.py` says which models there are and chooses between them.
3. `modes/evidence/` decides which modes are detected, and `modes/results.py` writes the tables.
4. [`extensions`](../extensions/README.md) and [`sampling`](../sampling/README.md) go on from this fit.

`from soloist import fit_star` does all this for one spectrum, without files.
