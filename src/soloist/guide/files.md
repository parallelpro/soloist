# Files and figures of a run

The conventions of the columns are on the [front page](../README.md#conventions).

Every stage has a folder with its name for the data, and `<stage>_plot/<star>.png` for its figures. `save_plots = false` in the section of a stage
turns them off. All figures are sheets of one kind: the panels on the left, and on the right every result of the stage with its error, always in the same
order. A dash is a value that the star does not have, and flags stand on top in red. The degrees keep their colours and markers in all of them, and an
echelle always has the radial modes at ε.

| figure | shows |
|---|---|
| `lightcurves_plot/<star>.png` | the light curve in shades of quarters or sectors, and its power density spectrum |
| `background_plot/<star>.locate.png` | how regular the spectrum is around every frequency, if the starting νmax was located |
| `background_plot/<star>.png` | the spectrum with every part of the background fit, and the signal over the background around νmax |
| `collapse_plot/<star>.png` | the echelle, its sum over the orders with the fitted ridges, and the posterior of every Δν tried |
| `evolution_plot/<star>.png` | the folded profile that the networks classify |
| `explore_plot/<star>.png` | the echelle with the modes or ridges of the best start, and the scores of all starts |
| `peakbag_plot/<star>.png` | the spectrum with the adopted model, and their ratio |
| `peakbag_plot/<star>.echelle.png` | the spectrum folded by Δν with the modes on top and, for fits with a ΔΠ₁, the stretched periods τ of the dipoles folded by ΔΠ₁. There the modes with m = 0 stand at ε_g and rotation moves m = ±1 to the sides. |
| `extensions_plot/<star>.png` | the echelle with the modes of the final fit, and the gain in score of every effect, alone and beside the others |
| `sampling_plot/<star>.png` | corner plot of the parameters in `corner`: contours around 68% and 95% of the draws, and red lines at the fit |

In the echelles open symbols are detected modes and dots the other modes of the model. The stretched period is the coupling relation of the fit
solved for the period of the gravity mode, τ/ΔΠ₁ = P/ΔΠ₁ − 1/2 − arctan[tan(πp)/q]/π with the acoustic phase p, so it needs no integral over ζ. The modes of other degrees are blanked in it.

| file | content |
|---|---|
| `lightcurves/<star>.lc.parquet` | the processed light curve: `time` in days, `flux` in ppm, `segment` |
| `lightcurves/<star>.psd.parquet` | `freq_uHz`, `psd`: power density in ppm²/μHz on a uniform frequency grid. Normalisation of `soloist.lightcurves.spectrum.fourier`: a sine of amplitude A has the integrated power A². |
| `background/<star>.bg.parquet` | `freq_uHz`, `snr`: the spectrum divided by the fitted background (S/B), `observed_background`: that background (ppm²/μHz) |
| `background/background_fits.csv` | one row per star: νmax, envelope width and height, the Harvey components, white noise, errors, starting values (`numax_start`, `dnu_start`, `start_from`), `flag` |
| `collapse/collapse_fits.csv` | Δν, ε, δν02, δν01 with errors, visibilities `V1`-`V3`, radial amplitude `A_max`, `flag`, and `quality` (in `summary.csv`: `dnu_collapse`, `eps_collapse`, `collapse_flag`, `collapse_quality`) |
| `evolution/evolution_fits.csv` | `state` (RGB, RC, uncertain or empty), `p_rc` (probability of the clump), `days`, `reason` |
| `summary.csv` | one row per star: global parameters, state, main results of the mode fits, `check`. Rebuilt at the end of every inlist run |
| `explore/<star>/` | `trials.csv` (every start with its score after the short fit), `starts.json` (what Level 1 continues from) |
| `peakbag/peakbag_fits.csv` | one row per star: `regime`, `best_model` (name of the adopted [fit](mode-fit.md#the-choice-between-models)), the types of its modes `l0` to `l3`, `selection_status`, shared pattern (`dnu`, `eps`, `d01`, `d02`, `d03`, `dpi`, `eps_g`, `q`), rotation (`split_g`, `split_p`, `incl`), all with errors `e_*`, mode counts, `flag` |
| `peakbag/modes/<star>.modes.csv` | one row per mode: `l`, `n_p`, `n_g`, m = 0 frequency `fc`, `split`, `asym`, `gamma`, `height`, `power`, `amp`, `zeta`, errors, `pattern` (frequency on the shared pattern), `lnK`, `confidence`, `detected`, `flag` |
| `peakbag/lists/<star>.list.csv` | every mode of the pattern, fitted or not: labels, frequency, `zeta`, `confidence`, `status` |
| `peakbag/components/<star>.*` | the m components of every mode |
| `peakbag/covariance/<star>.npz` | `candidate_id` and `cov` (μHz²) of the detected frequencies |
| `peakbag/models/<star>/` | `comparison.csv` (all competing fits), `spectra.npz` (data and model curves), one folder per fit |
| `extensions/extensions_fits.csv` | one row per star: for every effect tested `<effect>_detected`, `_delta_score` and its values, then the `final_*` columns |
| `extensions/modes/<star>.<effect>.modes.csv` | the modes of the fit with a detected effect, and with all of them (`final`). `components/` and `covariance/` likewise |
| `extensions/models/<star>/` | `summary.csv` and one folder per effect, detected or not, and one for the final fit |
| `sampling/sampling_fits.csv` | one row per star: median, `_p16` and `_p84` of every parameter, `n_draws`, `ess` (least effective draws) and `slowest` (of which parameter), `rhat`, `n_diverged`, `flag`. In `summary.csv`: `dnu_sampling`, `dnu_p16_sampling` ... |
| `sampling/parameters/<star>.csv` | one row per parameter: `fit`, `median`, `p16`, `p84`, `rhat`, `ess` |
| `sampling/modes/<star>.modes.csv` | the same quantiles of `fc`, `amp`, `gamma` and `split` of every mode |
| `sampling/samples/<star>.parquet` | the draws of the parameters of the star, with `chain`, `draw` and `lnp`. The fitted shape of the background is left out |
| `sampling/mode_samples/<star>.parquet` | the draws of the modes, columns `<candidate_id>_fc` ..., in the order of `samples` (`save_mode_samples`) |

The columns, units and flags of a table are in the docstring of the module that writes it.
