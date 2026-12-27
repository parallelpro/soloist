# soloist

Asteroseismology of solar-like oscillators, one star at a time and in batches. From a light curve or a power spectrum of a
main-sequence star, a subgiant or a red giant it measures

- νmax, Δν, ε and the granulation background,
- whether a giant is on the red-giant branch or in the clump,
- the frequency, amplitude and linewidth of every mode, with its degree and a test of its detection,
- the period spacing ΔΠ₁, the coupling, the rotation of the core and of the outer layers, and the inclination.

> **Status: initial release (version 0.2.0).** The package is under active development and will change
> frequently: inlist settings, function signatures, column names and defaults may all change from one
> version to the next, without a deprecation period. If your results depend on it, note the version you ran,
> and read the docstring of a module again after an update.

## Install

Python 3.10 or later, on Linux or macOS. In the folder with `pyproject.toml`:

```bash
pip install -e ".[lc]"
```

This brings numpy, scipy, pandas, pyarrow and matplotlib, and with `[lc]` astropy and requests, which download light curves. Everything runs on the CPU.

## A first star

In an empty folder:

```bash
soloist init --preset kepler-rg                                  # writes inlist.toml, the settings of the run
printf 'star,numax_start\nKIC8142438,97\n' > targets.csv         # the stars, with a rough νmax in μHz
soloist check                                                    # is everything there?
soloist                                                          # runs it
```

It downloads the light curve, which is kept for later runs, and fits the star in a few seconds. The last line says what came out:

```
.../results/summary.csv: 1 star, 1 good, 0 doubtful, 0 bad
```

## Reading the result

Look at `results/peakbag_plot/KIC8142438.echelle.png` first: the modes of the fit should lie on the ridges of the spectrum. Then open two tables.

**`results/summary.csv`** has one row per star. The columns to start with, and errors in the columns `e_...`:

| column | meaning |
|---|---|
| `quality`, `quality_reason` | `good`, `doubtful` or `bad`, and why. **Read these first**: a `bad` star may have a wrong Δν and wrong degrees |
| `numax`, `dnu`, `eps` | νmax and Δν in μHz, ε |
| `state` | `RGB`, `RC` (clump) or `uncertain` |
| `dpi`, `q` | ΔΠ₁ in s and the coupling of the mixed modes. `dpi` is empty where it is not measured |
| `split_g`, `split_p`, `incl` | rotational splittings of gravity and acoustic modes in μHz ([conventions](#conventions)), inclination in degrees |
| `n_detected` | number of detected modes |

**`results/peakbag/modes/<star>.modes.csv`** has one row per mode of the model, also those that are too faint to be seen. **Keep the rows with `detected`.**
`l` is the degree, `fc` the frequency in μHz, `amp` the amplitude in ppm, `gamma` the linewidth in μHz.

```python
import pandas as pd
modes = pd.read_csv("results/peakbag/modes/KIC8142438.modes.csv")
print(modes[modes.detected][["l", "fc", "e_fc", "amp", "gamma"]])
```

All other files and figures are in [files](src/soloist/guide/files.md), and the meaning of `quality` in [quality](src/soloist/guide/quality.md).

## Your own stars

Choose the preset that fits the data, and list the stars in `targets.csv`.

| data | `soloist init --preset` | columns of `targets.csv` |
|---|---|---|
| red giants, Kepler long cadence | `kepler-rg` | `star`, `numax_start` |
| main-sequence stars and subgiants, Kepler short cadence | `kepler-sc` | `star`, `teff`. νmax is found in the spectrum, but give `numax_start` for faint stars |
| red giants, TESS | `tess-rg` | `star`, `numax_start` |

`star` is a name like `KIC8142438` or `TIC377306672`, `numax_start` a value within 20%, for example from a scaling relation. Giants and dwarfs need separate inlists.

To start from power spectra that you have already, put them into a folder as `<star>.psd.parquet`, with the columns `freq_uHz`, on a uniform grid, and `psd` in ppm²/μHz, and change in the inlist

```toml
[project]
spectra_dir = "spectra"

[pipeline]
lightcurves = false
```

What people change next:

| to | set |
|---|---|
| fit several stars at once | `workers` in `[project]` |
| go on after a stop, or after a change of settings | `soloist resume` instead of `soloist`. It repeats only what the change affects |
| choose the types of modes of a degree, add l = 3 | [`[modes]`](src/soloist/guide/mode-fit.md#types-of-modes) |
| have a purer or a more complete list of modes | `lnk_threshold` in [`[peakbag]`](src/soloist/guide/mode-fit.md) |
| test for glitches or a magnetic field in the core | [`[extensions]`](src/soloist/guide/extensions.md) |
| get posteriors and corner plots | [`[sampling]`](src/soloist/guide/sampling.md) |

`soloist init` writes only the basic settings. All of them, with their defaults, are in [`defaults.toml`](src/soloist/defaults.toml).

## From Python

The fits take plain arrays, so any spectrum can be passed to them:

```python
from soloist import simulate
from soloist.peakbag import fit_star

nu, snr, modes, _ = simulate.giant(seed=1, rot=0.3, incl=60.0)   # S/B spectrum of a red giant with known modes
star = fit_star((nu, snr), numax=93.65).best.row
print(star["dpi"], star["q"], star["split_g"], star["incl"])     # 80.0 s, 0.14, 0.30 μHz, 58°
```

| function | input | returns |
|---|---|---|
| `data.lightcurves.lightcurve(target)` | `"KIC 10972873"`, `"TIC261136679"` | DataFrame `time`, `flux` (ppm), `flux_err`, `segment` |
| `data.spectrum.power_spectrum(lc)` | that DataFrame | ν (μHz), power density (ppm²/μHz) |
| `envelope.locate.locate(nu, psd)` | power spectrum | dict with `numax`, `dnu`, `snr`, `flag` |
| `envelope.background.fit_background(nu, psd, nyquist, numax_start)` | power spectrum | `Fit`: `theta` (as logarithms; `granulation.physical`), `error`, `nll`, `parts(nu)` |
| `envelope.collapse.fit_ridges(nu, snr, numax, dnu)` | S/B spectrum | `Ridges`: `row` with Δν, ε, δν02, δν01, visibilities, flags |
| `envelope.evolution.classifier("kepler").classify(evolution.profile(nu, snr, numax, dnu), dnu)` | S/B spectrum | state, P(clump), mean and spread of the networks |
| `peakbag.fit_star((nu, snr), numax=, extensions=())` | S/B spectrum | `FitResult`: `modes`, `best.row`, `model_comparison`, `extensions` |
| `simulate.giant`, `simulate.subgiant` | parameters | S/B spectra with known modes |

A whole run is `soloist.pipeline.run("inlist.toml")`. There is no stable API yet: read the docstring of a function before relying on its arguments.

## The guide

| page | |
|---|---|
| [Running from an inlist](src/soloist/guide/inlist.md) | target table, starting values, local data, sharing settings, `resume`, reproducing a run |
| [The mode fit](src/soloist/guide/mode-fit.md) | what is fitted, the types of modes, the choice between models, when a mode is detected |
| [Extensions](src/soloist/guide/extensions.md) | glitches, core magnetic fields, misaligned rotation |
| [Sampling](src/soloist/guide/sampling.md) | posteriors, priors, when chains do not converge |
| [Quality](src/soloist/guide/quality.md) | two values of Δν, the evolutionary state, what `good` means and how often it is right |
| [Validation and known limits](src/soloist/guide/validation.md) | comparisons with published values, simulations, and what does not work |
| [Files and figures](src/soloist/guide/files.md) | everything that a run writes |

## The stages of a run

| stage | module | does | writes |
|---|---|---|---|
| `lightcurves` | `soloist.data.lightcurves` | light curves from MAST (Kepler, TESS) and their power spectra | `lightcurves/` |
| `background` | `soloist.envelope.background` | granulation background, νmax, envelope width; the spectrum divided by the background (S/B). Starts from a given νmax, or finds it from the spacing of the modes | `background/` |
| `collapse` | `soloist.envelope.collapse` | global parameters from the collapsed echelle: Δν, ε, δν₀₂, δν₀₁, radial amplitude, visibilities | `collapse/` |
| `evolution` | `soloist.envelope.evolution` | red-giant branch or clump, from the shape of the same collapsed echelle | `evolution/` |
| `explore` | `soloist.peakbag` | Level 0: the radial ridge, starting patterns for the mixed modes, short fits that sort them | `explore/` |
| `peakbag` | `soloist.peakbag` | Level 1: full hierarchical fits of the remaining models, the choice between them, every mode with a detection test, rotation | `peakbag/` |
| `extensions` | `soloist.peakbag.extensions` | Level 2, runs if one of its effects is switched on: magnetic shifts, glitches and misaligned rotation, tested on the finished fit, then fitted together | `extensions/` |
| `sampling` | `soloist.peakbag.sampling` | Level 3, off by default: the full posterior of the final fit by Hamiltonian Monte Carlo, with priors of your choice and a corner plot. Minutes per star | `sampling/` |

All modes of a star follow shared laws (ridge, small separations, coupling, rotation, powers, linewidths), and each
keeps its own frequency, power and width around them.

## Conventions

- Frequencies in μHz, periods in s, power density in ppm²/μHz, splittings in μHz, inclinations in degrees.
- `eps_g`: pure g modes at periods ΔΠ1 (n_g + ε_g). This is the ε_g of Mosser et al. plus 1/2.
- `d01` in the tables of the mode fit: offset of the l=1 p modes from the midpoint between radial modes, in units of Δν,
  positive towards higher frequency. `soloist.envelope.collapse` gives δν01 in μHz with the opposite sign.
- `split_g`: the splitting of a pure l=1 gravity mode, half the rotation rate of the core (Ω_core / 4π). `split_p`: the
  splitting of a pure acoustic mode, the rate of the outer layers (Ω / 2π). An l=1 multiplet of mixing fraction ζ is split
  by ζ `split_g` + (1 − ζ) `split_p`. *Envelope* always means that of the oscillation power.
- `zeta`: 0 for a pure p mode, 1 for a pure g mode.
- `detected` follows the rules of [the mode fit](src/soloist/guide/mode-fit.md#detected-modes).
- Errors `e_*` are formal (curvature of the likelihood at the optimum) unless a docstring says otherwise. [Sampling](src/soloist/guide/sampling.md) gives quantiles. They do
  not include the chance of a wrong identification or of an alias of ΔΠ1: that is what the likelihood margins
  and the flags are for.

## Things to know

- Developed and tested mostly on Kepler: long-cadence red giants and short-cadence main-sequence stars and
  subgiants. TESS light curves can be downloaded and fitted (the background fit has options for the spectral
  window and for high-pass filtered light curves), with less testing behind them.
- The power spectrum of a four-year short-cadence light curve needs about 3 GB of memory.
- Giants and dwarfs need separate inlists: `background.preset` holds for a whole run.
- Versions of astropy compute slightly different power spectra (0.06% in the median between 6.1 and 8.0). In a red giant this moved Δν by
  0.3 of its error. `run_info.json` records the versions of a run.
- On a Mac with NumPy 2.2 (the last one for Python 3.10) the fits can print `RuntimeWarning: ... encountered in matmul`. The results are the same
  as without the warnings. A newer Python and NumPy do not print them.
- Clump stars are harder than red-giant-branch stars: ΔΠ1 can land on an alias with one mixed mode more or
  fewer per radial order, and their rotation is not reliable.
- Mixed quadrupoles, octupoles, magnetic fields and glitches are experimental: see the [known limits](src/soloist/guide/validation.md#known-limits).

## Map of the code

Each folder has a README with a map of its files.

| where | what |
|---|---|
| [`data/`](src/soloist/data/README.md) | light curves, power spectra, instrumental lines |
| [`envelope/`](src/soloist/envelope/README.md) | global parameters: νmax, background, Δν, evolutionary state |
| [`peakbag/`](src/soloist/peakbag/README.md) | the mode fit, Levels 0 to 3, with the search for starts in [`peakbag/vision/`](src/soloist/peakbag/vision/README.md) |
| [`pipeline/`](src/soloist/pipeline/README.md) | a run: stages, batches, checkpoints, `resume`, `summary.csv` |
| `config.py`, `defaults.toml` | the settings: types, defaults, reading and writing inlists. The list of all of them, written by `soloist init --full` |
| `folder.py` | the names of all files and tables of a run, and how a stage reads and writes them |
| `batch.py` | runs a function on many stars in worker processes |
| `sheet.py` | the layout, fonts, colours and echelle that all figures share. What a stage draws is in the `figures.py` of its folder |
| `simulate.py` | simulated spectra with known modes |
| [`guide/`](src/soloist/guide/inlist.md) | the pages listed under [the guide](#the-guide) |
| `cli.py`, `__main__.py` | the command `soloist` |

Dependencies point one way: `data`, then `envelope`, then `peakbag`. `pipeline` runs them. A stage is a function `run(cfg, folder, targets)`: the settings, the
files of the run and the starting values of its stars. It runs in a process of its own, with its messages in `run.log`. The fits themselves (`fit_background`,
`fit_ridges`, `fit_star` ...) take arrays and know no files.

The docstring of a module describes its model, its outputs, its flags and how it was validated:

| if you want | read the docstring of |
|---|---|
| light curves, their sources and cache | `soloist.data.lightcurves` |
| the background model, its priors and flags | `soloist.envelope.background` |
| Δν, ε and the collapsed echelle | `soloist.envelope.collapse` |
| the mode fit: its modules and its numbers | `soloist.peakbag` |
| the starting patterns | `soloist.peakbag.vision` |
| Level 2: magnetic shifts, glitches and misalignment | `soloist.peakbag.extensions` |
| Level 3: the posterior, its flags and files | `soloist.peakbag.sampling` |
| the files of a run and what a stage gets | `soloist.folder` |
