# soloist

Asteroseismology of solar-like oscillators, one star at a time and in batches: from a light curve to the
background, the p-mode pattern, the identification of every mode, and the fitted frequencies, linewidths,
amplitudes and rotational splittings. It covers main-sequence stars, subgiants and red giants (red-giant
branch and clump).

> **Status: initial release (version 0.1.0).** The package is under active development and will change
> frequently: command-line options, function signatures, column names and defaults may all change from one
> version to the next, without a deprecation period. If your results depend on it, note the version you ran,
> and read the docstring of a module again after an update.

## What it does

| step | module | measures | writes (folder mode) |
|---|---|---|---|
| 1 | `soloist.lightcurves` | light curves from MAST (Kepler, TESS) and their power spectra | `ps/<star>.psd.parquet` |
| 2 | `soloist.locate` | first νmax and Δν from the spacing of the modes, no catalogue value needed (νmax > 120 μHz) | `locate.csv` |
| 3 | `soloist.background` | granulation background, νmax, envelope width; the spectrum divided by the background (S/B) | `bg/` |
| 4 | `soloist.pmodes` | p-mode pattern: Δν, ε, δν02, δν01, visibilities, radial amplitude | `pmodes/` |
| 5 | `soloist.modeid` | identification: regime of the star, parameters of the l=1 pattern (ΔΠ1, q, ε_g, core rotation), one list of modes per star | `modeid/` |
| 6 | `soloist.peakbag` | peakbagging of that list: frequency, linewidth, height, amplitude and splitting of every mode, with a detection test; rotation and inclination of the star | `peakbag/` |

`soloist.modeid` runs one of two engines, which can also be run on their own: `soloist.gmodes` for red giants
(the asymptotic mixed-mode relation fitted in the stretched period echelle) and `soloist.crossings` for
main-sequence stars and subgiants (the l=0 / l=2 ridge, then l=1 modes with no or few g modes).

On top of a `soloist.gmodes` solution:

| module | measures |
|---|---|
| `soloist.gmodes_rot` | core and envelope rotation, aligned or misaligned |
| `soloist.gmodes_mag` | signatures of a core magnetic field (asymmetric splittings, frequency shifts) |
| `soloist.gmodes_glitch` | buoyancy glitches |
| `soloist.pmode_glitch` | the acoustic (He II) glitch, from fitted mode frequencies |

Every module is a command (`python -m soloist.<module> --help`) and a library. The module docstring, which is
also the text of `--help`, describes the model, the outputs, the flags and how the module was validated.

## Requirements

Python 3.10 or later with numpy, scipy, pandas, pyarrow, matplotlib, jax and optax. `soloist.lightcurves` and
`soloist.spectrum` also need astropy and requests. With the repository's `pyproject.toml`:

```bash
pip install -e ".[lc]"
```

Everything runs on CPU. The batch commands start one single-threaded process per worker (`-j`).

## Quick start (folder mode)

All commands below work in one directory and pass folders of per-star files from step to step. Stars are
named `KIC<id>` or `TIC<id>`.

```bash
# 1. power spectra from MAST: ps/<star>.psd.parquet
python -m soloist.lightcurves KIC10972873 --short -o ps --psd --no-lc

# 2. first νmax and Δν (main-sequence stars and subgiants)
python -m soloist.locate --ps-dir ps --out locate.csv -j 4
```

Now make a table of start values, `guess.csv`, with the columns `star, numax, dnu, teff`. νmax and Δν can be
copied from `locate.csv`; a star that `locate` flags `weak` should get its values from elsewhere. A red giant
needs only a rough νmax (a catalogue value will do: `locate` does not search below 120 μHz), and Δν may be
left empty. Teff is used for main-sequence stars and subgiants only (it sets the expected ε).

```bash
# 3. background. Main-sequence stars and subgiants: --preset dwarf; red giants: no preset (run them separately)
python -m soloist.background --ps-dir ps --numax-csv guess.csv --bg-out bg --plot-dir bg_plot \
    --preset dwarf --all -j 4

# 4. p-mode pattern
python -m soloist.pmodes --bg-dir bg --dnu-csv guess.csv --out pmodes --plot-dir pmodes_plot --all -j 4

# 5. mode identification
python -m soloist.modeid --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --teff-csv guess.csv \
    --out modeid --plot-dir modeid_plot --all -j 4

# 6. peakbagging
python -m soloist.peakbag --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv --ps-dir ps \
    --modeid-csv modeid/modeid_fits.csv --out peakbag --plot-dir peakbag_plot --all -j 4
```

Each step takes a few seconds per star and worker. Replace `--all` with star names to run a few stars; a
rerun replaces the rows of the stars it fits and keeps the others. Look at the figures in the `*_plot`
folders and at the `flag` column of every table before using the numbers.

Your own spectra work the same way from step 2 or 3 on: write them as `ps/<star>.psd.parquet` (below).

The extensions read the tables of the giant engine, which `soloist.modeid` keeps in `modeid/gmodes/`:

```bash
python -m soloist.gmodes_rot --bg-dir bg --pmodes-csv pmodes/pmodes_fits.csv \
    --gmodes-csv modeid/gmodes/gmodes_fits.csv --out gmodes_rot --plot-dir gmodes_rot_plot --all -j 4
```

`soloist.gmodes_mag` and `soloist.gmodes_glitch` take the same arguments.

## Files

| file | content |
|---|---|
| `ps/<star>.psd.parquet` | `freq_uHz`, `psd`: power density in ppm²/μHz on a uniform frequency grid. Normalisation of `soloist.spectrum.fourier`: a sine of amplitude A has the integrated power A². |
| `bg/<star>.bg.parquet` | `freq_uHz`, `snr`: the spectrum divided by the fitted background (S/B) |
| `bg/background_fits.csv` | one row per star: νmax, envelope width and height, the Harvey components, white noise, errors, `flag` |
| `pmodes/pmodes_fits.csv` | Δν, ε, δν02, δν01 with errors, visibilities `V1`-`V3`, radial amplitude `A_max`, `flag` |
| `modeid/modeid_fits.csv` | `regime`, `engine`, g modes per radial order `N`, ΔΠ1 `dpi`, `eps_g`, `q`, `d01`, `rot`, `incl`, `flag` |
| `modeid/modes/<star>_modes.csv` | the list handed to the peakbagging: `l`, `m` (= 0), `n_p`, `n_g`, `nu`, `zeta`, `box` |
| `modeid/crossings/`, `modeid/gmodes/` | the tables, lists and figures of the two engines themselves |
| `peakbag/peakbag_fits.csv` | one row per star: numbers of modes fitted and detected, rotation (`rot`, `incl`, `split_core`, `split_env`, `split_sini` with `_lo` / `_hi`), δν03 `d03`, `flag` |
| `peakbag/modes/<star>.modes.csv` | one row per mode: `l`, `n_p`, `n_g`, m = 0 frequency `fc`, `split`, `asym`, `gamma`, `height`, `power`, `amp`, `zeta`, errors, `lnK` and `detected` |

Regimes of `soloist.modeid`: `ms` (no g mode in the observed range), `postms_early` (fewer than 1.5 g modes
per radial order), `postms_late` (more), and for stars without a usable l=1 solution `p_like`, `low_snr`,
`suppressed`, `weak`, `failed`. The column lists, units and flags of every table are in the docstring of the
module that writes it.

## Using the functions

The fits take plain arrays, so any spectrum can be passed to them:

```python
from soloist import simulate, gmodes

nu, snr, modes, l1 = simulate.giant(seed=1, rot=0.3, incl=60.0)   # S/B spectrum of a red giant with known modes
r = gmodes.fit_mixed(nu, snr, numax=93.65, dnu=8.631, eps=1.2, d02=1.14)
print(r["dpi"], r["q"], r["rot"], r["incl"], r["flag"])           # 80.0 s, 0.14, 0.30 μHz, 59°, no flag
```

| function | input | returns |
|---|---|---|
| `lightcurves.lightcurve(target)` | `"KIC 10972873"`, `"TIC261136679"` | DataFrame `time`, `flux` (ppm), `flux_err`, `segment` |
| `lightcurves.power_spectrum(lc)` | that DataFrame | ν (μHz), power density (ppm²/μHz) |
| `locate.locate(nu, psd)` | power spectrum | dict with `numax`, `dnu`, `snr`, `flag` |
| `background.fit_star(nu, psd, nyquist, numax_guess)` | power spectrum | the parameters (as logarithms; `background.unpack`), their errors, the likelihood |
| `crossings.find_crossings(nu, snr, numax, dnu, teff=)` | S/B spectrum | dict: the table row and `pred`, the mode list |
| `gmodes.fit_mixed(nu, snr, numax, dnu, eps, d02)` | S/B spectrum | dict: ΔΠ1, ε_g, q, d01, δν_rot, inclination, margins, flags |
| `peakbag.fit.fit_star(nu, snr, numax, dnu, job, n_dnu)` | S/B spectrum and the star's identification (`job`, as `soloist.peakbag.cli` builds it from the tables) | dict: mode table, star row, model |
| `simulate.giant`, `simulate.dwarf`, `simulate.subgiant` | parameters | S/B spectra with known modes |

There is no stable API yet: read the docstring of a function before relying on its arguments.

## Conventions

- Frequencies in μHz, periods in s, power density in ppm²/μHz, splittings in μHz, inclinations in degrees.
- `eps_g`: pure g modes at periods ΔΠ1 (n_g + ε_g). This is the ε_g of Mosser et al. plus 1/2.
- `d01` in the tables of `soloist.gmodes` and `soloist.modeid`: offset of the l=1 p modes from the midpoint
  between radial modes, in units of Δν, positive towards higher frequency. `soloist.pmodes` and
  `soloist.crossings` give δν01 in μHz with the opposite sign.
- `rot`, `split_core`: the splitting of pure g modes, δν_rot = Ω_core / 4π. An l=1 multiplet of mixing
  fraction ζ is split by ζ δν_core + (1 − ζ) δν_env.
- `zeta`: 0 for a pure p mode, 1 for a pure g mode.
- `detected` in the mode table: ln K ≥ 1.5 for the mode against no mode, a level that accepts 1% of the
  modes fitted to pure noise.
- Errors are formal (curvature of the likelihood at the optimum) unless a docstring says otherwise. They do
  not include the chance of a wrong identification or of an alias of ΔΠ1: that is what the likelihood margins
  and the flags are for.

## Project mode

`soloist.background`, `soloist.pmodes` and `soloist.gmodes` can also work on a project folder, the current
directory or `$SOLOIST_PROJECT`, which holds a star list `overview.txt` (columns `star pds_file numax
numax_err dnu dnu_err`) and the spectra as text files in `PDS/`. Without folder arguments the commands read
that list and write their own sub-folders (`psd_bg/`, `p_asymp/`, `mixed_asymp/`); see `soloist.project`.
Folder mode is the one that covers the whole pipeline.

## Environment variables

| variable | meaning | default |
|---|---|---|
| `SOLOIST_LC_CACHE` | cache of downloaded light curves, one parquet file per star | `~/.cache/soloist/lightcurves` |
| `SOLOIST_PROJECT` | project folder of project mode | current directory |
| `SOLOIST_DB` | folder with published catalogues and spectra, for `soloist.catalog` and `soloist.validate` (not included) | `database/` next to `src/` |
| `SOLOIST_STALL_S` | a batch gives up on the remaining stars when no worker has returned for this long | 1800 s |
| `SOLOIST_PEAKBAG_SMOOTH` | `1` turns on the `--smooth` option of `soloist.peakbag` (under test) | off |

## Things to know

- Developed and tested mostly on Kepler: long-cadence red giants and short-cadence main-sequence stars and
  subgiants. TESS light curves can be downloaded and fitted (the background fit has options for the spectral
  window and for high-pass filtered light curves), with less testing behind them.
- The power spectrum of a four-year short-cadence light curve needs about 6 GB of memory.
- Giants and dwarfs need separate background runs (`--preset`): the preset sets limits for the whole process.
- A star without a regular l=0 / l=2 pattern is flagged `weak` by `soloist.modeid` and is not peakbagged.
- Clump stars are harder than red-giant-branch stars: ΔΠ1 can land on an alias with one mixed mode more or
  fewer per radial order, and their rotation is not reliable. See the validation section of `soloist.gmodes`.
- Not modelled: mixed l=2 modes (one l=2 mode per order), asymmetric line profiles. l=3 modes are fitted
  after the peakbagging, not with it.
- Named stars in the project-mode commands of `soloist.pmodes` and `soloist.gmodes` open a figure window
  unless `-o` or `--update` is given. Importing `soloist.background` selects matplotlib's non-interactive
  `Agg` backend.
- `soloist.catalog` and `soloist.validate` compare with published catalogues that are not part of the
  package; they read them from `$SOLOIST_DB`.
- First calls are slow by a few seconds per process: the jax functions are compiled on first use.

## Where to read more

| if you want | read the docstring of |
|---|---|
| the background model, its priors and flags | `soloist.background` |
| regimes and how the identification is decided | `soloist.modeid` |
| the mixed-mode fit of giants, its margins and flags | `soloist.gmodes` |
| ridge and l=1 modes of main-sequence stars and subgiants | `soloist.crossings` |
| the peakbagging model, the detection test, rotation | `soloist.peakbag` |
| the two run modes | `soloist.batch`, `soloist.project` |
