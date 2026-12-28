# Running from an inlist

The [front page](../README.md#a-first-star) has a first run. `soloist` and `python -m soloist` are the same command.

| command | does |
|---|---|
| `soloist init [--preset NAME] [--full]` | writes a new inlist |
| `soloist check` | looks for mistakes in the settings, the target table and the paths, and runs nothing |
| `soloist` or `soloist run` | runs all stages |
| `soloist resume` | runs only what is missing or out of date |
| `soloist status` | shows the stages and the outcome of the last run |

The default file is `inlist.toml`. [`defaults.toml`](../defaults.toml), in the folder of the package, lists every
setting with its unit, choices and default. It is there to be read: copy what you want to change into your inlist, since editing
it has no effect. A setting that an inlist leaves out takes this default. `soloist init` without a preset
changes none of them, and `--full` spells them all out in the new file. It never overwrites a file. All extensions are off
until an inlist [switches them on](extensions.md).

| Preset | Starting values and data |
|---|---|
| `kepler-rg` | Long cadence, 5σ clipping, giant background. Supply an approximate νmax. Δν is optional. |
| `kepler-sc` | Short cadence, 5σ clipping, dwarf background, νmax and Δν [located](#starting-values) by the spacing of the modes. Teff sets the expected ε in `collapse`. |
| `tess-rg` | QLP SAP flux, 1800 s bins, 2 d Gaussian high-pass, 5σ clipping and a spectral window. Supply approximate νmax. |

The target CSV accepts `star` (KIC or TIC prefix), `KIC` or `TIC`. A bare number in `star` needs
`lightcurves.mission`. The optional columns are the [starting values](#starting-values) `numax_start` and `dnu_start` in μHz,
`teff` in K, and `dnu_scan_range` as the fraction scanned on both sides of `dnu_start`. Other columns are ignored.
Use separate inlists for giant and dwarf backgrounds. Inspect flags before interpreting fits.

A small inlist can start directly from existing spectra. This one expects
`spectra/<star>.psd.parquet` and a target CSV with νmax.

```toml
[project]
targets = "targets.csv"
spectra_dir = "spectra"
output_dir = "results"
workers = 4

[pipeline]
lightcurves = false

[background]
preset = "giant"
```

For local light curves, leave `pipeline.lightcurves` enabled, omit `project.spectra_dir`, and set
`lightcurves.input_dir` to a directory of `<star>.lc.parquet`. Use sorted `time` in days and `flux`
in ppm, optionally `segment` and `flux_err`. With `flux = "SAP_FLUX"` the reader also accepts
`time, sap, sector` in the same units. Without an input directory, data come from the light-curve
cache or MAST. Set `lightcurves.offline = true` for a cache-only run. Spectra are made
in parallel with `project.workers`, those of light curves with more than 300,000 points one at a time.

TESS observes some stars every 20 s and 120 s at once. `lightcurves.cadence = "fast-binned"` averages the 20 s data to 120 s in the sectors that
have them and takes the 120 s data in the others. For bright stars this lowers the noise: by 27% from point to point in TIC 261136679.
The raw 20 s data take four times the space of the 120 s data in the cache.

## Starting values

The background fit starts from a νmax, and `background.numax_start` says where it comes from:

* `"targets"` (default): the column `numax_start` of the target table. For red giants this is the only way.
  It need not be precise: in 60 Kepler giants with νmax 8–250 μHz starts up to 20% too low or too high moved νmax by more than 3% in one star and Δν by more than 1% in one.
* `"locate"`: the regular spacing of the modes in the spectrum itself, for main-sequence stars and subgiants above 120 μHz. It
  gives a Δν as well. If the spacing is too weak to be trusted, the star takes `numax_start` of the target table. Without a value there it is
  flagged `not_fitted` and goes no further.

`collapse` scans Δν around the first of these values that a star has. `[collapse.dnu_scan_range]` sets how far, as a fraction on both sides:

| starting Δν | setting | default |
|---|---|---|
| located with νmax | `locate` | 0.04 |
| `dnu_start` of the target table | `targets`, or the column `dnu_scan_range` for single stars | 0.05 |
| the scaling relation 0.263 νmax^0.772 | `scaling` | 0.25 |

The first two expect a measured Δν. If `dnu_start` comes from a scaling relation, leave the column out, or 5% will cut off clump stars.
A fit that ends at the limit has the flag `dnu_edge`.

The columns `numax_start`, `dnu_start` and `start_from` of `background_fits.csv` and `collapse_fits.csv` say what was used.

## Overrides and stages

Place `include = ["common.toml", "survey.toml"]` before the first section to share settings.
Includes are relative to the file declaring them. All data and output paths are relative to the
top-level inlist. Precedence from lowest to highest is package defaults, included files in order,
the top-level file, then repeated `--set` assignments in command order. Values follow TOML syntax.
Unknown keys and circular includes are errors.

```bash
soloist check survey.toml
soloist survey.toml
soloist resume survey.toml --set project.workers=6
soloist run survey.toml --only peakbag --star KIC8142438 --set peakbag.lnk_threshold=5
soloist status survey.toml
```

`check` validates configuration, targets and required paths without fetching data or fitting.
Repeat `--star` to select several targets. `--only` runs a single stage using existing inputs.
Both `check` and `run` verify prerequisite files, settings and parent records. Keep the upstream
settings in the inlist when using `--only`. Start a new output directory and run the chain from
light curves or spectra if the prerequisites lack per-star records.

The sections `[extensions.<effect>]` add effects after the regular fit, see [Level 2](extensions.md). They have a stage of
their own, so `soloist resume` after changing one leaves the fits of Level 1 alone.

## Reproducing and resuming a run

A fresh run refits selected targets. Use a dedicated output directory per analysis. The driver
merges table rows by star and preserves other targets. See `summary.csv`, the folder of every stage
and its figures in `<stage>_plot/`. During a fit, follow `run.log` or use `soloist status`.
The latest invocation has `inlist.original.toml`, `inlist.resolved.toml` (absolute paths and
overrides), and `run_info.json` (versions, source digest, targets, timings and skips). Each invocation
also keeps these records and the input target table in `.runs/`. The `replay` command in
`run_info.json` repeats the original selection with the archived table and resolved settings.
It writes into the configured output directory. Keep the input data along with the
resolved settings. The record does not include a copy of the spectra or the MAST archive.

Each stage has a record for each target under `.checkpoints/<stage>/<star>.json`. It contains
the scientific settings, parent IDs, relevant summary rows, file content digests and originating
run directory. The archived run holds copies of these records. Use the per-star records when
interpreting a merged catalogue. The top-level inlist only describes the latest invocation.

`resume` reuses verified targets independently of worker count, batch size, selection and order.
Software and input changes trigger recomputation. A successful upstream replacement retires
the affected downstream files and rows under `.runs/retired-*`. Resume the full chain to rebuild
them. The writer lock prevents concurrent publication. A failed publication rolls back its
batch. After an abrupt interruption the next run restores it before checking prerequisites.

The light-curve cache tracks expected, received, failed and rejected files. An online read
rechecks incomplete stores and stores with no coverage record. `lightcurves.refresh = true`
forces a fresh listing even on resume. The driver rejects incomplete or unverified archive
coverage unless `lightcurves.allow_partial = true`. Read the light-curve stage record for the
file lists. A partial download is retried on the next online resume. Local tables without
archive metadata are treated as the supplied observations.

## Environment variables

| variable | meaning | default |
|---|---|---|
| `SOLOIST_LC_CACHE` | cache of downloaded light curves, one parquet file per star | `~/.cache/soloist/lightcurves` |
| `SOLOIST_STALL_S` | a batch gives up on the remaining stars when no worker has returned for this long | 1800 s |
