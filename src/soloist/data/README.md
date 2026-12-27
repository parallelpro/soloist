# data: from MAST to a power spectrum

The stage `lightcurves`, and what the later stages need to clean a spectrum. Nothing here knows about oscillation modes.

| file | does | start reading at |
|---|---|---|
| `lightcurves.py` | the light curves of a list of stars from the files below, and the stage: light curve -> filters -> spectrum | `lightcurves`, `run` |
| `mast.py` | which files MAST has of a star, for Kepler and TESS, and their download | `kepler_files`, `tess_files`, `select` |
| `product.py` | one FITS file: its raw columns, its quality mask, flux in ppm | `unpack`, `clean` |
| `store.py` | the raw columns of all files of a star in one parquet file on disk | `Raw` |
| `filters.py` | a common cadence, a cut of outliers, a high-pass filter and its effect on the spectrum | `rebin`, `highpass` |
| `spectrum.py` | the power spectrum of a time series, and the spectral window of its sampling | `fourier`, `power_spectrum` |
| `spikes.py` | removes instrumental lines from a spectrum: harmonic combs that it finds itself (`clean_spikes`), and the lines of the Kepler long cadence in short-cadence data (`mask_cadence_lines`) | `clean_spikes` |
| `figures.py` | the figure of the stage | `lightcurve` |

`lightcurves` calls all of them but `spikes`, which is called by `collapse` and by the mode fit, on the spectrum that they are about to fit.
