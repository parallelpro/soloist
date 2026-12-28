"""Power density spectra of light curves.

Workflow: the last step of the stage lightcurves. The spectra go to the stage background. evolution/classifier.py also uses
`fourier`, for the yearly blocks of TESS light curves.

`fourier` defines the normalisation of all spectra in soloist (Kjeldsen & Bedding 1995, return_val="psd"):

- A sine of amplitude A has the integrated power A² and a peak of height A² T_eff, where T_eff = 1 / (area of the
  spectral window).
- White noise has twice the power of the Parseval normalisation: ∫ PSD dν = 2 × variance.
- The frequency step is 1 / (number of points × median cadence) / oversampling. With gaps this is coarser than 1 / (total
  time span). The grid ends at the Nyquist frequency of the median cadence.

`power_spectrum` gives the same result for a light curve in μHz and ppm²/μHz, faster and with less memory.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

PER_DAY = 86400e-6  # cycles per day in 1 μHz
PIECE = 1_000_000  # frequencies in one Lomb-Scargle call
WINDOW_EDGES = np.geomspace(1e-3, 283.3, 301)  # μHz, bins of the stored spectral windows


def fourier(x, y, dy=None, oversampling=1, freqMin=None, freqMax=None, freq=None, return_val="power"):
    """
    Calculate the power spectrum density for a discrete time series.
    https://en.wikipedia.org/wiki/Spectral_density


    Input:
    x: array-like[N,]
        The time array.

    y: array-like[N,]
        The flux array.


    Optional input:
    dy: float, or array-like[N,]
        errors on y
    
    oversampling: float, default: 1
        The oversampling factor to control the frequency grid.
        The larger the number, the denser the grid.

    freqMin: float, default: frequency resolution

    freqMax: float, default: nyquist frequency


    Output:
    freq: np.array
        The frequency, in unit of [x]^-1.

    psd: np.array
        The power spectrum density, in unit of [y]^2/[x].
        https://en.wikipedia.org/wiki/Spectral_density


    Examples:
    >>> ts = np.load("flux.npy")
    >>> t = ts["time_d"]   # the time in day
    >>> f = ts["flux_mf"]   # the relative flux fluctuated around 1
    >>> f = (f-1)*1e6   # units, from 1 to parts per million (ppm)

    >>> freq, psd = fourier(t, f, return_val="psd")
    >>> freq = freq/(24*3600)*1e6   # c/d to muHz
    >>> psd = psd*(24*3600)*1e-6   # ppm^2/(c/d) to ppm^2/muHz

    """

    if not (return_val in ["psd_old", "periodogram", "power", "amplitude", "psd", "window"]):
        raise ValueError("return_val should be one of ['psd_old', 'periodogram', 'power', 'amplitude', 'psd_new', 'window'] ")

    Nx = len(x)
    dx = np.median(x[1:]-x[:-1]) 
    fs = 1.0/dx
    Tobs = dx*len(x)
    fnyq = 0.5*fs
    dfreq = fs/Nx

    if freqMin is None: freqMin = dfreq
    if freqMax is None: freqMax = fnyq

    if freq is None: freq = np.arange(freqMin, freqMax, dfreq/oversampling)

    if dy is None:
        dy_scale_factor = 1
    else:
        w = dy**-2.0
        w /= np.sum(w)
        dy = w**-0.5
        dy_scale_factor = 1/np.sqrt(np.mean(dy**-2.0))
    
    if return_val == "psd_old":
        p = LombScargle(x, y, dy=dy).power(freq, normalization='psd')*dx*4. * dy_scale_factor**2.0
    if return_val == "periodogram":
        # text book def of periodogram
        # don't think seismologists use this
        p = LombScargle(x, y, dy=dy).power(freq, normalization='psd')
    if return_val == "power":
        # normalized according to kb95
        # a sine wave with amplitude A will have peak height of A^2 in the power spectrum.
        p = LombScargle(x, y, dy=dy).power(freq, normalization='psd')/Nx*4. * dy_scale_factor**2.0
    if return_val == "amplitude":
        # normalized according to kb95
        # a sine wave with amplitude A will have peak height of A in the amp spectrum.
        p = np.sqrt(LombScargle(x, y, dy=dy).power(freq, normalization='psd')/Nx*4.) * dy_scale_factor
    if return_val == "psd": 
        # normalized according to kb95
        # a sine wave with amplitude A will have peak height of A^2*Tobs in the power density spectrum.
        # should be equivalent to psd_old
        nu = 0.5*(freqMin+freqMax)
        freq_window = np.arange(freqMin, freqMax, dfreq/10)
        power_window = LombScargle(x, np.sin(2*np.pi*nu*x)).power(freq_window, normalization="psd")/Nx*4.
        Tobs = 1.0/np.sum(np.median(freq_window[1:]-freq_window[:-1])*power_window)
        p = (LombScargle(x, y, dy=dy).power(freq, normalization='psd')/Nx*4.) * dy_scale_factor**2.0 * Tobs
    if return_val == "window":
        # give spectral window
        nu = 0.5*(freqMin+freqMax)
        freq_window = np.arange(freqMin, freqMax, dfreq/oversampling)
        power_window1 = LombScargle(x, np.sin(2*np.pi*nu*x), dy=dy).power(freq_window, normalization="psd")/Nx*4. * dy_scale_factor**2.0
        power_window2 = LombScargle(x, np.cos(2*np.pi*nu*x), dy=dy).power(freq_window, normalization="psd")/Nx*4. * dy_scale_factor**2.0
        power_window = (power_window1 + power_window2)/2.
    
        freq, p = freq_window-nu, power_window

    return freq, p


def log_smooth(nu, psd, n_bins=300, min_points=5):
    """Average a spectrum in logarithmic frequency bins.

    A bin with fewer than min_points frequencies is joined with the next one. Returns the frequency (geometric mean) and the
    mean power of every bin.
    """
    nu, psd = np.asarray(nu), np.asarray(psd)
    if len(nu) < min_points:
        return nu, psd
    edges = np.geomspace(nu[0], nu[-1] * (1 + 1e-12), n_bins + 1)
    idx = np.searchsorted(nu, edges)                   # start index of each log bin
    starts = [0]
    for j in idx[1:]:
        if j - starts[-1] >= min_points:
            starts.append(j)
    if len(nu) - starts[-1] < min_points and len(starts) > 1:
        starts.pop()                                   # fold a short last bin into the previous one
    starts = np.array(starts)
    n = np.diff(np.append(starts, len(nu)))
    keep = n > 0
    starts, n = starts[keep], n[keep]
    mean_p = np.add.reduceat(psd, starts) / n
    mean_lognu = np.add.reduceat(np.log(nu), starts) / n
    return np.exp(mean_lognu), mean_p


def _lomb_scargle(x, y, freq):
    """Power at the frequencies `freq`, normalised so that a sine of amplitude A has the power A².

    Before version 8.0 the fast algorithm of astropy is an approximation that depends slightly on where the grid starts. In
    pieces of 200,000 frequencies the power of a short-cadence spectrum changed by up to 0.7%. So the pieces are long, and
    most spectra are computed in one.
    """
    model = LombScargle(x, y)
    return np.concatenate([model.power(freq[i:i + PIECE], normalization="psd") for i in range(0, len(freq), PIECE)]) * 4 / len(x)


def power_spectrum(lc, fmin=None, fmax=None, oversample=1):
    """Power density spectrum of a light curve with time in days and flux in ppm. Returns ν in μHz and power in ppm²/μHz.

    The result is that of fourier(time, flux, return_val="psd") on the same grid. Only the area of the spectral window is
    computed differently: in steps of a third of 1 / (time span) instead of a tenth of the grid step. The window has no finer
    structure, and the areas agree to 1e-8 for a quarter of the time and memory. Light curves with a duty cycle below 0.3
    keep the steps of fourier.
    """
    x, y = lc["time"].to_numpy() - lc["time"].iloc[0], lc["flux"].to_numpy()
    step = np.median(np.diff(x))
    spacing = 1 / step / len(x)
    lo, hi = (default if f is None else f * PER_DAY for f, default in ((fmin, spacing), (fmax, 0.5 / step)))
    freq = np.arange(lo, hi, spacing / oversample)
    fine = np.arange(lo, hi, max(spacing / 10, 1 / (3 * x[-1])))
    area = _lomb_scargle(x, np.sin(np.pi * (lo + hi) * x), fine).sum() * np.median(np.diff(fine))
    return freq / PER_DAY, _lomb_scargle(x, y, freq) / area * PER_DAY


def window_spectrum(lc, edges=WINDOW_EDGES):
    """Spectral window of a light curve: how its gaps spread the power of a narrow signal.

    It is the power density spectrum of a sine of amplitude 1, sampled at the times of the light curve. The sine has the
    frequency 0.05 μHz, or 5 / (time span) if that is higher. The window W integrates to 1, and W(ν) is the share of the power
    that is moved by ν. For gaps with sharp edges it falls as ν^-2.

    Returns the centres of the logarithmic bins `edges` in μHz and the mean of W in each, in 1/μHz. The mean smooths the
    fine structure of periodic gaps. Bins without a frequency are NaN. The stage background uses it for the leakage.
    """
    days = lc["time"].to_numpy() - lc["time"].iloc[0]
    sine = max(0.05, 5 / days[-1] / PER_DAY)
    nu, w = power_spectrum(pd.DataFrame({"time": days, "flux": np.sin(2 * np.pi * sine * PER_DAY * days)}))
    bins = np.digitize(nu, edges) - 1
    inside = (bins >= 0) & (bins < len(edges) - 1)
    total, n = (np.bincount(bins[inside], v, minlength=len(edges) - 1) for v in (w[inside], None))
    return np.sqrt(edges[1:] * edges[:-1]), np.where(n > 0, total / np.maximum(n, 1), np.nan)


def write_spectrum(nu, psd, path, attrs=None):
    """Write a spectrum as .parquet with the columns freq_uHz and psd, or as text."""
    path, unit = Path(path), "ppm^2/μHz, a sine of amplitude A has integrated power A^2"
    if path.suffix == ".parquet":
        table = pd.DataFrame({"freq_uHz": nu, "psd": psd})
        table.attrs = dict(attrs or {}, units=f"freq_uHz: μHz; psd: {unit}")
        table.to_parquet(path, index=False)
    else:
        np.savetxt(path, np.c_[nu, psd], fmt=["%.8f", "%.6e"], header=f"frequency [μHz]  power density [{unit}]")
