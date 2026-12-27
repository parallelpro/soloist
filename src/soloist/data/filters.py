"""Three steps on a light curve before its spectrum: a common cadence, a cut of outliers, a high-pass filter.

Workflow: stage lightcurves. lightcurves.py calls them in the order below, if the inlist asks for them, between the
download and the power spectrum. The stage background uses highpass_transfer to correct for the filter.

Each step takes and returns a table with time (days), flux and flux_err (ppm) and segment, and notes what it did in the
attrs of the table.

    rebin        rebin_seconds. TESS full-frame images come every 1800, 600 or 200 s. Averaged to 1800 s, all sectors
                 have the same Nyquist frequency.
    sigma_clip   sigma_clip. Kepler light curves keep single bad cadences that pass the default quality mask. A cut at
                 5σ takes 0.01% (median) of the cadences of 111 red giants above νmax 32 μHz and lowers their white
                 noise by 9-17%. Below 16 μHz it changes almost nothing. In short cadence the white noise of 3 stars
                 fell by a factor of 1.7-4.
    highpass     highpass_days. For uncorrected photometry, whose slow systematics would leak over the whole spectrum.
                 In 30 TESS red giants the detrended QLP flux had no oscillation power left below νmax 15 μHz, and
                 outliers of 1e5 ppm in sector 26. SAP_FLUX averaged to 1800 s and filtered with σ = 2 d keeps the
                 oscillations down to 2 μHz.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

COLUMNS = ["time", "flux", "flux_err", "segment"]
GAP_D = 0.5  # days without data that end a stretch (TESS orbits)
PASSES = 2  # of the high-pass filter, the second without the outliers of the first


def rebin(lc, cadence_s=1800.0, min_fill=0.5):
    """Average a light curve to the cadence cadence_s, segment by segment.

    The bins start at the first point of the segment. A bin is kept if it has at least the fraction min_fill of its points:
    one with 3 of 9 points left would have 1.7 times the noise. A segment that already has this cadence or a longer one
    (to 1%) stays as it is.
    """
    native = {int(k): v for k, v in (lc.attrs.get("cadence_s") or {}).items()}
    out, cadence = [], {}
    for segment, g in lc.groupby("segment", sort=True):
        t, f, e = (g[k].to_numpy() for k in COLUMNS[:3])
        step = native.get(int(segment)) or (float(np.median(np.diff(t))) * 86400 if len(t) > 1 else cadence_s)
        if step >= 0.99 * cadence_s or len(t) < 2:
            out.append(g[COLUMNS])
            cadence[int(segment)] = float(step)
            continue
        bins = np.floor((t - t[0]) * 86400 / cadence_s + 1e-6).astype(np.int64)
        n = np.bincount(bins)
        full = n >= min_fill * cadence_s / step
        mean = lambda x: np.bincount(bins, x)[full] / n[full]
        out.append(pd.DataFrame({"time": mean(t), "flux": mean(f), "flux_err": np.sqrt(mean(e**2) / n[full])})
                   .assign(segment=g["segment"].iloc[0]))
        cadence[int(segment)] = float(cadence_s)
    done = pd.concat(out, ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True) if out else lc[COLUMNS].copy()
    done.attrs = dict(lc.attrs, cadence_s=cadence, cadence_native_s=native, rebin_s=float(cadence_s))
    return done


def _regular(x, among, nsig):
    """Which points of x lie within nsig robust σ (1.4826 MAD) of the median. Both numbers come from the points `among`."""
    middle = np.median(x[among])
    return abs(x - middle) <= nsig * 1.4826 * np.median(abs(x[among] - middle))


def _cut(lc, flux, keep, **attrs):
    """The light curve with a new flux, without the points that are not to be kept, and with a note in its attrs."""
    out = lc.assign(flux=flux)[keep][COLUMNS].reset_index(drop=True)
    out.attrs = dict(lc.attrs, **attrs, n_clipped=int((~keep).sum()) + int(lc.attrs.get("n_clipped", 0)))
    return out


def sigma_clip(lc, nsig=5.0):
    """Drop points more than nsig robust σ from the median of their segment."""
    flux, segment = lc["flux"].to_numpy(), lc["segment"].to_numpy()
    keep = np.ones(len(flux), bool)
    for s in np.unique(segment):
        here = segment == s
        keep[here] = _regular(flux[here], slice(None), nsig)
    return _cut(lc, flux, keep)


def _slow(t, f, good, sigma_d):
    """One stretch of flux smoothed with a Gaussian of sigma_d days. Points that are not `good` get no weight."""
    step = float(np.median(np.diff(t))) if len(t) > 2 else 0.0
    if step <= 0 or good.sum() < 3:
        return np.median(f[good]) if good.any() else 0.0
    at = np.round((t - t[0]) / step).astype(np.int64)
    smooth = lambda x: gaussian_filter1d(np.bincount(at, x), sigma_d / step, mode="constant")
    return (smooth(np.where(good, f, 0.0)) / np.maximum(smooth(good.astype(float)), 1e-9))[at]


def highpass(lc, sigma_d=1.0, nsig=5.0):
    """Subtract the slow variations: a copy of the flux smoothed with a Gaussian of sigma_d days.

    Every stretch between gaps is smoothed on its own. With nsig, points further than nsig robust σ from the median of
    their segment are left out of the smooth curve and dropped. The filter multiplies the power spectrum by
    highpass_transfer, except near the ends of a stretch.
    """
    time, flux, segment = (lc[k].to_numpy() for k in ("time", "flux", "segment"))
    good, fast = np.ones(len(time), bool), np.zeros(len(time))
    stretches = np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > GAP_D) + 1)
    for _ in range(PASSES if nsig else 1):
        for i in stretches:
            fast[i] = flux[i] - _slow(time[i], flux[i], good[i], sigma_d)
        for s in np.unique(segment) if nsig else ():
            here = segment == s
            good[here] = _regular(fast[here], good[here] if good[here].any() else slice(None), nsig)
    return _cut(lc, fast, good, highpass_sigma_d=float(sigma_d))


def highpass_transfer(nu, sigma_d):
    """The factor by which highpass multiplies the power at the frequencies nu (μHz): [1 - exp(-2 π² σ² ν²)]².

    Half the power is left at 0.249/σ cycles per day (2.9 μHz for σ = 1 d), 90% at 0.388/σ (4.5 μHz).
    """
    x = np.asarray(nu, float) * 86400e-6 * sigma_d
    return (1.0 - np.exp(-2.0 * np.pi**2 * x**2)) ** 2
