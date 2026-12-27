"""Remove instrumental lines from a spectrum, before they are mistaken for modes.

Workflow: not a stage of its own. The stage collapse and all stages of the mode fit call `clean_spikes` on S/B
(spectrum / background) as they read it. The mode fit also calls `mask_cadence_lines` if the inlist sets mask_lines.

1. Combs: `find_spikes` and `clean_spikes`

Some Kepler spectra of red giants have narrow spikes, one or two bins wide, at exact multiples of one frequency. They come
from a blended binary or classical pulsator. They can reach an S/B of several hundred and extend far beyond the
oscillations. The search for Δν can then lock on their spacing (KIC 5650420: spikes every 11.03 μHz, Δν found at 11.03 / 3),
and the mode fit takes them for modes.

A comb has at least COMB_MIN narrow maxima (S/B above MIN_SNR, falling below NARROW × peak within 2 bins) at multiples
k <= K_MAX of a frequency of at least FUND_MIN. Each lies within TOL bins of its multiple, and at least one lies outside
numax ± ENV_DNU × dnu, which never happens for real modes. The spikes and HALF bins on both sides are replaced by the
local median.

Single narrow spikes stay. A long-lived mode of a luminous giant can look the same, and noise within a real mode often
makes one bin stand out.

2. Lines of the Kepler long cadence: `mask_cadence_lines`

Short-cadence spectra have lines at multiples of 566.43 μHz, the sampling rate of the long cadence. In a stack of 126 stars,
without those whose modes overlap a line, the mean S/B is 1.8 at the 7th multiple (3965.0 μHz), 8 at the 8th (4531.5 μHz),
2.4 at the 9th (5097.9 μHz) and up to 1.4 above. The 1st to 6th show nothing, so a peak there is a mode and stays.

These lines are about ±0.6 μHz wide, too wide for find_spikes. A mask of ±0.7 μHz left enough of a strong 8th line to
make a false radial mode (lnK 6; 60 without a mask), one of ±1.0 μHz removes it. The gap is filled with a straight line
between the mean levels on both sides, so the frequency grid stays even. A mode much wider than the gap survives, a
narrower one is lost.
"""
import numpy as np

MIN_SNR = 20.0     # candidate threshold
NARROW = 0.25      # S/B(±2 bins) / S/B(peak) below this = unresolved
COMB_MIN = 3       # members needed to call a comb
K_MAX = 20         # highest harmonic number considered
FUND_MIN = 1.0     # μHz; coherent combs here have periods of ~days
TOL = 1.5          # bins; harmonic position tolerance
ENV_DNU = 5.0      # envelope window half-width in units of dnu
HALF = 2           # bins replaced either side of a member

CADENCE = 1e6 / (270 * 6.53865914)  # μHz; long-cadence sampling rate (270 frames)
LINE_FIRST = 7     # lowest harmonic with a measurable line
LINE_HALF = 1.0    # μHz; half-width of the filled window


def _narrow_maxima(snr, min_snr):
    """Indices of the narrow local maxima above min_snr."""
    s = np.asarray(snr)
    i = np.arange(2, len(s) - 2)
    peak = (s[i] > s[i - 1]) & (s[i] >= s[i + 1]) & (s[i] > min_snr)
    narrow = (s[i - 2] < NARROW * s[i]) & (s[i + 2] < NARROW * s[i])
    return i[peak & narrow]


def find_spikes(nu, snr, numax, dnu, min_snr=MIN_SNR):
    """Find the combs of a spectrum. Returns a mask of their bins and a list of (base frequency, frequencies, S/B)."""
    nu = np.asarray(nu); snr = np.asarray(snr)
    res = float(np.median(np.diff(nu)))
    idx = _narrow_maxima(snr, min_snr)
    f = nu[idx]
    outside = (f < numax - ENV_DNU * dnu) | (f > numax + ENV_DNU * dnu)
    members, combs = set(), []
    for a in range(len(f)):
        for b in range(a + 1, len(f)):
            fund = f[b] - f[a]
            if fund < FUND_MIN:
                continue
            k = np.round(f / fund)
            ok = (k >= 1) & (k <= K_MAX) & (np.abs(f - k * fund) < TOL * res)
            if ok.sum() >= COMB_MIN and ok[a] and ok[b] and (ok & outside).any():
                new = set(np.flatnonzero(ok).tolist())
                if not new <= members:
                    combs.append((float(fund), [float(x) for x in f[ok]], [float(x) for x in snr[idx[ok]]]))
                members |= new
    mask = np.zeros(len(nu), bool)
    if members:
        mask[idx[sorted(members)]] = True
    return mask, combs


def clean_spikes(nu, snr, numax, dnu, min_snr=MIN_SNR, half=HALF, window=50):
    """Replace the spikes of all combs, and `half` bins on both sides, by the local median. Returns the new S/B and the combs."""
    snr = np.array(snr, float, copy=True)
    mask, combs = find_spikes(nu, snr, numax, dnu, min_snr)
    for i in np.flatnonzero(mask):
        lo, hi = max(i - window, 0), min(i + window + 1, len(snr))
        local = np.r_[snr[lo:max(i - half, lo)], snr[min(i + half + 1, hi):hi]]
        snr[max(i - half, 0):i + half + 1] = float(np.median(local)) if len(local) else 1.0
    return snr, combs


def mask_cadence_lines(nu, snr, first=LINE_FIRST, half=LINE_HALF):
    """Fill the lines of the Kepler long cadence from multiple `first` up. Returns the new S/B and the centres of the lines."""
    nu = np.asarray(nu); snr = np.array(snr, float, copy=True)
    centres = []
    for k in range(max(first, int(np.ceil(nu[0] / CADENCE))), int(nu[-1] / CADENCE) + 1):
        d = nu - k * CADENCE
        inside = np.abs(d) <= half
        sides = [(np.abs(d - s * 1.5 * half) < 0.5 * half) & np.isfinite(snr) for s in (-1, 1)]
        if not inside.any() or not all(s.any() for s in sides):
            continue
        x, level = zip(*((d[s].mean(), snr[s].mean()) for s in sides))
        snr[inside] = np.interp(d[inside], x, level)
        centres.append(k * CADENCE)
    return snr, centres
