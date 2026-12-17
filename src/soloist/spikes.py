"""Coherent harmonic-comb detection for background-normalised spectra.

Some Kepler spectra of red giants carry narrow (one to two bin, unresolved)
spikes from a coherent contaminant -- a blended binary or classical pulsator --
as a comb at exact integer multiples of a fundamental. They can reach S/B of
several hundred and extend far beyond the oscillation envelope, so the
collapsed-echelle scan can lock Δν onto the comb spacing (KIC5650420: comb at
11.03 μHz, scan chose Δν = 11.03/3) and the mode fits treat them as modes.

Only combs are removed. Isolated narrow spikes are left alone: a long-lived
mode in a high-luminosity giant can be unresolved and look identical to one,
and chi^2 noise within a real mode often makes one bin stand out.

find_spikes(nu, snr, numax, dnu): a comb is >= COMB_MIN narrow local maxima
(S/B > MIN_SNR; S/B at ±2 bins below NARROW × peak) at integer multiples
k <= K_MAX of a fundamental >= FUND_MIN, each within TOL bins of k × fund, with
at least one member OUTSIDE the envelope window numax ± ENV_DNU × dnu (real
modes never form such a comb). clean_spikes() replaces each member ±HALF bins
by the local median S/B.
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


def _narrow_maxima(snr, min_snr):
    s = np.asarray(snr)
    i = np.arange(2, len(s) - 2)
    peak = (s[i] > s[i - 1]) & (s[i] >= s[i + 1]) & (s[i] > min_snr)
    narrow = (s[i - 2] < NARROW * s[i]) & (s[i + 2] < NARROW * s[i])
    return i[peak & narrow]


def find_spikes(nu, snr, numax, dnu, min_snr=MIN_SNR):
    """Boolean mask of comb-member bins, plus a list of (fundamental, [nu...], [snr...]) combs."""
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
    """Return (snr_clean, combs). Comb-member bins ±half are replaced by the local median."""
    snr = np.array(snr, float, copy=True)
    mask, combs = find_spikes(nu, snr, numax, dnu, min_snr)
    for i in np.flatnonzero(mask):
        lo, hi = max(i - window, 0), min(i + window + 1, len(snr))
        local = np.r_[snr[lo:max(i - half, lo)], snr[min(i + half + 1, hi):hi]]
        snr[max(i - half, 0):i + half + 1] = float(np.median(local)) if len(local) else 1.0
    return snr, combs
