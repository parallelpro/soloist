"""Find the oscillations in a power spectrum by the regular spacing of the modes: a first νmax and Δν without a catalogue.

Workflow: stage background, before the fit. background.py calls it if the inlist says numax_start = "locate". Its νmax
starts the fit of the background, its Δν the scan of the stage collapse.

    r = locate(frequency, power)      # numax, dnu (μHz), snr, flag

Why the spacing: in main-sequence stars and subgiants the envelope is low against the granulation (height / background
0.2-0.7), and a fit of the background can trade one for the other. Started from the literature νmax, it still ended more than
10% away for 9 of 37 LEGACY stars. The comb of modes is a much sharper signature than the envelope.

Method (the envelope autocorrelation of Mosser & Appourchaux 2009, in its simplest form):

    1. Average the spectrum in bins of BIN μHz and clip the strongest 0.01% of them (single spikes).
    2. Take windows centred on a grid of ν_c, with half-width HALF Δν_s, where Δν_s = 0.263 ν_c^0.772 μHz is the scaling
       relation. Divide the spectrum by a smooth trend, taper it and Fourier transform it. Modes spaced by Δν/2 (l = 0, 2
       alternate with l = 1) give a peak at that spacing. S(ν_c) is the highest peak at spacings within SPACING of Δν_s / 2,
       over the median of the transform at other spacings.
    3. First pass: the ν_c with the largest smoothed S, and the spacing found there, give Δν.
    4. Second pass, with Δν fixed, so the scaling relation no longer matters: S(ν_c) comes from the peaks at the spacings
       Δν / 2 and Δν (± 3%), in windows of ± HALF Δν. The second peak is the comb of radial (and l = 2) modes alone. It stays
       regular where avoided crossings displace the l = 1 modes of a subgiant. νmax is the centroid of S around its
       maximum (numax_2).
    5. Third pass, around that νmax: the power in narrow peaks, in windows of ± PEAK_HALF Δν. It is the mean over the
       median of the unbinned power, minus 1 / ln 2, which is zero for noise on any smooth level. νmax is its centroid over
       the stretch above half its smoothed maximum.

Steps 2-4 find the comb, step 5 finds where its power is. In a subgiant that is not where the spacing is most regular
(KIC 8524425: 1307 μHz from step 4, 1069 in the literature). Step 5 also ignores the smooth shoulder of granulation just below
the modes of main-sequence stars, on which a Gaussian fitted to the smoothed spectrum settles (background.py: 12 of 59 LEGACY
stars 10-25% low). The νmax of step 4 is kept (flag peak_off) if the stretch reaches the edge of the search (0.5-1.7 νmax of
step 4), or if its centroid is more than PEAK_OFF in ln ν away.

snr is the maximum of the smoothed S over its median along ν_c. Below SNR_MIN the flag is weak. Of 64 LEGACY stars the 5 with
snr < 4 include every star located more than 15% off. Do not trust a weak star: take its νmax and Δν from somewhere else, or
leave it out.

The method needs l = 1 modes near the middle between the radial modes, so it is worse for subgiants with avoided crossings. It
is not meant for red giants with dense mixed modes (KIC 10272858, νmax 344 μHz, is flagged weak and wrong).

Validation in Kepler short cadence, against the νmax and Δν of Lund et al. (2017) and Li et al. (2020). 0.09 s per star.

- 64 LEGACY main-sequence stars: 5 are weak, all more than 10% off (three found a spacing near 14-23 μHz at 200-430 μHz).
  The other 59 have νmax within 10% (median ratio 0.993) and Δν within 2%.
- 36 subgiants: 9 are weak. Of the other 27, νmax is within 10% for 93% (median 0.991), and Δν within 2% for 67%, because
  avoided crossings disturb the spacing Δν / 2. The stage collapse scans ± 4% around this Δν.

Tried and not adopted: dividing each spacing by its median over all windows, to remove spacings that are there at every
frequency. Δν within 2% fell from 95% to 73% (LEGACY), and more stars were lost.
"""
import numpy as np

BIN = 0.25              # μHz
HALF = 4.0              # window half-width in units of Δν
SPACING = (0.65, 1.45)  # spacings searched, in units of Δν_s / 2
NU_MIN = 120.0          # μHz, lowest window centre
N_CEN = 200             # window centres (geometric grid up to 0.8 ν_Nyquist)
SMOOTH = 0.06           # Gaussian smoothing of S along ln ν_c
SNR_MIN = 4.0
PEAK_HALF = 1.0         # third pass: window half-width in Δν, ...
PEAK_SMOOTH = 1.5       # ... Gaussian smoothing of the peak power along ν in Δν, ...
PEAK_CLIP = 300.0       # ... and single bins above this many medians are clipped (instrumental spikes)
PEAK_OFF = 0.3          # ... and its centroid is used only within this (in ln ν) of the second pass's νmax


def dnu_scaling(numax):
    """The usual Δν (μHz) for a νmax (μHz), from the scaling relation."""
    return 0.263 * numax ** 0.772


def _spacing_power(seg, rb, pad=8):
    """|FT|² of a detrended, tapered stretch of the spectrum, and the spacing (μHz) of every point of the transform."""
    x = np.arange(len(seg)) - 0.5 * len(seg)
    k = max(int(round(len(seg) / 12.0)) | 1, 5)
    trend = np.convolve(seg, np.ones(k) / k, mode="same")
    co = np.polyfit(x, np.log(np.clip(trend, 1e-30, None)), 2)
    y = (seg / np.exp(np.polyval(co, x)) - 1.0) * np.hanning(len(seg))
    F = np.abs(np.fft.rfft(y, pad * len(seg))) ** 2
    lag = np.fft.rfftfreq(pad * len(seg), rb)
    with np.errstate(divide="ignore"):
        sp = np.where(lag > 0, 1.0 / lag, np.inf)
    return F, sp


def _smooth(lc, s, width):
    """s smoothed with a Gaussian of this width in lc = ln ν_c."""
    w = np.exp(-0.5 * ((lc[:, None] - lc[None, :]) / width) ** 2)
    return (w * s[None, :]).sum(1) / w.sum(1)


def locate(nu, psd):
    """νmax and Δν (μHz) of a power spectrum from the spacing of the modes: a dictionary with numax, dnu, snr and flag."""
    return search(nu, psd)[0]


def search(nu, psd):
    """The result of locate, and for the figure the window centres with the smoothed S of the first two passes."""
    nu, psd = np.asarray(nu, float), np.asarray(psd, float)
    ok = np.isfinite(psd) & (nu > 0)
    nu, psd = nu[ok], psd[ok]
    res = float(np.median(np.diff(nu)))
    nb = max(int(round(BIN / res)), 1)
    n = len(psd) // nb
    pb = np.clip(psd[:n * nb].reshape(n, nb), None, np.percentile(psd, 99.99)).mean(1)
    nub = nu[:n * nb].reshape(n, nb).mean(1)
    rb = float(nub[1] - nub[0])
    hi = 0.8 * nu[-1]
    if hi < 2 * NU_MIN:
        return dict(numax=np.nan, dnu=np.nan, snr=np.nan, numax_1=np.nan, numax_2=np.nan, dnu_spread=np.nan, flag="range"), None
    cen = np.geomspace(NU_MIN, hi, N_CEN)
    lc = np.log(cen)

    # first pass: spacing free around the scaling relation
    S, D = np.zeros(N_CEN), np.zeros(N_CEN)
    for k, c in enumerate(cen):
        dn = dnu_scaling(c)
        i0, i1 = np.searchsorted(nub, [c - HALF * dn, c + HALF * dn])
        if i1 - i0 < 60:
            continue
        F, sp = _spacing_power(pb[i0:i1], rb)
        sel = (sp > 0.5 * dn * SPACING[0]) & (sp < 0.5 * dn * SPACING[1])
        ref = (sp > 0.1 * dn) & (sp < 1.5 * dn) & ~sel
        if not sel.any() or not ref.any():
            continue
        j = np.flatnonzero(sel)[np.argmax(F[sel])]
        S[k], D[k] = F[j] / np.median(F[ref]), 2.0 * sp[j]
    sm = _smooth(lc, S, SMOOTH)
    k1 = int(np.argmax(sm))
    near = np.argsort(np.abs(lc - lc[k1]))[:7]
    dnu = float(np.median(D[near]))
    spread = float(np.std(D[near]) / dnu) if dnu > 0 else np.nan
    snr = float(sm[k1] / max(np.median(sm), 1e-12))
    numax_1 = float(cen[k1])

    # second pass: Δν fixed
    S2 = np.zeros(N_CEN)
    for k, c in enumerate(cen):
        i0, i1 = np.searchsorted(nub, [c - HALF * dnu, c + HALF * dnu])
        if i1 - i0 < 60 or c < 2 * HALF * dnu * 0.5:
            continue
        F, sp = _spacing_power(pb[i0:i1], rb)
        sel = (sp > 0.5 * dnu * 0.97) & (sp < 0.5 * dnu * 1.03)
        sel1 = (sp > dnu * 0.97) & (sp < dnu * 1.03)            # the l=0 (and l=2) comb alone repeats every Δν
        ref = (sp > 0.1 * dnu) & (sp < 1.5 * dnu) & ~((sp > 0.5 * dnu * 0.8) & (sp < 0.5 * dnu * 1.2)) \
            & ~((sp > dnu * 0.8) & (sp < dnu * 1.2))
        if sel.any() and sel1.any() and ref.any():
            S2[k] = (F[sel].max() + F[sel1].max()) / np.median(F[ref])
    sm2 = _smooth(lc, S2, SMOOTH)
    k2 = int(np.argmax(sm2))
    w = (np.abs(lc - lc[k2]) < 0.3) & (sm2 > 0.3 * sm2[k2])
    numax_2 = float(np.exp(np.sum(lc[w] * sm2[w]) / np.sum(sm2[w])))

    # third pass: where the power in narrow peaks is. In a window of ± PEAK_HALF Δν the mean over the median of
    # the (unbinned) power is 1 / ln 2 for χ² noise on any smooth level and larger where there are modes; a smooth
    # hump of the background (the granulation shoulder below the modes of a main-sequence star) does not count,
    # nor does it matter whether the l=1 modes are regularly spaced (subgiants).
    numax, flags = numax_2, []
    c3 = np.arange(max(0.5 * numax_2, nu[0] + 2 * dnu), min(1.7 * numax_2, nu[-1] - 2 * dnu), 0.25 * dnu)
    if len(c3) > 8:
        C = np.zeros(len(c3))
        for k, c in enumerate(c3):
            i0, i1 = np.searchsorted(nu, [c - PEAK_HALF * dnu, c + PEAK_HALF * dnu])
            seg = psd[i0:i1]
            med = np.median(seg)
            C[k] = np.mean(np.minimum(seg, PEAK_CLIP * med)) / med - 1.0 / np.log(2.0)
        Cs = _smooth(c3 / dnu, C, PEAK_SMOOTH)
        k3 = int(np.argmax(Cs))
        lo = hi = k3                                          # the contiguous stretch above half the maximum
        while lo > 0 and Cs[lo - 1] > 0.5 * Cs[k3]:
            lo -= 1
        while hi < len(c3) - 1 and Cs[hi + 1] > 0.5 * Cs[k3]:
            hi += 1
        numax_3 = float(np.sum(c3[lo:hi + 1] * Cs[lo:hi + 1]) / np.sum(Cs[lo:hi + 1]))
        if lo == 0 or hi == len(c3) - 1 or abs(np.log(numax_3 / numax_2)) > PEAK_OFF:
            flags.append("peak_off")                          # not where the comb is: the comb's value is kept
        else:
            numax = numax_3
    if snr < SNR_MIN:
        flags.append("weak")
    if spread > 0.05:
        flags.append("dnu_spread")
    if abs(np.log(numax_2 / numax_1)) > 0.3:
        flags.append("two_pass")
    return dict(numax=numax, dnu=dnu, snr=snr, numax_1=numax_1, numax_2=numax_2, dnu_spread=spread,
                flag=";".join(flags)), (cen, sm, sm2)
